import re

from .capacity import retry_ceiling


VRAM_HEADROOM_MIB = 512
FINISHED = ["succeeded", "failed", "oom", "lost", "timeout", "cancelled", "expired", "released", "rejected"]
UNSUCCESSFUL = frozenset(FINISHED) - {"succeeded"}


def scaled(mib, percent):
    return (mib * percent + 99) // 100


def suggested_vram(peak_mib):
    return scaled(peak_mib, 115) + VRAM_HEADROOM_MIB


def profile_key(job):
    if job["profile"] is not None:
        return job["profile"]
    return job["project"] + "/" + job["name"].rstrip("0123456789")


def request_mib(job, profiles):
    # A zero estimate (also in older queues) must not create free GPU leases.
    declared = job["res"]["vram_mib"] or None
    if declared is not None or job["res"]["exclusive"]:
        return declared
    peaks = profiles.get(profile_key(job), {}).get("peaks", [])
    return suggested_vram(max(peaks)) if any(peaks) else None


def elastic_vram(job, profiles, policy):
    res = job["res"]
    return (policy["elastic"] and job.get("kind", "batch") == "batch" and not res["exclusive"]
            and not res.get("fixed_vram") and not job.get("retry_gpu_uuid")
            and not profiles.get(profile_key(job), {}).get("no_shrink"))


def record_peak(profile, leases):
    peak = max(lease["peak_mib"] for lease in leases)
    return dict(profile, peaks=(profile.get("peaks", []) + [peak])[-5:])


def update_lease(lease, observed_mib, started_at, now, policy, profiles):
    new = dict(lease, observed_mib=observed_mib)
    profile = profiles.get(lease["profile"], {})
    if profile.get("no_shrink"):
        new["elastic"] = False
    new_peak = observed_mib > lease["peak_mib"]
    if new_peak:
        new.update(peak_mib=observed_mib, peak_at=now)
    if lease.get("fixed_vram"):
        return new
    reserved = lease["reserved_mib"]
    total = lease.get("total_mib")
    if (observed_mib > reserved or
            (new["elastic"] and new_peak and lease.get("shrunk") and observed_mib + VRAM_HEADROOM_MIB > reserved)):
        target = max(scaled(observed_mib, 115), observed_mib + VRAM_HEADROOM_MIB)
        new["reserved_mib"] = min(total, target) if total is not None else target
    elif (new["elastic"] and observed_mib > 0 and policy["elastic"]
          and started_at is not None and now - started_at >= policy["settle_min_s"]
          and now - max(started_at, new["peak_at"]) >= policy["settle_window_s"]):
        peak = max([new["peak_mib"]] + profile.get("peaks", []))
        target = peak + VRAM_HEADROOM_MIB
        if total is not None:
            target = min(total, target)
        if target < reserved:
            new.update(reserved_mib=target, shrunk=True)
    return new


_OOM = re.compile(rb"\b(?:(?:CUDA|NPU)(?: error:)? (?:out[ -]of[ -]memory|OOM)|torch\.(?:(?:cuda|npu)\.)?OutOfMemoryError|"
                  rb"cudaErrorMemoryAllocation|CUDA_ERROR_OUT_OF_MEMORY|CUBLAS_STATUS_ALLOC_FAILED|"
                  rb"ACL_ERROR_RT_MEMORY_ALLOCATION)\b", re.I)


def exit_state(exit_code, log_tail):
    if exit_code == 0:
        return "succeeded"
    return "oom" if _OOM.search(log_tail.encode("utf-8")[-65536:]) else "failed"


def restore_whole(lease, total):
    restored = dict(lease, exclusive=True, elastic=False)
    if total is not None:
        restored.update(reserved_mib=max(total, lease["reserved_mib"]), shrunk=False)
    return restored


def oom_outcome(job, gpu_uuid, cards, profiles, policy):
    card = next(g for g in cards if g["uuid"] == gpu_uuid)
    mine = [lease for g in cards for lease in g["leases"] if lease["job"] == job["id"]]
    alone = (card["healthy"] and card["external_mib"] <= policy["clean_threshold_mib"]
             and all(lease["job"] == job["id"] for lease in card["leases"]))
    restored, marked = [], {}
    for lease in card["leases"]:
        if lease.get("shrunk"):
            restored.append(restore_whole(lease, card["total_mib"]))
            key = lease["profile"]
            marked[key] = dict(profiles.get(key, {}), no_shrink=True)
    if not alone and job["retries_oom"] > 0:
        capacity = retry_ceiling(cards, policy)
        measured = max(max(l["reserved_mib"], l["peak_mib"]) for l in mine)
        need = scaled(max(job["res"]["vram_mib"] or 0, measured), 130)
        new = dict(job, state="queued", retry_gpu_uuid=gpu_uuid, retries_oom=job["retries_oom"] - 1,
                   res=dict(job["res"], vram_mib=need if capacity is None else min(need, capacity)), starving=False,
                   skipped_since=None, blocked_reason=None, gpus=[])
        if capacity is None:
            new["pending_oom_cap"] = True
    else:
        new = dict(job, state="oom")
    return dict(job=new, leases=restored, profiles=marked)


def dependency_action(job, states):
    parents = [states[p] for p in job["after"]]
    if any(s in UNSUCCESSFUL or s == "moved" for s in parents):
        return dict(state="cancelled", reason="dep_failed")
    if all(s == "succeeded" for s in parents):
        return dict(state="queued")
    return None


def claim_deadline(job, granted_at=None, last_end=None):
    if granted_at is None:
        granted_at, last_end = job["granted_at"], job.get("last_end")
    return max(granted_at, last_end or granted_at) + job["claim_ttl_s"]


def claim_expired(job, granted_at, last_end, active_run, now):
    return not active_run and now > claim_deadline(job, granted_at, last_end)


def run_actions(job, run, utils, now, idle_warn_s):
    since, warned = run["idle_since"], run["idle_warned"]
    actions = []
    if run["state"] == "running":
        if utils and all(u is not None and u < 3 for u in utils):
            if since is None:
                since = now
            if now - since >= idle_warn_s and not warned:
                actions.append("job.idle")
                warned = True
        else:
            since, warned = None, False
        if job["time_limit_s"] is not None and now - run["started_at"] >= job["time_limit_s"]:
            actions.append("timeout")
        elif since is not None and job["idle_timeout_s"] is not None and now - since >= job["idle_timeout_s"]:
            actions.append("idle_timeout")
    return dict(idle_since=since, idle_warned=warned, actions=actions)
