import math

from .capacity import cgroup_room, margin
from .lifecycle import restore_whole, update_lease


ACTIVE = {"starting", "running", "orphaned", "granted"}
HOST_WARMUP_S = 30
LARGE_JOB_MIB = 32 * 1024


def memory_floor(total, policy):
    return max(policy["mem_reserve_mib"], total // 10)


def memory_ceiling(mem, policy):
    total = mem["total_mib"]
    return min(total - memory_floor(total, policy), mem.get("cgroup_limit_mib", total))


def card_cap(cards, policy):
    """Apply the node-local `gpu_cap`: at most that many cards hold gtb leases at once.

    Returns the leased cards beyond the cap, which take no new work until they drain, and how many
    unleased cards may still be opened (None without a cap). Cards in `gpu_cap_prefer` are kept first.
    """
    cap = policy.get("gpu_cap")
    if cap is None:
        return set(), None
    rank = {index: n for n, index in enumerate(policy.get("gpu_cap_prefer") or ())}
    used = sorted((c for c in cards if c["leases"]), key=lambda c: (rank.get(c["index"], len(rank)), c["index"]))
    return {c["index"] for c in used[cap:]}, max(0, cap - len(used))


def classify(card, policy):
    leases = card["leases"]
    held = sum(max(0, item["reserved_mib"] - item["observed_mib"]) for item in leases)
    free = None
    if card["free_mib"] is not None and card["external_mib"] is not None:
        free = card["free_mib"] - held - margin(card, policy)
    allowed = (policy["gpus_allowed"] is None or card["index"] in policy["gpus_allowed"]) and not card.get("capped")
    closed = (not allowed or not card["healthy"] or free < 0
              or any(item["exclusive"] for item in leases))
    if closed or card["drain_job"] is not None:
        kind = "closed"
    elif card["external_mib"] > policy["clean_threshold_mib"]:
        kind = "ext"
    else:
        kind = "own" if leases else "clean"
    return dict(card, allowed=allowed, sched_free_mib=free, **{"class": kind})


def account_gpus(cards, leases, processes, active_nonces, policy):
    by_uuid = {}
    seen = {c["uuid"] for c in cards}
    by_index = {}
    for lease in leases:
        by_uuid.setdefault(lease["gpu_uuid"], []).append(lease)
        if lease["gpu_uuid"] not in seen:
            by_index[lease["gpu_index"]] = lease["gpu_uuid"]
    result = []
    for raw in cards:
        card = dict(raw)
        apps = card.pop("apps")
        if card["uuid"] is None:
            card["uuid"] = by_index.get(card["index"])
        residents = [dict(item) for item in by_uuid.pop(card["uuid"], ())]
        if residents and card["total_mib"] is None:
            card["total_mib"] = residents[0].get("total_mib")
        by_job = {item["job"]: item for item in residents}
        owned, external = {}, []
        for app in apps:
            pid = app["pid"]
            process = processes.get(str(pid), {})
            job = active_nonces.get(process.get("nonce", process.get("gpu_nonce")))
            if job in by_job:
                owned.setdefault(job, []).append(app)
            else:
                external.append(dict(pid=pid, user=process.get("user"), used_mib=app["used_mib"]))
        if card["healthy"]:
            for job, lease in by_job.items():
                # 掉卡时已关闭共卡；第一次读回容量就补足整卡预留。
                if lease["exclusive"] and lease.get("shrunk"):
                    lease.update(restore_whole(lease, card["total_mib"]))
                samples = owned.get(job, [])
                lease["observed_mib"] = sum(s["used_mib"] for s in samples)
                utils = [s["util"] for s in samples]
                lease["util"] = max(utils) if utils and None not in utils else None
        external_mib = None
        if card["used_mib"] is not None:
            residual = max(0, card["used_mib"] - sum(a["used_mib"] for a in apps))
            external_mib = residual + sum(a["used_mib"] for a in external)
        card.update(external=external, external_mib=external_mib, leases=residents)
        result.append(classify(card, policy))
    # 首次探测也可能掉卡。账本里的 UUID 仍归原卡，不能套用同 index 新卡的读数。
    for uuid, residents in by_uuid.items():
        lease = residents[0]
        missing = dict(index=lease["gpu_index"], uuid=uuid, name=None, total_mib=lease.get("total_mib"),
                       free_mib=None, used_mib=None, util=None, healthy=False, external=[],
                       external_mib=None, drain_job=None, leases=residents)
        result.append(classify(missing, policy))
    return sorted(result, key=lambda c: c["index"])


def reconcile_card(card, starts, profiles, policy, now, was_overcommitted):
    if not card["healthy"]:
        return dict(card=card, overcommitted=was_overcommitted, notify_jobs=[])
    leases = [update_lease(l, l["observed_mib"], starts.get(l["job"]), now, policy, profiles)
              for l in card["leases"]]
    current = classify(dict(card, leases=leases), policy)
    overcommitted = current["sched_free_mib"] < 0
    notify = [l["job"] for l in leases] if overcommitted and not was_overcommitted else []
    return dict(card=current, overcommitted=overcommitted, notify_jobs=notify)


def account_host(cpu, mem, jobs, policy, sampled_at=None):
    reserved_unused = elastic_unused = 0
    reserved_mem = elastic_mem = observed_mem = 0
    total = mem.get("total_mib")
    large = min(LARGE_JOB_MIB, math.ceil(total / 10)) if total else LARGE_JOB_MIB
    warming = False
    for j in jobs:
        if j["state"] not in ACTIVE:
            continue
        res = j["res"]
        start = j.get("started_at")
        if res["mem_mib"] >= large:
            since = start if start is not None else j.get("granted_at")
            if (j["state"] == "starting" or (since is not None and sampled_at is not None
                                             and sampled_at - since < HOST_WARMUP_S)):
                warming = True
        # The probe emits observed_cpus (including 0) only for a process with
        # matching PID, start time and run nonce in two consecutive samples.
        elastic = (policy.get("elastic", True) and j["state"] == "running" and j["kind"] == "batch"
                   and "observed_cpus" in j and start is not None and sampled_at is not None
                   and sampled_at - start >= HOST_WARMUP_S)
        unused = max(0, j.get("granted_cpus", res["cpus"]) - j.get("observed_cpus", 0))
        if elastic and not res.get("fixed_cpus") and "busy" in cpu:
            elastic_unused += unused
        else:
            reserved_unused += unused

        rss = j.get("observed_rss_mib")
        if type(rss) not in (int, float) or not math.isfinite(rss) or rss <= 0:
            rss = 0
        observed_mem += rss
        unused_mib = max(0, res["mem_mib"] - rss)
        if elastic and rss and not res.get("fixed_mem"):
            elastic_mem += unused_mib
        else:
            reserved_mem += unused_mib
    # React to a burst immediately and let the moving average smooth the return to idle.
    busy = max(cpu["busy_ema"], cpu.get("busy", cpu["busy_ema"]))
    cpu_out = dict(cpu, free=cpu["ncores"] - policy["cpu_reserve"] - busy - reserved_unused,
                   reserved_unused=reserved_unused, elastic_unused=elastic_unused)
    # A loan is not revocable. Budget for all jobs growing to their requests
    # together, even when MemAvailable is high or several jobs overrun.
    committed = observed_mem + reserved_mem + elastic_mem
    available = mem["available_mib"]
    guard = policy["mem_reserve_mib"]
    extra = {}
    if total is not None:
        floor = memory_floor(total, policy)
        # Keep at least half the 10% margin even if every loan is consumed.
        # The explicit system reserve is never lent out.
        loan = min(elastic_mem, total // 20)
        reserved_mem += elastic_mem - loan
        elastic_mem = loan
        guard = max(floor, policy["mem_reserve_mib"] + loan)
        extra.update(committed_mib=committed, commit_limit_mib=memory_ceiling(mem, policy),
                     headroom_mib=guard, large_job_mib=large, large_starting=warming)
        if sampled_at is not None and mem.get("oom_until", 0) > sampled_at:
            extra["pause_reason"] = "recent system OOM"
        elif available <= floor:
            extra["pause_reason"] = "low available memory"
        elif available < 2 * floor and mem.get("psi_full_avg10", 0) >= 5:
            extra["pause_reason"] = "memory pressure"
    managed_mem = observed_mem + reserved_mem
    mem_out = dict(mem, managed_mib=managed_mem, reserved_unused_mib=reserved_mem,
                   elastic_unused_mib=elastic_mem, **extra)
    # RSS is already reflected in MemAvailable. Never subtract it twice.
    host_free = available - guard - reserved_mem
    if total is not None:
        host_free = min(host_free, extra["commit_limit_mib"] - committed, cgroup_room(mem_out))
        if extra.get("pause_reason"):
            host_free = min(host_free, 0)
    limit = policy.get("mem_limit_mib")
    mem_out["free_mib"] = host_free if limit is None else min(host_free, limit - managed_mem)
    if limit is not None:
        mem_out["limit_mib"] = limit
        mem_out["limit_free_mib"] = limit - managed_mem
    return dict(cpu=cpu_out, mem=mem_out)
