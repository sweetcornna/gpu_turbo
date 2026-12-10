from .capacity import margin
from .lifecycle import restore_whole, update_lease


ACTIVE = {"starting", "running", "orphaned", "granted"}
CPU_WARMUP_S = 30


def classify(card, policy):
    leases = card["leases"]
    held = sum(max(0, item["reserved_mib"] - item["observed_mib"]) for item in leases)
    free = None
    if card["free_mib"] is not None and card["external_mib"] is not None:
        free = card["free_mib"] - held - margin(card, policy)
    allowed = policy["gpus_allowed"] is None or card["index"] in policy["gpus_allowed"]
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
    active = [job for job in jobs if job["state"] in ACTIVE]
    reserved_unused = elastic_unused = 0
    for j in active:
        unused = max(0, j.get("granted_cpus", j["res"]["cpus"]) - j.get("observed_cpus", 0))
        start = j.get("started_at")
        if (policy.get("elastic", True) and j["state"] == "running" and j["kind"] == "batch"
                and not j["res"].get("fixed_cpus") and "observed_cpus" in j and "busy" in cpu
                and start is not None and sampled_at is not None and sampled_at - start >= CPU_WARMUP_S):
            elastic_unused += unused
        else:
            reserved_unused += unused
    # React to a burst immediately and let the moving average smooth the return to idle.
    busy = max(cpu["busy_ema"], cpu.get("busy", cpu["busy_ema"]))
    cpu_out = dict(cpu, free=cpu["ncores"] - policy["cpu_reserve"] - busy - reserved_unused,
                   reserved_unused=reserved_unused, elastic_unused=elastic_unused)
    mem_debt = sum(max(0, j["res"]["mem_mib"] - j.get("observed_rss_mib", 0)) for j in active)
    managed_mem = sum(max(j["res"]["mem_mib"], j.get("observed_rss_mib", 0)) for j in active)
    host_free = mem["available_mib"] - policy["mem_reserve_mib"] - mem_debt
    limit = policy.get("mem_limit_mib")
    free_mib = host_free if limit is None else min(host_free, limit - managed_mem)
    mem_out = dict(mem, free_mib=free_mib, managed_mib=managed_mem)
    if limit is not None:
        mem_out["limit_mib"] = limit
        mem_out["limit_free_mib"] = limit - managed_mem
    return dict(cpu=cpu_out, mem=mem_out)
