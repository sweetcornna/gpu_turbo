import math
from typing import NamedTuple, Optional

from .capacity import cgroup_room, margin
from .lifecycle import restore_whole, update_lease


ACTIVE = {"starting", "running", "orphaned", "granted"}
HOST_WARMUP_S = 30
LARGE_JOB_MIB = 32 * 1024
SETTLE_S = 60  # how long a shortage must last, and the gap between opening extra cards
STEADY = 0.05  # other users' memory is steady while it moves by at most this share of the card


def memory_floor(total, policy):
    return max(policy["mem_reserve_mib"], total // 10)


def memory_ceiling(mem, policy):
    total = mem["total_mib"]
    return min(total - memory_floor(total, policy), mem.get("cgroup_limit_mib", total))


class CardLimits(NamedTuple):
    """What the node-local cap allows now; every field is empty or None without a cap."""
    blocked: set = frozenset()  # leased cards that take no new work until they drain
    room: Optional[int] = None  # unleased cards that may still be opened
    ready: Optional[set] = None  # only these unleased cards may be opened (None: any clean card)
    squeeze: bool = False  # an unleased card that others use may be opened (see `gpu_cap_share`)

    def opens(self, card):
        return self.ready is None or card["uuid"] in self.ready


def _keep_rank(policy):
    rank = {index: n for n, index in enumerate(policy.get("gpu_cap_prefer") or ())}
    return lambda card: (rank.get(card["index"], len(rank)), card["index"])


def with_others(card, policy):
    return card["external_mib"] is not None and card["external_mib"] > policy["clean_threshold_mib"]


def others_mib(card):
    """Memory of other users' processes; unlike `external_mib` it ignores what our own starting jobs add."""
    return sum(app["used_mib"] for app in card["external"])


def watch_others(cards, policy, state, now):
    """Advance the `gpu_cap_share` state by one tick: since when other users' memory on a card is steady."""
    # A busy host may take minutes over one tick; only a gap that hides most of the wait starts it anew.
    if now - state.get("ts", now) > max(2 * SETTLE_S, policy["gpu_cap_share"]["steady_s"] / 2):
        state = {}
    steady = {}
    for card in cards:
        if card["healthy"] and with_others(card, policy):
            used = others_mib(card)
            level, since = state.get("steady", {}).get(card["uuid"], (used, now))
            steady[card["uuid"]] = ([level, since] if abs(used - level) <= STEADY * card["total_mib"]
                                    else [used, now])
    return dict(ts=now, steady=steady)


def share_room(card, policy):
    """How much gtb may still add to a card that others use too, and why when that is too little.

    Memory that others hold tends to jump while their program starts, so gtb moves onto such a card only
    when their use is moderate and has been steady for `steady_s`. Whoever came first, gtb's own part stays
    small, which leaves them room to grow.
    """
    share, total = policy["gpu_cap_share"], card["total_mib"]
    if not card["leases"]:
        if card["external_mib"] > share["others"] * total:
            return 0, "others hold %d%% of the card, over %d%%" % (
                100 * card["external_mib"] / total, round(100 * share["others"]))
        state = policy.get("gpu_share_state") or {}
        level = state.get("steady", {}).get(card["uuid"])
        if level is None or state["ts"] - level[1] < share["steady_s"]:
            return 0, "memory of others changed within %d min" % (share["steady_s"] // 60)
    ours = sum(max(lease["reserved_mib"], lease["observed_mib"]) for lease in card["leases"])
    room = max(0, int(share["ours"] * total) - ours)
    return room, "beside others gtb holds up to %d MiB, %d left" % (share["ours"] * total, room)


def card_cap(cards, policy):
    """Apply the node-local `gpu_cap`: at most that many cards hold gtb leases at once.

    Cards in `gpu_cap_prefer` are kept first when more are leased. With `gpu_cap_extra`, the cap and the
    draining cards come from the state that `extra_cards` advances each tick. With `gpu_cap_share`, cards
    that others use may be opened too, but only below `gpu_cap` and only when no card is clean.
    """
    cap = policy.get("gpu_cap")
    if cap is None:
        return CardLimits()
    cards = list(cards)
    used = sorted((c for c in cards if c["leases"]), key=_keep_rank(policy))
    squeeze = bool(policy.get("gpu_cap_share")) and len(used) < cap and not any(
        c["healthy"] and not c["leases"] and not with_others(c, policy) and c["drain_job"] is None
        and (policy["gpus_allowed"] is None or c["index"] in policy["gpus_allowed"]) for c in cards)
    if not policy.get("gpu_cap_extra"):
        return CardLimits({c["index"] for c in used[cap:]}, max(0, cap - len(used)), None, squeeze)
    state = policy.get("gpu_cap_state") or {}
    draining = set(state.get("draining", ()))
    return CardLimits({c["index"] for c in used if c["uuid"] in draining},
                      max(0, max(cap, state.get("cap", cap)) - len(used)),
                      None if len(used) < cap else set(state.get("ready", ())), squeeze)


def mark_capped(cards, policy):
    limits = card_cap(cards, policy)
    if limits.room is None:
        return cards
    result = []
    for card in cards:
        card = classify(dict(card, capped=card["index"] in limits.blocked or not card["leases"]
                             and (limits.room == 0 or not limits.opens(card))), policy)
        if card["class"] == "ext":  # show what jobs can really get beside other users
            room = 0
            if policy.get("gpu_cap_share"):
                room = share_room(card, policy)[0] if card["leases"] or limits.squeeze else 0
            elif card["leases"]:
                room = card["sched_free_mib"]
            card["sched_free_mib"] = min(card["sched_free_mib"], room)
        result.append(card)
    return result


def extra_cards(cards, policy, state, cpu, now):
    """Advance the `gpu_cap_extra` state by one tick: whether one more card may open, and which must drain.

    `keep_empty[n]` empty cards must be left for others while gtb holds the n-th card beyond `gpu_cap`.
    A card counts as openable after `empty_s` without use. A shortage that lasts SETTLE_S drains a card,
    which is only called off once gtb is back at `gpu_cap`. How long jobs will run is unknown, so the card
    whose longest-running job started last goes first: a job that has run for hours tends to run on.
    Cards shared with others go last, as giving one back leaves no empty card. Unreadable cards count as
    not empty.
    """
    floor, extra = policy["gpu_cap"], policy["gpu_cap_extra"]
    keep = extra["keep_empty"]
    top = floor + len(keep)
    if now - state.get("ts", now) > 2 * SETTLE_S:  # nobody watched the cards in between
        state = {}
    leased = [c for c in cards if c["leases"]]
    empty = [c for c in cards if c["healthy"] and not c["leases"] and not with_others(c, policy)]
    shared = {c["uuid"] for c in leased if with_others(c, policy)}
    seen = state.get("empty_since", {})
    since = {c["uuid"]: seen.get(c["uuid"], now) for c in empty}
    ready = [c["uuid"] for c in empty if now - since[c["uuid"]] >= extra["empty_s"]
             and (policy["gpus_allowed"] is None or c["index"] in policy["gpus_allowed"])]
    uuids = {c["uuid"] for c in leased}
    draining = [u for u in state.get("draining", ()) if u in uuids][:max(0, len(leased) - floor)]
    active = [c for c in leased if c["uuid"] not in draining]

    def spare(count):
        return keep[min(count, top) - floor - 1] if count > floor else 0

    def drain(card):
        active.remove(card)
        draining.append(card["uuid"])

    def lacking():
        return len(active) > top or len(empty) + len(set(draining) - shared) < spare(len(active))

    short_since = state.get("short_since") or now if lacking() else None
    if short_since is not None and now - short_since >= SETTLE_S:
        while lacking():
            drain(max(active, key=lambda c: (
                c["uuid"] not in shared, min(l.get("started_at") or l["granted_at"] for l in c["leases"]),
                _keep_rank(policy)(c))))
        short_since = None
    count = len(leased)
    opened_at = now if count > max(floor, state.get("leased", count)) else state.get("opened_at")
    busy = max(cpu["busy_ema"], cpu.get("busy", cpu["busy_ema"])) / cpu["ncores"]
    cap, hold = max(floor, len(active)), None
    if draining:
        hold = "a card is still draining"
    elif floor <= count < top:
        need = spare(count + 1) + 1
        if len(ready) < need:
            hold = "needs %d cards empty for %d min, %d now" % (need, extra["empty_s"] // 60, len(ready))
        elif busy >= extra["cpu_max"]:
            hold = "host CPU %d%% busy, must be under %d%%" % (busy * 100, extra["cpu_max"] * 100)
        elif opened_at is not None and now - opened_at < SETTLE_S:
            hold = "the last one just opened"
        else:
            cap = count + 1
    return dict(ts=now, cap=cap, max=top, leased=count, shared=len(shared), empty=len(empty),
                empty_since=since, ready=ready,
                draining=draining, short_since=short_since, opened_at=opened_at, hold=hold)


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
