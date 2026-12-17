from .accounting import ACTIVE, card_cap, classify, share_room, with_others
from .capacity import MemoryBudget, drained_mib, retry_ceiling
from .lifecycle import elastic_vram, profile_key, request_mib


def _fits(job, need, free, total):
    if need is not None:
        return free >= need
    return free >= 0 if job["res"]["exclusive"] else 2 * free >= total


def _within_cap(cards, limits):
    """Keep the cards that one job may use at once under the node-local cap."""
    if limits.room is None:
        return cards
    room, kept = limits.room, []
    for card in cards:
        opens = not card["leases"]
        if opens and (room <= 0 or not limits.opens(card)):
            continue
        room -= opens
        kept.append(card)
    return kept


def _share_block(job, need, card, limits, policy):
    """Why the node-local cap keeps this job off a card that others use too (None: it may go there)."""
    if limits.room is None:
        return None
    if not policy.get("gpu_cap_share"):
        return None if card["leases"] else "external use %d MiB; under the card cap only clean cards open" % (
            card["external_mib"])
    if not card["leases"] and not limits.squeeze:
        return "external use %d MiB; only clean cards open now" % card["external_mib"]
    if need is None or job["res"]["exclusive"] or job["res"]["gpus"][0] > 1:
        return "only one-card jobs with a known size run beside others"
    room, reason = share_room(card, policy)
    return reason if need > room else None


def candidates(job, cards, profiles, policy, now, pack=False, extra=False):
    need = request_mib(job, profiles)
    res = job["res"]
    retry = job["retry_gpu_uuid"]
    cards = list(cards)
    limits = card_cap(cards, policy)
    clean, own, ext = [], [], []
    clean_count = 0
    for card in cards:
        if card["index"] in limits.blocked:
            continue
        if card["drain_job"] == job["id"]:
            card = classify(dict(card, drain_job=None), policy)
        kind = card["class"]
        if kind == "closed" or kind == "ext" and _share_block(job, need, card, limits, policy):
            continue
        clean_count += kind == "clean"
        if not _fits(job, need, card["sched_free_mib"], card["total_mib"]):
            continue
        if kind == "clean":
            clean.append(card)
        elif not res["exclusive"] and not extra and card["uuid"] != retry:
            if kind == "own":
                own.append(card)
            elif policy["squeeze_foreign"] and retry is None:
                ext.append(card)
    clean.sort(key=lambda g: g["index"])
    # `keep_empty` already says how many empty cards others get, and from which card on.
    slots = clean_count if policy.get("gpu_cap_extra") else max(0, clean_count - policy["reserve_empty"])
    normal = clean[:slots]
    if extra:
        return _within_cap(normal, limits)
    reserved = clean[slots:] if now - job["arrived_at"] >= policy["reserve_patience_s"] else []

    def fit_order(card):
        return card["util"], card["sched_free_mib"], card["index"]

    shared = sorted(own, key=fit_order) + sorted(ext, key=fit_order)
    if limits.squeeze and not (pack or res["light"]):  # below the base cap: take one more card first
        shared.sort(key=lambda card: bool(card["leases"]))
    if need is not None and retry is None and (pack or res["light"]):
        return _within_cap(shared + normal + reserved, limits)
    return _within_cap(normal + shared + reserved, limits)


def _drain_cards(job, cards, profiles, policy, previous):
    need = request_mib(job, profiles)
    whole = need is None or job["res"]["exclusive"]
    cards = list(cards)
    limits = card_cap(cards, policy)
    possible = []
    for card in cards:
        if not card["allowed"] or not card["healthy"] or card["index"] in limits.blocked:
            continue
        foreign = card["external_mib"] > policy["clean_threshold_mib"]
        if foreign and (whole or job["retry_gpu_uuid"] or not policy["squeeze_foreign"]
                        or policy.get("gpu_cap_share") or limits.room is not None and not card["leases"]):
            continue
        usable = drained_mib(card, policy)
        if _fits(job, need, usable, card["total_mib"]):
            possible.append(card)
    count = job["res"]["gpus"][0]
    possible.sort(key=lambda g: (sum(l["reserved_mib"] for l in g["leases"]), g["index"]))
    possible = _within_cap(possible, limits)
    if len(possible) < count:
        return []
    if len(previous) == count and set(previous) <= {card["uuid"] for card in possible}:
        return previous
    return [g["uuid"] for g in possible[:count]]


def _shares(jobs, cards, ncores):
    shares = {}
    for card in cards:
        if card["total_mib"] is None:
            continue
        for lease in card["leases"]:
            project = lease["project"]
            shares[project] = shares.get(project, 0) + lease["reserved_mib"] / card["total_mib"]
    for job in jobs:
        if job["state"] in ACTIVE and job["res"]["gpus"] == [0, 0]:
            project = job["project"]
            shares[project] = shares.get(project, 0) + job["res"]["cpus"] / ncores
    return shares


def _lease(job, card, need, profiles, policy, now):
    whole = job["res"]["exclusive"] or need is None
    profile = profile_key(job)
    return dict(job=job["id"], project=job["project"], profile=profile,
                gpu_index=card["index"], gpu_uuid=card["uuid"], total_mib=card["total_mib"],
                reserved_mib=card["sched_free_mib"] if whole else need,
                exclusive=job["res"]["exclusive"], elastic=elastic_vram(job, profiles, policy),
                fixed_vram=job["res"].get("fixed_vram", False),
                observed_mib=0, peak_mib=0, peak_at=now, granted_at=now)


def _gpu_reason(job, need, cards, available, policy, now):
    count = job["res"]["gpus"][0]
    size = "whole card" if job["res"]["exclusive"] else (
        "at least half the card" if need is None else "{} MiB".format(need))
    eligible = {g["index"] for g in available}
    cards = list(cards)
    limits = card_cap(cards, policy)
    extra = policy.get("gpu_cap_extra")
    state = (policy.get("gpu_cap_state") or {}) if extra else {}
    cap = max(policy["gpu_cap"], state.get("cap", 0)) if limits.room is not None else None
    reasons = []
    for g in cards:
        if g["index"] in eligible:
            continue
        exclusive = next((l["job"] for l in g["leases"] if l["exclusive"]), None)
        if g["index"] in limits.blocked:
            cause = "over the %d-card cap, draining" % cap
        elif limits.room == 0 and not g["leases"]:
            cause = "%d-card cap reached" % cap
            if policy.get("local_error"):
                cause += " (" + policy["local_error"] + ")"
        elif not g["allowed"]:
            cause = "disabled by policy"
        elif not g["healthy"]:
            cause = "probe failed"
        elif with_others(g, policy) and not exclusive and _share_block(job, need, g, limits, policy):
            cause = _share_block(job, need, g, limits, policy)
        elif exclusive:
            cause = "exclusive job " + exclusive
        elif g["drain_job"] and g["drain_job"] != job["id"]:
            cause = "draining for " + g["drain_job"]
        elif g["external_mib"] > policy["clean_threshold_mib"]:
            cause = "external use %d MiB, %d MiB free" % (g["external_mib"], max(0, g["sched_free_mib"]))
        elif job["res"]["exclusive"] and g["leases"]:
            cause = "in use by " + ", ".join(l["job"] for l in g["leases"])
        elif not _fits(job, need, g["sched_free_mib"], g["total_mib"]):
            cause = "%d MiB free" % max(0, g["sched_free_mib"])
        elif job["retry_gpu_uuid"] == g["uuid"] and g["leases"]:
            cause = "previous OOM, waiting for clean card"
        elif limits.room is not None and not g["leases"] and not limits.opens(g):
            cause = "empty for less than %d min" % (extra["empty_s"] // 60)
        elif limits.room is not None and not g["leases"]:
            cause = "%d-card cap allows %d more" % (cap, limits.room)
        else:
            cause = "reserved until %.0f" % (job["arrived_at"] + policy["reserve_patience_s"])
        reasons.append("GPU%d %s" % (g["index"], cause))
    fits = "%d eligible now" % len(available) if available else "none fits now"
    if not cards:
        reasons.append("no GPUs detected")
    reason = "need %s on %d %s; %s" % (size, count, "GPU" if count == 1 else "GPU(s)", fits)
    reason += " — " + ", ".join(reasons) if reasons else ""
    return reason + ("; no extra card: " + state["hold"] if state.get("hold") else "")


def requested_cpus(job, snapshot):
    cpus = job["res"]["cpus"]
    if cpus is None and snapshot["gpus"]:
        return min(8, snapshot["cpu"]["ncores"] // len(snapshot["gpus"]))
    return cpus


def schedule(state, snapshot, policy, now, inspect_job=None):
    jobs = state["jobs"]
    profiles = state["profiles"]
    last = dict(state["last_grant_at"])
    waiting = {j["id"]: j for j in jobs if j["state"] == "queued"}
    cards = {(g["index"], g["uuid"]): classify(dict(g, drain_job=None, capped=False), policy)
             for g in snapshot["gpus"]}
    retry_caps = {}
    cap = retry_ceiling(cards.values(), policy)
    for jid, job in waiting.items():
        if job.get("pending_oom_cap") and cap is not None:
            retry_caps[jid] = min(job["res"]["vram_mib"], cap)
            waiting[jid] = dict(job, res=dict(job["res"], vram_mib=retry_caps[jid]))
    free_cpus = snapshot["cpu"]["free"]
    memory = MemoryBudget(snapshot["mem"])
    ncores = snapshot["cpu"]["ncores"]
    shares = _shares(jobs, cards.values(), ncores)
    queue = {jid: dict(starving=False, skipped_since=j["skipped_since"], blocked_reason=None)
             for jid, j in waiting.items()}
    grants, bypassed = {}, {}
    whole_jobs = {jid: j for jid, j in waiting.items() if j["res"]["gpus"][0]
                  and (j["res"]["exclusive"] or request_mib(j, profiles) is None)
                  and set(j["tags"]).issubset(policy["tags"])}
    hungry = None
    protecting_cpu = False
    blocked_whole = None

    def whole_blocked():
        nonlocal blocked_whole
        if blocked_whole is None:
            blocked_whole = any(len(candidates(w, cards.values(), profiles, policy, now)) < w["res"]["gpus"][0]
                                for w in whole_jobs.values())
        return blocked_whole

    def mark_drain(job, previous):
        targets = _drain_cards(job, cards.values(), profiles, policy, previous)
        for index, card in cards.items():
            if card["uuid"] in targets:
                cards[index] = classify(dict(card, drain_job=job["id"]), policy)
        queue[job["id"]]["starving"] = bool(targets)
        return bool(targets)

    for job in waiting.values():
        if job["starving"]:
            previous = [g["uuid"] for g in snapshot["gpus"] if g["drain_job"] == job["id"]]
            if mark_drain(job, previous):
                hungry = job["id"]
                break

    def reserve(job, selected, need):
        nonlocal blocked_whole
        for candidate in selected:
            blocked_whole = None
            index = (candidate["index"], candidate["uuid"])
            lease = _lease(job, candidate, need, profiles, policy, now)
            grants[job["id"]]["leases"].append(lease)
            card = cards[index]
            cards[index] = classify(dict(card, leases=card["leases"] + [lease]), policy)
            project = job["project"]
            shares[project] = shares.get(project, 0) + lease["reserved_mib"] / card["total_mib"]

    def order(job):
        project = job["project"]
        return (-job["priority"], job["id"] != hungry, shares.get(project, 0),
                last.get(project, float("-inf")), job["enqueued_at"], job["id"])

    # 同项目内只有优先级、饥饿和入队顺序决定先后；每次授予只需重比各项目的队首。
    projects = {}
    for job in waiting.values():
        projects.setdefault(job["project"], []).append(job)
    for items in projects.values():
        items.sort(key=order, reverse=True)
    while projects:
        job = min((items[-1] for items in projects.values()), key=order)
        project, jid, res = job["project"], job["id"], job["res"]
        projects[project].pop()
        if not projects[project]:
            del projects[project]
        minimum = res["gpus"][0]
        cpus = requested_cpus(job, snapshot)
        soft = minimum > 0 and (res["cpus"] is None or job.get("default_cpus", False))
        if soft and cpus is not None:
            cpus = max(1, min(cpus, int(free_cpus)))
        need = request_mib(job, profiles) if minimum else None
        shape = (minimum, res["exclusive"], need)
        if set(job["tags"]).difference(policy["tags"]):
            reason = "host lacks required tags"
        elif (not soft or protecting_cpu) and cpus is not None and cpus > free_cpus:
            reason = "need {:.1f} CPUs; {:.1f} free".format(cpus, free_cpus)
        else:
            reason = memory.blocked_reason(res["mem_mib"])
        picks = []
        if reason is None and minimum:
            # 即使整卡任务排在后面，也要为它尽量保留干净卡。
            pack = jid not in whole_jobs and not res["light"] and whole_blocked()
            picks = candidates(job, cards.values(), profiles, policy, now, pack=pack)
            if len(picks) < minimum:
                reason = _gpu_reason(job, need, cards.values(), picks, policy, now)
                bypassed[jid] = shape
        if reason is not None:
            queue[jid]["blocked_reason"] = reason
            if jid == hungry:
                protecting_cpu = True
                free_cpus = max(0, free_cpus - cpus)
                memory.protect(res["mem_mib"])
            continue

        del queue[jid]
        whole_jobs.pop(jid, None)
        grants[jid] = dict(job=jid, cpus=cpus, mem_mib=res["mem_mib"], leases=[])
        if jid == inspect_job:
            grants[jid]["candidates"] = picks
        reserve(job, picks[:minimum], need)
        free_cpus -= cpus
        memory.grant(res["mem_mib"])
        if not minimum:
            shares[project] = shares.get(project, 0) + cpus / ncores
        last[project] = now
        if jid == hungry:
            for index, card in cards.items():
                if card["drain_job"] == jid:
                    cards[index] = classify(dict(card, drain_job=None), policy)
            hungry = None
            blocked_whole = None
        if minimum:
            for earlier, other_shape in bypassed.items():
                if other_shape != shape and queue[earlier]["skipped_since"] is None:
                    queue[earlier]["skipped_since"] = now

    for jid, grant in grants.items():
        job = waiting[jid]
        maximum = job["res"]["gpus"][1]
        extra = maximum - len(grant["leases"])
        if extra:
            picks = candidates(job, cards.values(), profiles, policy, now, extra=True)
            reserve(job, picks[:extra], request_mib(job, profiles))

    if hungry is None:
        eligible = (waiting[jid] for jid, q in queue.items() if q["skipped_since"] is not None
                    and now - q["skipped_since"] >= policy["starvation_after_s"])
        for job in sorted(eligible, key=lambda j: (j["enqueued_at"], j["id"])):
            if mark_drain(job, []):
                break
    drains = {g["uuid"]: g["drain_job"] for g in cards.values() if g["drain_job"] is not None}
    return dict(grants=list(grants.values()), queue=queue, drains=drains, last_grant_at=last, retry_caps=retry_caps)
