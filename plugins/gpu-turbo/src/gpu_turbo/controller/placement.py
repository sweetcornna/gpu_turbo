from collections import defaultdict
import time

from gpu_turbo import kernel
from gpu_turbo.kernel.accounting import memory_ceiling
from gpu_turbo.kernel.lifecycle import request_mib
from gpu_turbo.node.rpc import normalize
from . import local
from .local import Failure


def simulation(spec, snap, now):
    return normalize(spec, snap["policy"], now)


def weight(job, snap):
    r, p = job["res"], snap["policy"]
    cpus = snap["cpu"]["ncores"] - p["cpu_reserve"]
    mem = memory_ceiling(snap["mem"], p)
    if p.get("mem_limit_mib") is not None:
        mem = min(mem, p["mem_limit_mib"])
    requested = r["cpus"]
    if r["gpus"][0] and requested is None:
        host_slots = float("inf")
    else:
        host_slots = cpus // requested if requested else max(1, cpus)
    if r["mem_mib"]:
        host_slots = min(host_slots, mem // r["mem_mib"])
    if not r["gpus"][0] or host_slots <= 0:
        return max(0, host_slots)
    need = request_mib(job, snap["profiles"])
    # Temporary caps mark otherwise usable cards closed in a live snapshot.
    allowed = p["gpus_allowed"]
    cards = [c for c in snap["gpus"] if allowed is None or c["index"] in allowed]
    totals = [c["total_mib"] - p["vram_margin_mib"] for c in cards if c["total_mib"] is not None]
    fits = [n for n in totals if n >= (need or 0)]
    minimum = r["gpus"][0]
    if p.get("gpu_cap") is not None and not p.get("local_error"):
        maximum = p["gpu_cap"] + len((p.get("gpu_cap_extra") or {}).get("keep_empty", []))
        if minimum > maximum:
            return 0
    if len(fits) < minimum:
        # Unknown inventory gets one queue slot until the probe can establish its capacity.
        if not snap["gpus"]:
            return int(not snap.get("no_gpus") and (allowed is None or len(set(allowed)) >= minimum))
        return int(len(fits) + len(cards) - len(totals) >= minimum)
    gpu_slots = sum(1 if r["exclusive"] or not need else n // need for n in fits)
    return min(host_slots, gpu_slots / r["gpus"][0])


def can_follow(spec, snap):
    if not snap.get("deployed"):
        return False
    job = simulation(spec, snap, time.time())
    return set(job["tags"]) <= set(snap["policy"]["tags"]) and weight(job, snap) > 0


def plan(client, specs, snapshots=None):
    names = sorted({h for spec in specs for h in spec["variants"]})
    if snapshots is None:
        snapshots = client.snapshots(names)
    snaps = {h: dict(snapshots[h]) for h in names}
    counts = {h: sum(j["state"] in ("queued", "held") for j in s.get("jobs", [])) for h, s in snaps.items()}
    batches = defaultdict(list)
    for spec in specs:
        now = time.time()
        allowed = set(spec["variants"])
        possible, immediate, weights = {}, [], {}
        unavailable, uncertain = [], set()
        absent = []
        for h in sorted(allowed):
            s = snaps[h]
            if "unreachable" in s:
                uncertain.add(h)
                unavailable.append(s["unreachable"])
                continue
            if not set(spec["tags"]) <= set(s["policy"]["tags"]):
                continue
            if not s["deployed"]:
                absent.append(h)
                continue
            j = simulation(spec, s, now)
            size = weight(j, s)
            if not size:
                continue
            possible[h], weights[h] = j, size
            state = dict(s, jobs=s["jobs"] + [j])
            grants = kernel.schedule(state, s, s["policy"], now)["grants"]
            if any(g["job"] == j["id"] for g in grants):
                immediate.append(h)
        if not possible:
            if absent:
                raise Failure("not deployed: gtb fleet deploy " + " ".join(absent))
            if unavailable:
                raise Failure(", ".join(unavailable))
            raise Failure("no host can satisfy the request", 126)
        h = min(immediate or possible, key=lambda name: ((counts[name] + 1) / weights[name], name))
        spec["variants"] = {k: v for k, v in spec["variants"].items() if k in possible or k in uncertain}
        snaps[h]["jobs"] = snaps[h]["jobs"] + [possible[h]]
        batches[h].append(spec)
        counts[h] += 1
    return batches


def place(client, specs, ctx, sync=False):
    originals = {j["id"]: j["variants"] for j in specs}
    sync_ids = {j["id"] for j in specs if j.pop("sync", sync)}
    names = sorted({h for spec in specs for h in spec["variants"]})
    snapshots = client.snapshots(names)
    ready, held, dependencies = [], [], {}
    for spec in specs:
        if spec["after"]:
            key = tuple(spec["after"])
            if key not in dependencies:
                dependencies[key] = client.parents(key, snapshots)
            parents = dependencies[key]
            spec["after"] = list(parents)
            hosts = {h for h, _ in parents.values()}
            if len(hosts) != 1 or not hosts.issubset(spec["variants"]):
                held.append(spec)
                continue
            host, = hosts
            if not can_follow(spec, snapshots[host]):
                held.append(spec)
                continue
            spec["variants"] = {host: spec["variants"][host]}
        ready.append(spec)
    batches = plan(client, ready, snapshots) if ready else {}
    exclude = ctx["profile"].get("sync", {}).get("exclude", [".git"])
    routes = dict(root=str(ctx["root"]), exclude=exclude, sync=False)
    if sync_ids:
        variants = {}
        for j in specs:
            if j["id"] in sync_ids:
                original = dict(j, variants=originals[j["id"]])
                variants.update({h: v for h, v in original["variants"].items()
                                 if "unreachable" in snapshots[h] or can_follow(original, snapshots[h])})
        sync_to(client, ctx, variants)
    entries = []
    for h, jobs in batches.items():
        deps = {j["id"]: originals[j["id"]] for j in jobs if j["after"]}
        entries.append((h, client.enqueue(h, "submit", routing=dict(routes, variants=deps) if deps else None, jobs=jobs)))
    for j in held:
        client.hold(j)
    if specs[0]["group"]:
        local.group_members(specs[0]["group"], specs)
    items = [dict(id=j["id"], status="held") for j in held]
    with local.session(ctx["session"]) as s:
        locations = s.setdefault("job_hosts", {})
        for h, batch in batches.items():
            locations.update((j["id"], h) for j in batch)
        known = set(s["jobs"])
        s["jobs"].extend(j["id"] for j in specs if j["id"] not in known)
        now = time.time()
        s.update(project=specs[0]["project"], cwd=ctx["cwd"], last_used=now, submitted_at=now, idle_acked=False)
    errors, touched = [], set()
    for h, entry in entries:
        try:
            response = client.deliver(entry)
        except Failure as exc:
            errors.append(str(exc))
            outcomes = local.outcomes()
            items.extend(dict(id=j["id"], host=h, status="rejected", reason=str(exc)) for j in batches[h]
                         if j["id"] in outcomes and outcomes[j["id"]]["job"]["state"] == "rejected")
            continue
        for item in response["jobs"]:
            dest = item.get("host", h)
            items.append(dict(item, host=dest))
            if item["status"] == "rejected":
                errors.append(item["reason"])
            elif dest is not None:
                touched.add(dest)
    updated = client.snapshots(sorted(touched))
    current = {j["id"]: j["state"] for snap in updated.values() for j in snap.get("jobs", [])}
    by_id = {j["id"]: j for j in items}
    for spec in specs:
        item = by_id.get(spec["id"])
        if item:
            item["name"] = spec["name"]
            item["state"] = current.get(spec["id"], item.get("state", item["status"]))
    out = dict(jobs=[by_id[j["id"]] for j in specs if j["id"] in by_id], group=specs[0]["group"])
    if errors:
        out["undelivered"] = [dict(id=j["id"], name=j["name"], state="undelivered") for j in specs if j["id"] not in by_id]
        out["error"] = ", ".join(errors)
    return out


def sync_to(client, ctx, variants):
    exclude = ctx["profile"].get("sync", {}).get("exclude", [".git"])
    for h, variant in variants.items():
        client.transport.sync(h, ctx["root"], variant, exclude)


def slots(snap, project, now, minimum):
    p = snap["policy"]
    spec = dict(id="capacity-probe", name="capacity-probe", kind="reserve", project=project,
                owner=dict(session=""), res=dict(vram_mib=minimum), variants={p["host"]: dict(cwd="/")})
    probe = simulation(spec, snap, now)
    state = dict(snap, jobs=snap["jobs"] + [probe])
    plan = kernel.schedule(state, snap, p, now, inspect_job=probe["id"])
    return next((g["candidates"] for g in plan["grants"] if g["job"] == probe["id"]), [])


def capacity(hosts, project, profiled):
    now = time.time()
    gpu, cpu, queued = [], [], []
    minimum = local.fleet()["defaults"]["slot_min_mib"] if local.paths()[0].exists() else local.SLOT_MIN_MIB
    for h, s in sorted(hosts.items()):
        if "unreachable" in s:
            continue
        matches = h in profiled
        for c in slots(s, project, now, minimum):
            gpu.append(dict(host=h, gpu=c["index"], free_mib=c["sched_free_mib"], profiled=matches,
                            **{"class": c["class"]}))
        if s["cpu"]["free"] >= 1 and s["mem"]["free_mib"] > 0:
            cpu.append(dict(host=h, free_cpus=s["cpu"]["free"], free_mem_mib=s["mem"]["free_mib"], profiled=matches))
        queued.extend(dict(id=j["id"], host=h, blocked_reason=j.get("blocked_reason") or "") for j in s["jobs"]
                      if j["project"] == project and j["state"] == "queued")
    signature = local.digest(sorted((c["host"], c["gpu"]) for c in gpu if c["profiled"]))
    return dict(project=project, ts=now, slots=gpu, cpu=cpu, queued=queued, signature=signature,
                unprofiled_hosts=sorted({c["host"] for c in gpu if not c["profiled"]}))

