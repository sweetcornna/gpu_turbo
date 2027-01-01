import hashlib
import base64
import json
from pathlib import Path
import re
import time

from gpu_turbo import kernel
from gpu_turbo.kernel.lifecycle import profile_key
from . import daemon, probe, store
from .common import (LOG_CHUNK, VERSION, WATCH_BATCH, WATCH_SECONDS, atomic, check, identifier, locked,
                     number, policy, policy_hash, strings)

WRITES = {"submit", "exec", "cancel", "release", "set_policy", "shutdown", "migrate_out", "migrate_done"}


def string(value):
    return isinstance(value, str) and "\0" not in value


def normalize(spec, p, now):
    jid = identifier(spec["id"])
    kind = spec.get("kind", "batch")
    check(kind in ("reserve", "batch"), "invalid kind")
    res = dict(gpus=[1, 1], vram_mib=None, fixed_vram=False, exclusive=False, light=False,
               cpus=None, fixed_cpus=False, mem_mib=0, fixed_mem=False, mps=True)
    res.update(spec["res"])
    gpus = res["gpus"]
    check(isinstance(gpus, list) and len(gpus) == 2 and all(type(n) is int for n in gpus)
          and 0 <= gpus[0] <= gpus[1] and (gpus[0] or not gpus[1]), "invalid GPU range")
    for k in ("cpus", "vram_mib", "mem_mib"):
        v = res[k]
        check(v is None and k != "mem_mib" or type(v) is int and v >= 0, "invalid " + k)
    for k in ("light", "exclusive", "mps", "fixed_vram", "fixed_cpus", "fixed_mem"):
        check(type(res[k]) is bool, "invalid " + k)
    check(not res["fixed_cpus"] or res["cpus"], "fixed_cpus requires positive cpus")
    check(not res["fixed_mem"] or res["mem_mib"], "fixed_mem requires positive mem_mib")
    if gpus == [0, 0] and res["cpus"] is None:
        res["cpus"] = 1
    check(not res["fixed_vram"] or (gpus[0] and res["vram_mib"]), "fixed_vram requires GPUs and positive vram_mib")
    variants = spec["variants"]
    check(isinstance(variants, dict) and p["host"] in variants, "no variant for " + p["host"])
    for v in variants.values():
        check(isinstance(v, dict) and string(v["cwd"]) and Path(v["cwd"]).is_absolute(), "invalid cwd")
        check(string(v.get("setup", "")), "invalid setup")
        env = v.get("env", {})
        check(isinstance(env, dict) and all(k and "=" not in k and string(k) and string(val)
                                            for k, val in env.items()), "invalid env")
    owner = spec["owner"]
    check(isinstance(owner, dict) and string(owner["session"]), "invalid owner")
    j = dict(id=jid, prev=spec.get("prev"), group=spec.get("group"), array_index=spec.get("array_index"),
             name=spec.get("name", jid), project=spec["project"], profile=spec.get("profile"),
             owner=owner, session=owner["session"], kind=kind, command=spec.get("command"),
             variants=variants, host=p["host"], hosts=list(variants), after=spec.get("after", []), res=res,
             tags=spec.get("tags", []), priority=spec.get("priority", 50),
             time_limit_s=spec.get("time_limit_s"), idle_timeout_s=spec.get("idle_timeout_s"),
             retries_oom=spec.get("retries_oom", 2), claim_ttl_s=spec.get("claim_ttl_s", p["claim_ttl_s"]),
             enqueued_at=spec.get("enqueued_at", now), arrived_at=now, run_ids=spec.get("run_ids", []),
             gpus=[], starving=False, pinned=bool(spec.get("after")), skipped_since=None, blocked_reason=None, retry_gpu_uuid=None,
             run=None, attempt=0, waits=[])
    for k in ("project", "name"):
        check(string(j[k]) and j[k], "invalid " + k)
    for k in ("profile", "prev", "group"):
        check(j[k] is None or string(j[k]), "invalid " + k)
    check(j["array_index"] is None or type(j["array_index"]) is int, "invalid array_index")
    check(strings(j["after"]) and strings(j["tags"]), "invalid after or tags")
    for k in ("time_limit_s", "idle_timeout_s"):
        check(j[k] is None or number(j[k]), "invalid " + k)
    for k in ("claim_ttl_s", "enqueued_at", "priority"):
        check(number(j[k]), "invalid " + k)
    check(type(j["retries_oom"]) is int and j["retries_oom"] >= 0, "invalid retries_oom")
    if j["prev"] is not None:
        j["attempt"] = spec.get("attempt", 0)
        check(type(j["attempt"]) is int and j["attempt"] >= 0, "invalid attempt")
        j["retry_gpu_uuid"] = spec.get("retry_gpu_uuid")
        check(j["retry_gpu_uuid"] is None or string(j["retry_gpu_uuid"]), "invalid retry_gpu_uuid")
        if "pending_oom_cap" in spec:
            check(type(spec["pending_oom_cap"]) is bool, "invalid pending_oom_cap")
            j["pending_oom_cap"] = spec["pending_oom_cap"]
    if kind == "batch":
        check(string(j["command"]) and j["command"], "batch requires command")
        if not j["run_ids"] and "run_id" in spec:
            j["run_ids"] = [spec["run_id"]]
        ids = j["run_ids"]
        check(strings(ids) and len(ids) == 1 + j["retries_oom"], "supply one run_id per possible attempt")
        check(len(set(map(identifier, ids))) == len(ids), "duplicate run_id in spec")
    else:
        check(j["run_ids"] == [], "reserve receives run_id at exec")
    j["profile"] = profile_key(j)
    j["declared_vram_mib"] = spec.get("declared_vram_mib", res["vram_mib"])
    check(j["declared_vram_mib"] is None or type(j["declared_vram_mib"]) is int and j["declared_vram_mib"] >= 0,
          "invalid declared_vram_mib")
    j["queued_at"] = j["enqueued_at"]
    j["state"] = "held" if j["after"] else "queued"
    return j


def submit(db, specs, p, now):
    check(isinstance(specs, list), "jobs must be an array")
    result = []
    for spec in specs:
        jid = spec.get("id") if isinstance(spec, dict) else None
        item = dict(id=jid)
        result.append(item)
        try:
            identifier(jid)
            existing = db.execute("SELECT state FROM jobs WHERE id=?", (jid,)).fetchone()
            if existing:
                item.update(status="duplicate", state=existing[0])
                continue
            j = normalize(spec, p, now)
            parents = []
            for dep in j["after"]:
                rows = store.jobs(db, "WHERE id=?", (dep,))
                check(rows, "unknown dependency " + dep)
                parent = rows[0]
                if parent["state"] in ("migrating", "moved"):
                    item.update(to=parent["to"], successor=parent["successor"])
                    raise ValueError("dependency " + dep + " is " + parent["state"])
                parents.append(parent)
            for rid in j["run_ids"]:
                check(not used_id(db, rid), "run_id already exists: " + rid)
        except (ValueError, KeyError, TypeError) as exc:
            item.update(status="rejected", reason=str(exc))
            continue
        db.execute("INSERT INTO jobs VALUES (?,?,?)", (jid, j["state"], "{}"))
        store.save(db, j)
        db.executemany("INSERT INTO batch_ids VALUES (?,?)", [(rid, jid) for rid in j["run_ids"]])
        for parent in parents:
            parent["pinned"] = True
            store.save(db, parent)
        store.event(db, p["host"], "job.queued", j, dict(state=j["state"]), now)
        item.update(status="accepted", state=j["state"])
    return dict(jobs=result)


def used_id(db, rid):
    return db.execute("SELECT id FROM batch_ids WHERE id=? UNION ALL SELECT run_id FROM runs WHERE run_id=?",
                      (rid, rid)).fetchone()


def job_by_id(db, args):
    found = store.jobs(db, "WHERE id=?", (identifier(args["id"]),))
    check(found, "unknown job " + args["id"])
    return found[0]


def mutate(db, home, op, a, p, now):
    if op == "submit":
        return submit(db, a["jobs"], p, now)
    if op == "migrate_out":
        j = job_by_id(db, a)
        dest, successor = a["to"], identifier(a["successor"])
        check(dest in j["variants"] and dest != p["host"] and successor != j["id"], "invalid migration route")
        # The surrounding BEGIN IMMEDIATE serializes this decision with grants and dependency pins.
        if j["state"] != "queued" or j["pinned"] or now - j["arrived_at"] <= 60:
            return dict(job=None)
        j.update(state="migrating", to=dest, successor=successor)
        store.save(db, j)
        return dict(job=j)
    if op == "migrate_done":
        j = job_by_id(db, a)
        check(j["state"] in ("migrating", "moved"), "job is not migrating")
        if j["state"] == "migrating":
            j["state"] = "moved"
            store.save(db, j)
            store.event(db, p["host"], "job.moved", j, dict(to=j["to"], successor=j["successor"]), now)
        return dict(id=j["id"])
    if op == "exec":
        rid = identifier(a["run_id"])
        j = job_by_id(db, a)
        if used_id(db, rid):
            return dict(status="duplicate", run_id=rid)
        check(j["kind"] == "reserve" and string(a["command"]) and a["command"], "invalid reserve exec")
        check(j["state"] == "granted" and not kernel.claim_expired(
            j, j["granted_at"], j.get("last_end"), False, now), "reserve is not claimable")
        store.new_run(db, home, j, rid, a["command"], p, now)
        store.save(db, j)
        return dict(status="accepted", run_id=rid)
    if op in ("cancel", "release"):
        actor = a.get("requested_by")
        check(actor is None or string(actor), "invalid requesting session")
        if op == "cancel" and "group" in a:
            check(string(a["group"]) and a["group"], "invalid group")
            selected = [j for j in store.jobs(db) if j["group"] == a["group"]]
        elif op == "cancel" and "pending_job" in a:
            jid = identifier(a["id"])
            selected = store.jobs(db, "WHERE id=?", (jid,))
            if not selected:
                j = normalize(a["pending_job"], p, now)
                check(j["id"] == jid, "pending job id mismatch")
                # A late submit will see this terminal ID and cannot launch the command.
                db.execute("INSERT INTO jobs VALUES (?, 'queued', '{}')", (jid,))
                selected = [j]
        else:
            selected = [job_by_id(db, a)]
        ids, forwards = [], []
        target = "released" if op == "release" else "cancelled"
        for j in selected:
            if op == "cancel" and j["state"] in ("migrating", "moved"):
                forwards.append(j)
                continue
            ids.append(j["id"])
            if op == "release":
                check(j["kind"] == "reserve" and j["state"] in ("granted", "running", "starting", "orphaned"),
                      "not releasable")
            if j["state"] in ("queued", "held", "granted"):
                store.release(db, j, now)
                j.update(state=target, reason=op)
                store.event(db, p["host"], "job.cancelled" if op == "cancel" else "job.finished",
                            j, dict(state=target, reason=op, requested_by=actor), now)
            elif j["state"] in ("starting", "running", "orphaned"):
                if j.get("intent") != target:
                    j.update(intent=target, intent_by=actor)
            store.save(db, j)
        return dict(ids=ids, **(dict(redirects=forwards) if forwards else {}))
    if op == "set_policy":
        check(isinstance(a["policy"], dict), "policy must be an object")
        updated = policy(home, a["policy"])
        store.put(db, "policy_pending", updated)
        return dict(policy_hash=policy_hash(updated))
    store.put(db, "shutdown", time.monotonic())
    return dict(shutdown=True)


def event_page(db, a):
    cursor, limit = a.get("cursor", 0), a.get("limit", 100)
    check(type(cursor) is int and cursor >= 0 and type(limit) is int and limit > 0, "invalid cursor or limit")
    clauses, args = ["id>?"], [cursor]
    for k in ("session", "project", "job", "kind"):
        if k in a:
            check(string(a[k]), "invalid " + k)
            clauses.append(k + "=?")
            args.append(a[k])
    rows = db.execute("SELECT * FROM events WHERE " + " AND ".join(clauses) + " ORDER BY id LIMIT ?", args + [limit])
    events = [dict(r, data=json.loads(r["data"])) for r in rows]
    # Earlier event records kept the name and requested VRAM only in the job specification.
    specs = {}
    for e in events:
        jid, data = e["job"], e["data"]
        if jid and "name" not in data:
            if jid not in specs:
                specs[jid] = store.jobs(db, "WHERE id=?", (jid,))
            for j in specs[jid]:
                data["name"] = j["name"]
                if e["kind"] == "job.finished" and j["attempt"] <= 1:
                    data["declared_vram_mib"] = j["res"]["vram_mib"]
                if e["kind"] == "job.finished" and data.get("state") == "oom":
                    following = db.execute("SELECT kind FROM events WHERE job=? AND id>? ORDER BY id LIMIT 1",
                                           (jid, e["id"])).fetchone()
                    if following and following[0] == "job.requeued":
                        data["job_state"] = "queued"
    return dict(events=events, cursor=events[-1]["id"] if events else cursor)


def wait(db, a):
    timeout = a.get("timeout_s", 50)
    check(number(timeout) and timeout <= 50, "timeout_s must be between 0 and 50")
    states = a.get("states", [])
    check(strings(states) and (not states or "id" in a), "states require id")
    end = time.monotonic() + timeout
    while True:
        with store.transaction(db):
            j = job_by_id(db, a) if "id" in a else None
            page = event_page(db, dict(a, job=j["id"]) if j else a) if "cursor" in a or not states else {}
        if page.get("events") or (j and j["state"] in states):
            return dict(page, job=j, timed_out=False)
        left = end - time.monotonic()
        if left <= 0:
            return dict(page, job=j, timed_out=True)
        time.sleep(min(0.1, left))


def watch(db, a):
    """Return matching positions only. Never mix payloads or advance cursors."""
    checks, timeout = a.get("checks"), a.get("timeout_s", 0)
    check(number(timeout) and timeout <= WATCH_SECONDS, "invalid watch timeout")
    check(isinstance(checks, list) and 1 <= len(checks) <= WATCH_BATCH, "invalid watch size")
    for c in checks:
        check(isinstance(c, dict), "invalid watch")
        if "id" in c:
            identifier(c["id"])
            check(strings(c.get("states")) and c["states"], "invalid watch states")
        else:
            check(string(c.get("session")) and type(c.get("cursor")) is int
                  and 0 <= c["cursor"] < 2**63, "invalid watch cursor")
    end = time.monotonic() + timeout
    last_version = None
    while True:
        version = db.execute("PRAGMA data_version").fetchone()[0]
        if version != last_version:
            last_version = version
            ready = []
            with store.transaction(db):
                for i, c in enumerate(checks):
                    if "id" in c:
                        row = db.execute("SELECT state FROM jobs WHERE id=?", (c["id"],)).fetchone()
                        # Wake the owner on disappearance so info can resolve
                        # a redirect or surface the missing job.
                        if row is None or row[0] in c["states"]:
                            ready.append(i)
                    elif db.execute("SELECT 1 FROM events WHERE session=? AND id>? LIMIT 1",
                                    (c["session"], c["cursor"])).fetchone():
                        ready.append(i)
            if ready:
                return dict(ready=ready)
        left = end - time.monotonic()
        if left <= 0:
            return dict(ready=[])
        time.sleep(min(0.15, left))


def package_hash():
    archive = getattr(__loader__, "archive", None)
    if archive:
        return hashlib.sha256(Path(archive).read_bytes()).hexdigest()
    from gpu_turbo.controller.transport import content_hash
    return content_hash()


def list_jobs(db, a):
    history = a.get("history", 0)
    check(type(history) is int and history >= 0, "invalid history")
    if "ids" in a:
        check(strings(a["ids"]), "invalid job IDs")
        rows = [job for jid in dict.fromkeys(a["ids"]) for job in store.jobs(db, "WHERE id=?", (jid,))
                if a.get("all") or history or job["state"] in store.LIVE_STATES]
    else:
        rows = store.jobs(db, "" if a.get("all") or history else "WHERE state IN " + store.LIVE)
    rows = [j for j in rows if all(j[k] == a[k] for k in ("session", "project", "group") if k in a)]
    if history:
        ended = dict(db.execute("SELECT job,max(ts) FROM events WHERE kind IN "
                                "('job.finished','job.cancelled','lease.expired','job.moved') GROUP BY job"))
        past = [j for j in rows if j["state"] not in store.LIVE_STATES]
        for j in past:
            j["ended_at"] = ended.get(j["id"], j.get("last_end", j["enqueued_at"]))
        rows = [j for j in rows if j["state"] in store.LIVE_STATES]
        rows.extend(sorted(past, key=lambda j: j["ended_at"], reverse=True)[:history])
    if a.get("details"):
        by_id = {j["id"]: j for j in rows}
        for jid, data in db.execute("SELECT job_id,data FROM leases " +
                                    ("" if history else "WHERE released_at IS NULL ") + "ORDER BY granted_at"):
            j = by_id.get(jid)
            if j is not None:
                lease = json.loads(data)
                if lease["granted_at"] == j.get("granted_at"):
                    j.setdefault("allocation", []).append(lease)
    return dict(jobs=rows)


def tail_offset(f, lines):
    """Find the suffix matching bytes.splitlines(keepends=True) in bounded memory."""
    end = size = f.seek(0, 2)
    if not lines:
        return size
    while end:
        start = max(0, end - LOG_CHUNK)
        f.seek(start)
        chunk = f.read(end - start)
        # Leave an initial LF for the preceding block in case it follows CR.
        if start and chunk.startswith(b"\n"):
            start += 1
            chunk = chunk[1:]
        breaks = [m.end() for m in re.finditer(rb"\r\n?|\n", chunk) if start + m.end() < size]
        if len(breaks) >= lines:
            return start + breaks[-lines]
        lines -= len(breaks)
        end = start
    return 0


def log_chunk(db, a):
    if "run_id" in a:
        row = db.execute("SELECT log FROM runs WHERE run_id=?", (identifier(a["run_id"]),)).fetchone()
    else:
        row = db.execute("SELECT log FROM runs WHERE job_id=? ORDER BY n DESC LIMIT 1",
                         (identifier(a["id"]),)).fetchone()
    check(row, "unknown run")
    offset, limit = a.get("offset", 0), a.get("limit", LOG_CHUNK)
    check(type(offset) is int and offset >= 0 and type(limit) is int and limit > 0, "invalid offset or limit")
    tail = a.get("tail")
    check(tail is None or (type(tail) is int and tail >= 0 and not offset), "invalid tail")
    try:
        with Path(row[0]).open("rb") as f:
            if tail is not None:
                offset = tail_offset(f, tail)
            f.seek(offset)
            data = f.read(limit)
    except FileNotFoundError:
        data = b""
    return dict(text=data.decode(errors="replace"), data_b64=base64.b64encode(data).decode(),
                offset=offset + len(data))


def read_op(db, home, op, a, p):
    if op == "hello":
        return dict(version=VERSION, content_hash=package_hash(), v=1, policy_hash=policy_hash(p), daemon_alive=locked(home / "daemon.lock"))
    if op == "status":
        raw = store.meta(db, "raw", {})
        fresh_probe = time.time() - raw.get("ts", 0) > 5
        if fresh_probe:
            raw, _, _ = probe.sample(db, home, p, raw)
        with store.transaction(db):
            status = probe.snapshot(db, home, store.effective(db, home), raw)
            if fresh_probe:
                starts = dict(db.execute("SELECT job_id,started_at FROM runs WHERE ended_at IS NULL"))
                status["gpus"] = [kernel.reconcile_card(c, starts, status["profiles"], status["policy"],
                                                        raw["ts"], False)["card"] for c in status["gpus"]]
                status["gpus"] = kernel.mark_capped(status["gpus"], status["policy"])
            return probe.public_snapshot(status)
    if op == "wait":
        return wait(db, a)
    if op == "watch":
        return watch(db, a)
    if op == "logs":
        # Release the SQLite read snapshot before scanning a large file.
        return log_chunk(db, a)
    with store.transaction(db):
        if op == "events":
            return event_page(db, a)
        if op == "list":
            return list_jobs(db, a)
        if op == "info":
            j = job_by_id(db, a)
            runs = [dict(r) for r in db.execute("SELECT * FROM runs WHERE job_id=? ORDER BY n", (j["id"],))]
            ls = [dict(json.loads(r[0]), released_at=r[1]) for r in db.execute(
                "SELECT data,released_at FROM leases WHERE job_id=? ORDER BY granted_at", (j["id"],))]
            for r in runs:
                del r["nonce"], r["launch"]
                r["peaks"] = json.loads(r["peaks"])
            item = dict(job=j, runs=runs, leases=ls)
            if a.get("dependents", True):
                candidates = store.jobs(db, "WHERE data LIKE ?", ("%" + json.dumps(j["id"]) + "%",))
                item["dependents"] = [other["id"] for other in candidates if j["id"] in other["after"]]
            return item
        if op == "report":
            since = a.get("since", 0)
            check(number(since), "invalid since")
            return store.report(db, since)
        raise ValueError("unknown operation: " + op)


def error(code, message):
    return dict(ok=False, error=dict(code=code, message=message))


def mismatch(req, p):
    client = req.get("client", {})
    check(isinstance(client, dict), "invalid client")
    version = client.get("version", VERSION)
    check(string(version) and re.fullmatch(r"\d+\.\d+\.\d+", version), "invalid client version")
    versions = tuple(map(int, version.split("."))), tuple(map(int, VERSION.split(".")))
    newer = versions[0] > versions[1]
    if req["v"] != 1:
        return error("version_mismatch", "deploy newer node" if newer else "unsupported protocol; upgrade gtb")
    if req["op"] not in ("hello", "shutdown", "set_policy"):
        if newer:
            return error("version_mismatch", "deploy newer node")
        if "policy_hash" in client and client["policy_hash"] != policy_hash(p):
            return error("policy_mismatch", "push policy")


def handle(home, req):
    check(isinstance(req, dict) and string(req["op"]), "invalid request")
    op, args = req["op"], req["args"]
    check(isinstance(args, dict), "args must be an object")
    if not daemon.ensure(home):
        return error("daemon_not_running", "daemon not running; wake requested")
    db = store.connect(home)
    try:
        if op not in WRITES:
            p = store.effective(db, home)
            return mismatch(req, p) or dict(ok=True, result=read_op(db, home, op, args, p))
        req_id = identifier(req["req_id"])
        with store.transaction(db, True):
            replay = db.execute("SELECT response FROM requests WHERE req_id=?", (req_id,)).fetchone()
            if replay:
                return json.loads(replay[0])
            p = store.effective(db, home)
            incompatible = mismatch(req, p)
            if incompatible:
                return incompatible
            now = time.time()
            db.execute("SAVEPOINT operation")
            try:
                result = mutate(db, home, op, args, p, now)
                response = dict(ok=True, result=result)
            except (KeyError, ValueError, TypeError) as exc:
                db.execute("ROLLBACK TO operation")
                response = error("invalid_request", str(exc))
            db.execute("RELEASE operation")
            db.execute("INSERT INTO requests VALUES (?,?,?)", (req_id, now, json.dumps(response)))
        (home / "wake").touch()
        if response["ok"] and op in ("cancel", "release"):
            # 先提交意图。即使 RPC 在写文件前中断，daemon 也能继续处理。
            for jid in response["result"]["ids"]:
                j, = store.jobs(db, "WHERE id=?", (jid,))
                if j["state"] in ("starting", "running"):
                    folder = home / "runs" / j["run"]
                    if folder.is_dir():
                        atomic(folder / "cancel", dict(reason=j["intent"]))
        return response
    finally:
        db.close()
