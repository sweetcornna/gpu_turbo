from contextlib import closing, contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import secrets
import sqlite3
import time

from gpu_turbo.node.common import DEFAULTS, atomic, check, policy, read_json

SLOT_MIN_MIB = 4096

class Failure(RuntimeError):
    def __init__(self, message, code=125):
        super().__init__(message)
        self.code = code


def uid(prefix, seed=None):
    alphabet = "0123456789abcdefghjkmnpqrstvwxyz"
    n = secrets.randbits(50) if seed is None else int(digest(seed)[:13], 16)
    return prefix + "-" + "".join(alphabet[(n >> shift) & 31] for shift in range(45, -1, -5))


def paths():
    alternate = os.environ.get("GPU_TURBO_CTL_HOME")
    if alternate:
        root = Path(alternate).resolve()
        return root / "fleet.json", root
    return Path.home() / ".config/gpu-turbo/fleet.json", Path.home() / ".local/state/gpu-turbo"


def default_fleet():
    defaults = {k: DEFAULTS[k] for k in (
        "vram_margin_mib", "foreign_headroom_mib", "clean_threshold_mib", "squeeze_foreign",
        "reserve_empty", "reserve_patience_s", "starvation_after_s", "elastic", "cpu_reserve", "mem_reserve_mib")}
    defaults["slot_min_mib"] = SLOT_MIN_MIB
    hosts = {
        "3090": dict(ssh=["3090", "lab-3090"], reserve_empty=2, scratch="/data/me/gpu-turbo",
                     tags=["ampere", "bf16", "24g", "bigdisk"]),
        "l40": dict(ssh=["l40", "lab-l40"], gpus_allowed=[0, 1, 2], clean_threshold_mib=1536,
                    scratch="/home/me/gpu-turbo", tags=["ada", "bf16", "fp8", "48g"]),
        "4090x4": dict(ssh=["4090x4"], scratch="/dev/shm/gpu-turbo", log_dir="/dev/shm/gpu-turbo/logs",
                       tags=["ada", "bf16", "fp8", "24g", "bigram"]),
        "4090x2": dict(ssh=["4090x2"], scratch="/dev/shm/gpu-turbo", tags=["ada", "bf16", "fp8", "24g"]),
        "v100x4": dict(ssh=["v100x4"], scratch="/dev/shm/gpu-turbo", tags=["volta", "fp16", "32g"]),
    }
    return dict(version=1, defaults=defaults, hosts=hosts)


@contextmanager
def lock(path, blocking=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
            return
        yield True


def fleet(init=False):
    path, _ = paths()
    if init:
        with lock(path.with_suffix(".lock")):
            if not path.exists():
                atomic(path, default_fleet())
    if not path.exists():
        raise Failure("请先运行 gtb fleet init")
    value = read_json(path)
    check(isinstance(value, dict) and value.get("version") == 1 and isinstance(value.get("hosts"), dict)
          and isinstance(value.get("defaults"), dict), "invalid fleet.json")
    minimum = value["defaults"].setdefault("slot_min_mib", SLOT_MIN_MIB)
    check(type(minimum) is int and minimum > 0, "invalid slot_min_mib")
    for host, cfg in value["hosts"].items():
        check(isinstance(cfg, dict) and isinstance(cfg.get("ssh"), list) and cfg["ssh"] and all(
            isinstance(a, str) and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.@-]*", a) for a in cfg["ssh"]), "invalid ssh list")
        policy(Path("/"), overrides(value, host))
    return value


def overrides(config, host):
    fields = dict(config["defaults"])
    fields.pop("slot_min_mib", None)
    fields.update(config["hosts"][host])
    del fields["ssh"]
    return dict(fields, host=host)


def context(cwd=None):
    cwd = Path.cwd() if cwd is None else Path(cwd).resolve()
    root, profile = cwd, {}
    for path in (cwd, *cwd.parents):
        if (path / ".gpu-turbo.json").exists():
            profile = read_json(path / ".gpu-turbo.json")
            check(isinstance(profile, dict) and isinstance(profile.get("project"), str)
                  and isinstance(profile.get("hosts"), dict), "invalid project file")
            for host, variant in profile["hosts"].items():
                check(isinstance(variant, dict) and isinstance(variant.get("cwd"), str)
                      and Path(variant["cwd"]).is_absolute(), "invalid cwd for " + host)
            root = path
            break
        if (path / ".git").exists():
            root = path
            break
    agent, sid = identity(cwd)
    return dict(session=sid, project=profile.get("project", root.name), root=root, cwd=str(cwd),
                owner=dict(session=sid, agent=agent, controller=socket.gethostname()), profile=profile)


def identity(cwd):
    agent, sid = "shell", None
    for name, key in (("codex", "CODEX_THREAD_ID"), ("agy", "ANTIGRAVITY_CONVERSATION_ID"),
                      ("claude-code", "CLAUDE_CODE_SESSION_ID")):
        if os.environ.get(key):
            agent, sid = name, os.environ[key]
            break
    sid = os.environ.get("GPU_TURBO_SESSION") or sid or agent + "-" + digest(str(cwd))[:16]
    return agent, sid


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def session_path(sid):
    # Platform session IDs can also be paths.
    name = sid if re.fullmatch(r"[\w-][\w.-]*", sid) and len(sid.encode()) < 200 else digest(sid)
    return paths()[1] / "sessions" / (name + ".json")


@contextmanager
def follow_terminals(sid, ids):
    marker = session_path(sid).with_name(uid("follow") + ".lock")
    with lock(marker):
        with session(sid) as s:
            s.setdefault("following", {})[marker.name] = list(ids)
        try:
            yield
        finally:
            with session(sid) as s:
                del s["following"][marker.name]
                marker.unlink()


def followed_targets(state):
    targets = set()
    for name, ids in list(state.get("following", {}).items()):
        marker = session_path(state["session"]).with_name(name)
        # A killed foreground reader releases its lock before it can acknowledge the result.
        with lock(marker, blocking=False) as abandoned:
            if abandoned:
                del state["following"][name]
                marker.unlink()
            else:
                targets.update(ids)
    return targets


def replace_jobs(sid, old, new, host=None):
    path = session_path(sid)
    with lock(path.with_suffix(".lock")):
        if path.exists():
            s = read_json(path)
            tracked = [s["jobs"], *s.get("following", {}).values()]
            if any(old.intersection(ids) for ids in tracked):
                for ids in tracked:
                    ids[:] = list(dict.fromkeys(new if jid in old else jid for jid in ids))
                if host:
                    locations = s.setdefault("job_hosts", {})
                    for jid in old:
                        locations.pop(jid, None)
                    locations[new] = host
                    s["submitted_at"] = time.time()
                atomic(path, s)


@contextmanager
def session(sid, save=True):
    path = session_path(sid)
    with lock(path.with_suffix(".lock")):
        if path.exists():
            data = read_json(path)
        else:
            cwd = Path.cwd()
            data = dict(session=sid, agent=identity(cwd)[0], project=cwd.name, cwd=str(cwd),
                        last_used=0, jobs=[], cursors={}, idle_sig_reported=None, idle_reported_at=0,
                        idle_acked=False, stop_nudged_at=0, waiter=None, last_batch=[])
        data.setdefault("stop_nudged", {})
        data.setdefault("submitted_hosts", {})
        data.setdefault("unread", [data["last_batch"]] if data["last_batch"] else [])
        yield data
        if save:
            atomic(path, data)


def configured_hosts():
    return fleet()["hosts"] if paths()[0].exists() else {}


def fleet_cache(data):
    hosts = configured_hosts()
    for key in ("hosts", "received", "requested", "event_heads", "invalidated"):
        if key in data:
            data[key] = {h: v for h, v in data[key].items() if h in hosts}
    return data


def load_cache(path):
    data = fleet_cache(read_json(path)) if path.exists() else dict(hosts={}, event_heads={}, ts=0)
    # Older caches only recorded the pump time or the arrival of each reply.
    received = data.setdefault("received", {})
    requested = data.setdefault("requested", {})
    for h in data["hosts"]:
        requested.setdefault(h, received.setdefault(h, data["ts"]))
    return data


def recent_hosts(data):
    """Keep old job locations available without advertising stale capacity."""
    cutoff = time.time() - 60
    return {h: s for h, s in data["hosts"].items()
            if data["received"][h] >= cutoff and
            data["requested"][h] >= max(cutoff, data.get("invalidated", {}).get(h, 0))}


def cache():
    path = paths()[1] / "cache/fleet.json"
    with lock(path.with_suffix(".lock")):
        return load_cache(path)


def save_cache(data):
    path = paths()[1] / "cache/fleet.json"
    with lock(path.with_suffix(".lock")):
        atomic(path, fleet_cache(data))


def events_path(sid):
    return paths()[1] / "cache/events" / (digest(sid) + ".json")


def event_cache(path):
    pages = read_json(path) if path.exists() else {}
    hosts = configured_hosts()
    current = {h: events for h, events in pages.items() if h in hosts}
    if "@requests" in pages:
        current["@requests"] = [e for e in pages["@requests"] if e["host"] in hosts]
    return current


def cached_events(sid):
    path = events_path(sid)
    with lock(path.with_suffix(".lock")):
        return event_cache(path)


def rejected_request(req_id, event):
    path = events_path(event["session"])
    with session(event["session"]) as state, lock(path.with_suffix(".lock")):
        pages = event_cache(path)
        errors = pages.setdefault("@requests", [])
        if not any(e["req_id"] == req_id for e in errors):
            number = max(state.get("request_head", 0), errors[-1]["id"] if errors else 0) + 1
            state["request_head"] = number
            errors.append(dict(event, id=number, ts=time.time(), req_id=req_id))
            atomic(path, pages)


def publish_events(h, events):
    sessions = {}
    for event in events:
        if event["session"] is not None:
            sessions.setdefault(event["session"], []).append(event)
    for sid, new in sessions.items():
        with session(sid, save=False) as state:
            cursor = state["cursors"].get(h, 0)
        path = events_path(sid)
        with lock(path.with_suffix(".lock")):
            inbox = event_cache(path)
            # Replaying a page after a crash must leave one copy of each event.
            by_id = {e["id"]: e for e in inbox.get(h, []) + new if e["id"] > cursor}
            inbox[h] = [by_id[i] for i in sorted(by_id)]
            atomic(path, inbox)


def project_hosts(project, hosts=None):
    path = paths()[1] / "cache/projects" / (digest(project) + ".json")
    with lock(path.with_suffix(".lock")):
        known = configured_hosts()
        if hosts is None:
            return [h for h in read_json(path) if h in known] if path.exists() else []
        atomic(path, [h for h in hosts if h in known])

def outcomes(spec=None, host=None, state=None, reason=None, requested_by=None):
    path = paths()[1] / "cache/outcomes.json"
    with lock(path.with_suffix(".lock")):
        records = read_json(path) if path.exists() else {}
        known = configured_hosts()
        current = {k: r for k, r in records.items() if r["job"]["host"] is None or r["job"]["host"] in known}
        if spec is not None and spec["id"] not in records:
            sid = spec["owner"]["session"]
            high = path.with_name("outcomes-head.json")
            last = max((r["event"]["id"] for r in records.values()), default=0)
            number = max(last, read_json(high) if high.exists() else 0) + 1
            event = dict(host=host, id=number, ts=time.time(), kind="job.cancelled", project=spec["project"],
                         group=spec.get("group"), session=sid, job=spec["id"],
                         data=dict(state=state, reason=reason, name=spec.get("name")))
            if requested_by is not None:
                event["data"]["requested_by"] = requested_by
            current[spec["id"]] = dict(job=dict(spec, host=host, session=sid, state=state, reason=reason), event=event)
            atomic(path, current)
        # Earlier controllers recorded migration refusals even though the source kept retrying.
        return {key: row for key, row in current.items()
                if not (row["job"].get("prev") and row["job"]["state"] == "rejected")}


def clear_rejections(ids):
    path = paths()[1] / "cache/outcomes.json"
    with lock(path.with_suffix(".lock")):
        if path.exists():
            records = read_json(path)
            known = configured_hosts()
            removed = [jid for jid, row in records.items() if
                       (row["job"]["host"] is not None and row["job"]["host"] not in known) or
                       (jid in ids and row["job"]["state"] == "rejected")]
            if removed:
                # Session cursors may have advanced past a record that is about to disappear.
                high = path.with_name("outcomes-head.json")
                last = max(records[jid]["event"]["id"] for jid in removed)
                atomic(high, max(last, read_json(high) if high.exists() else 0))
                for jid in removed:
                    del records[jid]
                atomic(path, records)


def _index_rows(db, rows):
    for j in rows:
        jid = j["id"]
        db.execute("""INSERT INTO routes VALUES (?,?,?,?)
                      ON CONFLICT(id) DO UPDATE SET host=coalesce(excluded.host,host),
                        prev=coalesce(excluded.prev,prev), successor=coalesce(excluded.successor,successor)
                      WHERE (excluded.host IS NOT NULL AND host IS NOT excluded.host)
                         OR (excluded.prev IS NOT NULL AND prev IS NOT excluded.prev)
                         OR (excluded.successor IS NOT NULL AND successor IS NOT excluded.successor)""",
                   (jid, j.get("host"), j.get("prev"), j.get("successor")))
        # A held job's original dependencies survive dispatch with after=[].
        if j.get("after"):
            db.execute("DELETE FROM deps WHERE child=?", (jid,))
            db.executemany("INSERT INTO deps VALUES (?,?,?)",
                           ((jid, i, parent) for i, parent in enumerate(j["after"])))


def job_index(rows=(), *, ids=(), related=False):
    """Update only changed routes. Read the requested migration chains in one snapshot."""
    path = paths()[1] / "cache/job-index.sqlite3"
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(str(path), timeout=30)) as db, db:
        if not db.execute("PRAGMA user_version").fetchone()[0]:
            path.chmod(0o600)
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("PRAGMA user_version").fetchone()[0]:
                db.execute("CREATE TABLE routes(id TEXT PRIMARY KEY, host TEXT, prev TEXT, successor TEXT)")
                db.execute("CREATE TABLE deps(child TEXT, seq INTEGER, parent TEXT, PRIMARY KEY(child,seq))")
                db.execute("CREATE INDEX parents ON deps(parent)")
                legacy = path.with_suffix(".json")
                if legacy.exists():
                    _index_rows(db, (dict(entry, id=jid) for jid, entry in read_json(legacy).items()))
                db.execute("PRAGMA user_version=1")
        elif rows or ids:
            db.execute("BEGIN IMMEDIATE" if rows else "BEGIN")
        _index_rows(db, rows)
        if not ids:
            return {}
        hosts = configured_hosts()
        index, visited, todo = {}, set(), list(ids)
        while todo:
            jid = todo.pop()
            if jid in visited:
                continue
            visited.add(jid)
            row = db.execute("SELECT host,prev,successor FROM routes WHERE id=?", (jid,)).fetchone()
            if not row or row[0] and row[0] not in hosts:
                continue
            entry = index[jid] = {k: v for k, v in zip(("host", "prev", "successor"), row) if v}
            if row[2]:
                todo.append(row[2])
            if related:
                if row[1]:
                    todo.append(row[1])
                parents = [r[0] for r in db.execute("SELECT parent FROM deps WHERE child=? ORDER BY seq", (jid,))]
                if parents:
                    entry["after"] = parents
                entry["dependents"] = [child for child, host in db.execute(
                    "SELECT child,host FROM deps JOIN routes ON child=id WHERE parent=?", (jid,))
                    if not host or host in hosts]
        return index


def group_members(group, jobs=None):
    # Only the submitting controller knows the complete set, including held
    # and undelivered members. Store original IDs so moves resolve normally.
    path = paths()[1] / "cache/groups" / (digest(group) + ".json")
    if jobs is None:
        return read_json(path) if path.exists() else None
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic(path, [j["id"] for j in jobs])


def update_snapshots(hosts, requested_at, heads=None):
    path = paths()[1] / "cache/fleet.json"
    with lock(path.with_suffix(".lock")):
        data = load_cache(path)
        invalidated = data.setdefault("invalidated", {})
        for h, snap in hosts.items():
            # A slow response can arrive after a new poll, cancel or release.
            if requested_at < max(data["requested"].get(h, 0), invalidated.get(h, 0)):
                continue
            if "unreachable" in snap:
                invalidated[h] = requested_at
                continue
            data["hosts"][h] = snap
            data["requested"][h] = requested_at
            data["received"][h] = time.time()
        if heads is not None:
            data["event_heads"].update(heads)
            data["ts"] = time.time()
        atomic(path, fleet_cache(data))
        return recent_hosts(data)


def finish_cached_jobs(host, ids, state):
    path = paths()[1] / "cache/fleet.json"
    with lock(path.with_suffix(".lock")):
        data = load_cache(path)
        data.setdefault("invalidated", {})[host] = time.time()
        for j in data["hosts"].get(host, {}).get("jobs", []):
            if j["id"] in ids:
                j["state"] = state
        atomic(path, fleet_cache(data))


def read_session_location(sid, jid):
    root = paths()[1]
    known = configured_hosts()
    def session_host(state):
        location = state.get("job_hosts", {}).get(jid)
        if location in known:
            return location
        used = {h for hosts in state.get("submitted_hosts", {}).values() for h in hosts}
        if jid in state["jobs"] and len(used) == 1 and used.issubset(known):
            return used.pop()

    def event_host(batches):
        for batch in batches:
            for e in batch:
                if e.get("job") == jid and e["host"] in known:
                    return e["host"]
                if e["kind"] == "job.moved" and e["data"]["successor"] == jid and e["data"]["to"] in known:
                    return e["data"]["to"]

    with session(sid, save=False) as state:
        host = event_host([state["last_batch"]] + state["unread"]) or session_host(state)
    if host:
        return host
    # Older controllers have no index. Their event pages and session files still identify the node.
    for path in (root / "cache/events").glob("*.json"):
        with lock(path.with_suffix(".lock")):
            host = event_host(read_json(path).values())
        if host:
            return host
    for path in (root / "sessions").glob("*.json"):
        with lock(path.with_suffix(".lock")):
            state = read_json(path)
        host = event_host([state["last_batch"]] + state.get("unread", [])) or session_host(state)
        if host:
            return host
