import os
from pathlib import Path
import queue
import threading
import subprocess
import time

from gpu_turbo.kernel.lifecycle import claim_deadline
from gpu_turbo.node.store import LIVE_STATES
from . import local, placement, watch
from .client import Client
from .transport import parallel

_registered = set()


def project_of(cwd):
    return local.context(cwd)["project"]


def fleet_aliases():
    return list(dict.fromkeys(a for host in local.fleet()["hosts"].values() for a in host["ssh"]))


def session_state(session):
    with local.session(session, save=False) as s:
        return s

def cached():
    data = local.cache()
    background_pump(data, 60)
    return data


def background_pump(data, max_age):
    cfg, root = local.paths()
    if time.time() - data["ts"] > max_age and cfg.exists():
        stamp = root / "cache/pump-request"
        with local.lock(stamp.with_suffix(".lock")):
            if not stamp.exists() or time.time() - stamp.stat().st_mtime > 20:
                stamp.touch()
                gtb = Path(__file__).resolve().parents[3] / "bin/gtb"
                # A plugin update can remove the old cache directory while
                # its waiter is still running. The installed launcher is stable.
                if not gtb.is_file():
                    gtb = Path.home() / ".local/bin/gtb"
                subprocess.Popen([str(gtb), "pump"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, start_new_session=True)


def jobs(data):
    return [j for s in data["hosts"].values() for j in s.get("jobs", []) if j["state"] in LIVE_STATES
            and j.get("intent") not in ("cancelled", "released")]


def session_brief(session, project):
    data = cached()
    rows = [j for j in jobs(data) if j["project"] == project]
    if not rows:
        return ""
    oldest = min(data.get("received", {}).get(j["host"], data["ts"]) for j in rows)
    age = time.time() - oldest
    suffix = " (cache %.0fs old)" % age if age > 60 else ""
    return "gtb: %s — %d active%s\n%s" % (project, len(rows), suffix, ", ".join(
        "%s %s@%s" % (j["id"], j["state"], j["host"]) for j in rows))


def terminal_delivery(e, state, followed):
    if e["job"] in state.get("foreground_seen", ()) or e["data"].get("requested_by") == state["session"]:
        return "shown"
    if e["job"] in followed or e.get("group") in followed:
        return "following"
    return "notify"


def consume(state, pages, idle=None):
    found, cursors = state.pop("deferred_terminals", []), {}
    for h, events in pages.items():
        cursor = state["cursors"].get(h, 0)
        fresh = [e for e in events if e["id"] > cursor and e["session"] == state["session"]]
        if fresh:
            found.extend(fresh)
            cursors[h] = max(e["id"] for e in fresh)
    batch = []
    followed = local.followed_targets(state) if found else set()
    for e in sorted(found, key=lambda e: (e["ts"], e["host"] or "", e["id"])):
        if terminal_event(e):
            state.get("job_hosts", {}).pop(e["job"], None)
            delivery = terminal_delivery(e, state, followed)
            if delivery == "following":
                state.setdefault("deferred_terminals", []).append(e)
            if delivery != "notify":
                continue
        # Progress advances the cursor. The node retains the full history
        # for events --all, so do not rewrite it on every waiter heartbeat.
        if actionable(e):
            batch.append(e)
    if idle:
        batch.append(dict(kind="capacity.idle", data=idle))
        remember_idle(state, idle)
    if batch:
        state["unread"].append(batch)
        state["last_batch"] = batch
    state["cursors"].update(cursors)
    return batch


def foreground_seen(state, ids):
    if not ids:
        return
    state["foreground_seen"] = sorted(set(state.get("foreground_seen", [])).union(ids))
    for jid in ids:
        state.get("job_hosts", {}).pop(jid, None)

    def remaining(batch):
        return [e for e in batch if not (terminal_event(e) and e["job"] in ids)]
    if state.get("deferred_terminals"):
        state["deferred_terminals"] = remaining(state["deferred_terminals"])
    state["unread"] = list(filter(None, map(remaining, state["unread"])))
    state["last_batch"] = remaining(state["last_batch"])


def inbox(sid):
    pages = local.cached_events(sid)
    pages["@controller"] = [r["event"] for r in local.outcomes().values() if r["event"]["session"] == sid]
    return pages


def pending_events(session):
    cached()
    pages = inbox(session)
    with local.session(session) as state:
        batch = consume(state, pages)
        if batch:
            state["unread"].pop()
        return batch


def capacity(project, session=None, hosts=None):
    session = session or local.identity(os.getcwd())[1]
    profiled = local.project_hosts(project) or session_state(session)["submitted_hosts"].get(project, [])
    return placement.capacity(local.recent_hosts(cached()) if hosts is None else hosts, project, profiled)


def reportable(state, idle, *, new_only=True):
    slots = [c for c in idle["slots"] if c["profiled"]]
    if not slots or state["idle_acked"]:
        return None
    if new_only and (idle["signature"] == state["idle_sig_reported"] or time.time() - state["idle_reported_at"] < 1800):
        return None
    return dict(idle, slots=slots)


def stop_idle(session, project):
    return reportable(session_state(session), capacity(project, session))


def unclaimed_grants(session):
    return [dict(id=j["id"], host=j["host"], gpus=j["gpus"], claim_by=claim_deadline(j))
            for j in jobs(cached()) if j["session"] == session and j["state"] == "granted"]


def has_active_jobs(session):
    data = cached()
    if any(j["session"] == session for j in jobs(data)):
        return True
    state = session_state(session)
    configured = local.configured_hosts()
    for host in set(state.get("job_hosts", {}).values()).intersection(configured):
        # StopWaiter may start before the first snapshot following submission arrives.
        if host not in data["hosts"] or data["requested"][host] < state["submitted_at"]:
            return True
    return pending_submission(session)


def pending_submission(session):
    outbox = local.paths()[1] / "outbox"
    with local.lock(outbox / ".lock"):
        return any(j["owner"]["session"] == session for p in outbox.glob("*.json")
                   for j in local.read_json(p)["request"]["args"].get("jobs", []))


def live(waiter):
    if waiter is None or time.time() - waiter["heartbeat"] > 90:
        return False
    try:
        os.kill(waiter["pid"], 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def register_waiter(session, kind):
    with local.session(session) as s:
        if live(s["waiter"]) and (kind, s["waiter"]["kind"]) != ("wait", "stop-hook"):
            return False
        now = time.time()
        s["waiter"] = dict(pid=os.getpid(), kind=kind, started_at=now, heartbeat=now)
        _registered.add((session, os.getpid()))
        return True


def clear_waiter(session):
    _registered.discard((session, os.getpid()))
    with local.session(session) as s:
        if s["waiter"] and s["waiter"]["pid"] == os.getpid():
            s["waiter"] = None


def has_live_waiter(session):
    with local.session(session, save=False) as s:
        return live(s["waiter"])


def mark_stop_nudged(session, kind, key):
    with local.session(session) as s:
        s["stop_nudged"][kind] = key
        s["stop_nudged_at"] = time.time()
        if kind == "idle":
            s.update(idle_sig_reported=key, idle_reported_at=s["stop_nudged_at"])


def remember_idle(s, idle):
    s.update(idle_sig_reported=idle["signature"], idle_reported_at=time.time())


def terminal_event(e):
    return (e["kind"] in ("job.cancelled", "lease.expired") or
            e["kind"] == "job.finished" and e["data"].get("job_state") not in ("queued", "granted"))


def actionable(e):
    return (terminal_event(e) or e["kind"] in ("job.requeued", "lease.expiring", "job.idle",
                                               "gpu.overcommit", "capacity.idle", "request.rejected") or
            (e["kind"] == "job.granted" and e["data"].get("claim_by") is not None))


def fresh_events(client, sid):
    return session_events(client, sid, history=False)


def session_events(client, sid, history):
    with local.session(sid, save=False) as state:
        cursors = dict(state["cursors"])
    hosts = session_hosts(client, state, local.cache()["hosts"])
    return _read_events(client, sid, {} if history else cursors, hosts)


def session_hosts(client, state, snaps):
    used = {h for hosts in state["submitted_hosts"].values() for h in hosts}
    used.update(state.get("job_hosts", {}).values())
    used.update(h for h, snap in snaps.items() if any(j["session"] == state["session"] for j in snap.get("jobs", [])))
    return set(client.hosts).intersection(used | set(state["cursors"]))


def _read_events(client, sid, cursors, hosts):
    pages = parallel(sorted(hosts), lambda h: client.event_pages(h, cursors.get(h, 0), session=sid))
    merged = inbox(sid)
    for h, events in pages.items():
        if isinstance(events, list):
            combined = {e["id"]: e for e in merged.get(h, []) + events}
            merged[h] = list(combined.values())
    return merged


def wait_actionable(session, project, timeout_s):
    client = Client()
    end = float("inf") if timeout_s is None else time.monotonic() + timeout_s
    next_pump = 0
    replies = queue.Queue()
    polling = set()
    stopped = threading.Event()

    def poll_complete(host, events):
        actions = [e for e in events if actionable(e)]
        if not actions:
            return False
        state = session_state(session)
        ended = {e["job"] for e in actions if terminal_event(e)}
        if not any(h == host and jid not in ended for jid, h in state.get("job_hosts", {}).items()):
            return True
        followed = {jid for ids in state.get("following", {}).values() for jid in ids}
        return any(e["id"] > state["cursors"].get(host, 0) and
                   (not terminal_event(e) or terminal_delivery(e, state, followed) == "notify") for e in actions)

    def poll(host, cursor):
        try:
            while not stopped.is_set():
                remaining = min(50, end - time.monotonic())
                if remaining <= 0:
                    return
                ready = watch.ready(client, host, dict(cursor=cursor, session=session), remaining, stopped)
                if stopped.is_set():
                    return
                if not ready:
                    continue
                reply = client.read(host, "events", cursor=cursor, session=session)
                events = reply["events"]
                if events:
                    cursor = events[-1]["id"]
                    done = poll_complete(host, events)
                    replies.put((host, events, done))
                    if done:
                        return
        except Exception as exc:
            # Surface worker errors at the same CLI boundary as synchronous reads.
            replies.put((host, exc, True))

    pages, failed = {}, set()
    try:
        while True:
            state = session_state(session)
            tick = not pages and time.monotonic() >= next_pump
            if tick:
                next_pump = time.monotonic() + 30
                failed.clear()
            if "job_hosts" in state:
                active = set(state["job_hosts"].values())
            else:
                active = {h for hosts in state["submitted_hosts"].values() for h in hosts if state["jobs"]}
            for h in active.intersection(client.hosts) - polling - failed - pages.keys():
                if time.monotonic() < end:
                    polling.add(h)
                    threading.Thread(target=poll, args=(h, state["cursors"].get(h, 0)), daemon=True).start()
            if tick:
                data = local.cache()
                # Fleet maintenance can take longer than a short job. Never
                # block its completion on an unrelated host's SSH timeout.
                background_pump(data, 20)
                hosts = session_hosts(client, state, data["hosts"])
                if not hosts and not state["jobs"]:
                    hosts = [h for h in client.hosts if data["hosts"].get(h, {}).get("deployed")]
                pages = _read_events(client, session, state["cursors"], hosts)
            followed = {jid for ids in state.get("following", {}).values() for jid in ids}
            finished = {h for h, events in pages.items() if h in client.hosts and any(
                e["id"] > state["cursors"].get(h, 0) and terminal_event(e) and
                terminal_delivery(e, state, followed) == "notify" for e in events)}
            if finished:
                client.snapshots(sorted(finished))
                data = local.cache()
            idle = capacity(project, session, local.recent_hosts(data)) if tick or finished else None
            with local.session(session, save=tick or bool(pages) or bool(state.get("deferred_terminals"))) as s:
                if (session, os.getpid()) in _registered:
                    if not s["waiter"] or s["waiter"]["pid"] != os.getpid():
                        return []
                    s["waiter"]["heartbeat"] = time.time()
                batch = consume(s, pages, reportable(s, idle) if idle else None)
                if batch:
                    return batch
            if time.monotonic() >= end:
                return []
            # A concurrent foreground wait, events command or prompt hook
            # may already have delivered the last terminal event.
            if (s["jobs"] and s.get("job_hosts") == {} and not s.get("deferred_terminals")
                    and not pending_submission(session) and not session_state(session).get("job_hosts")):
                return None
            if pages:
                pages = {}
                continue
            remaining = min(end, next_pump) - time.monotonic()
            try:
                h, reply, done = replies.get(timeout=max(0, min(1, remaining)))
            except queue.Empty:
                continue
            if done:
                polling.remove(h)
            if isinstance(reply, local.Failure):
                failed.add(h)
            elif isinstance(reply, Exception):
                raise reply
            else:
                pages[h] = reply
    finally:
        stopped.set()


def idle_line(idle):
    groups = {}
    for c in idle["slots"]:
        if not c["profiled"]:
            continue
        key = c["host"], c["free_mib"], c["class"]
        groups.setdefault(key, []).append(str(c["gpu"]))
    cards = " · ".join("%s GPU%s %.1fG%s" % (h, ",".join(indices), free / 1024, " shared" if kind != "clean" else "")
                       for (h, free, kind), indices in groups.items())
    blocked = " · ".join("%s %s" % (j["id"], j["blocked_reason"] or "queued") for j in idle["queued"])
    return "IDLE for project %s: %s%s — gtb submit / gtb idle --ack" % (
        idle["project"], cards, (" · " + blocked) if blocked else "")


def render(events):
    from .output import events_text
    return events_text([e for e in events if actionable(e)])
