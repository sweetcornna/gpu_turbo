import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback

from gpu_turbo import kernel
from gpu_turbo.kernel.lifecycle import claim_deadline, profile_key, suggested_vram
from . import mps, probe, store
from .common import acquire, atomic, locked, node_command, read_json, service_env
from .supervisor import orphan_signal


def grant(db, home, status, now):
    p = status["policy"]
    decision = kernel.schedule(status, status, p, now)
    jobs = {j["id"]: j for j in status["jobs"]}
    cards = {c["uuid"]: c for c in status["gpus"]}
    for jid, cap in decision["retry_caps"].items():
        jobs[jid]["res"]["vram_mib"] = cap
        del jobs[jid]["pending_oom_cap"]
    for g in decision["grants"]:
        j = jobs[g["job"]]
        state = "starting" if j["kind"] == "batch" else "granted"
        changed = db.execute("UPDATE jobs SET state=? WHERE id=? AND state='queued'", (state, j["id"]))
        if not changed.rowcount:
            continue
        j.update(state=state, gpus=[l["gpu_index"] for l in g["leases"]], granted_at=now,
                 starving=False, skipped_since=None, blocked_reason=None, expiring=False)
        j["waits"].append([j["queued_at"], now])
        j["granted_cpus"] = g["cpus"]
        for lease in g["leases"]:
            db.execute("INSERT INTO leases VALUES (?,?,?,NULL,?)",
                       (j["id"], lease["gpu_uuid"], now, json.dumps(lease)))
        if state == "starting":
            store.new_run(db, home, j, j["run_ids"][-1 - j["retries_oom"]], j["command"], p, now)
        for lease in g["leases"]:
            cards[lease["gpu_uuid"]]["leases"].append(dict(lease, run=j["run"], name=j["name"],
                                                         session=j["session"], util=None))
        data = dict(run=j["run"], gpus=j["gpus"], reserved_mib=[l["reserved_mib"] for l in g["leases"]])
        if any(str(l.get("gpu_uuid", "")).startswith("NPU-") for l in g["leases"]):
            data["accelerator"] = "npu"
        if state == "granted":
            data["claim_by"] = claim_deadline(j)
        store.event(db, p["host"], "job.granted", j, data, now)
        store.save(db, j)
    for jid, fields in decision["queue"].items():
        job = jobs[jid]
        reason = fields["blocked_reason"]
        old = job["blocked_reason"]
        if reason != old:
            if (now - job.get("blocked_reason_at", 0) <= 30 and
                    re.sub(r"-?\d+(?:\.\d+)?", "#", reason) == re.sub(r"-?\d+(?:\.\d+)?", "#", old or "")):
                fields["blocked_reason"] = old
            else:
                job["blocked_reason_at"] = now
        if jid in decision["retry_caps"] or any(job[k] != v for k, v in fields.items()):
            job.update(fields)
            store.save(db, job)
    for c in status["gpus"]:
        c.update(kernel.classify(dict(c, drain_job=decision["drains"].get(c["uuid"])), p))
    status["gpus"] = kernel.mark_capped(status["gpus"], p)
    status["last_grant_at"] = decision["last_grant_at"]
    store.put(db, "drains", decision["drains"])
    store.put(db, "last_grant_at", decision["last_grant_at"])


def observe_run(home, r, excluded):
    folder = home / "runs" / r["run_id"]
    started = folder / "started.json"
    ended = folder / "exit.json"
    if not started.exists() and not ended.exists():
        return None, None, None
    lock = acquire(folder / "run.lock", shared=True)
    try:
        stamp = read_json(started)["ts"] if started.exists() else None
        if lock is None:
            return stamp, None, None
        if ended.exists():
            return stamp, read_json(ended), None
        if stamp is not None:
            members = probe.processes({r["nonce"]}, set(), excluded)
            return stamp, None, list(map(int, members))
        return None, None, None
    finally:
        if lock is not None:
            lock.close()


def profile_updates(db, status, updates):
    status["profiles"].update(updates)
    db.executemany("INSERT OR REPLACE INTO profiles VALUES (?,?)",
                   [(k, json.dumps(v)) for k, v in updates.items()])


def finish(db, j, r, state, reason, code, end, status, launch_failed=False):
    cards = status["gpus"]
    p = status["policy"]
    mine = [l for c in cards for l in c["leases"] if l["job"] == j["id"]]
    peaks = json.loads(r["peaks"])
    data = dict(state=state, reason=reason, run=r["run_id"], exit_code=code,
                reserved_mib=[l["reserved_mib"] for l in mine], peak_mib=[peaks.get(l["gpu_uuid"], 0) for l in mine])
    data["gpus"] = list(j["gpus"])
    if r["started_at"] is not None:
        data["runtime_s"] = max(0, end - r["started_at"])
    data["declared_vram_mib"] = j.get("declared_vram_mib", j["res"]["vram_mib"])
    if mine:
        data["suggested_vram_mib"] = suggested_vram(max(data["peak_mib"]))
    db.execute("UPDATE runs SET state=?,reason=?,ended_at=?,exit_code=? WHERE run_id=?",
               (state, reason, end, code, r["run_id"]))
    j.update(state=state, reason=reason, last_end=end, run=None, expiring=False)
    if state == "oom" and mine:
        victim = max(mine, key=lambda l: l["peak_mib"])
        retry = j if j["kind"] == "batch" else dict(j, retries_oom=0)
        outcome = kernel.oom_outcome(retry, victim["gpu_uuid"], cards, status["profiles"], p)
        if j["kind"] == "batch":
            j.update(outcome["job"])
        profile_updates(db, status, outcome["profiles"])
        for l in outcome["leases"]:
            store.save_lease(db, l)
            for other in next(c["leases"] for c in cards if c["uuid"] == l["gpu_uuid"]):
                if other["job"] == l["job"]:
                    other.update(l)
        if j["state"] == "queued":
            j["queued_at"] = end
    elif state in ("succeeded", "failed") and mine and not launch_failed:
        key = profile_key(j)
        samples = [dict(peak_mib=v) for v in data["peak_mib"]]
        profile_updates(db, status, {key: kernel.record_peak(status["profiles"].get(key, {}), samples)})
    if j["kind"] == "reserve" and j.get("intent"):
        j["state"] = j["intent"]
        store.release(db, j, end)
    elif j["kind"] == "reserve" and not launch_failed and state not in ("lost", "released", "cancelled"):
        j["state"] = "granted"
    else:
        store.release(db, j, end)
    data["job_state"] = j["state"]
    if state in ("cancelled", "released") and j.get("intent_by") is not None:
        data["requested_by"] = j["intent_by"]
    store.event(db, p["host"], "job.cancelled" if state == "cancelled" else "job.finished", j, data, end)
    if j["state"] == "queued":
        store.event(db, p["host"], "job.requeued", j, dict(run=r["run_id"], reason="oom"), end)
    store.save(db, j)


def card_accounting(db, status, now):
    p = status["policy"]
    active = db.execute("SELECT job_id,run_id,started_at,peaks FROM runs WHERE ended_at IS NULL").fetchall()
    starts = {r["job_id"]: r["started_at"] for r in active}
    peaks = {r["job_id"]: json.loads(r["peaks"]) for r in active}
    utils = {}
    previous = store.meta(db, "overcommitted", {})
    jobs = {j["id"]: j for j in status["jobs"]}
    for c in status["gpus"]:
        key = c["uuid"]
        result = kernel.reconcile_card(c, starts, status["profiles"], p, now, previous.get(key, False))
        c.update(result["card"])
        for l in c["leases"]:
            jid = l["job"]
            utils.setdefault(jid, []).append(l.get("util") if c["healthy"] else None)
            if c["healthy"]:
                store.save_lease(db, l)
                if jid in peaks:
                    peaks[jid][key] = max(peaks[jid].get(key, 0), l["observed_mib"])
        previous[key] = result["overcommitted"]
        for jid in result["notify_jobs"]:
            store.event(db, p["host"], "gpu.overcommit", jobs[jid], dict(gpu_uuid=key), now)
    store.put(db, "overcommitted", previous)
    db.executemany("UPDATE runs SET peaks=? WHERE run_id=?",
                   [(json.dumps(peaks[r["job_id"]]), r["run_id"]) for r in active
                    if json.loads(r["peaks"]) != peaks[r["job_id"]]])
    return utils


def reconcile_run(db, home, status, raw, nonces, j, r, seen, utils, now):
    p = status["policy"]
    stamp, exit_info, orphans = seen
    folder = home / "runs" / r["run_id"]
    if stamp is not None and r["state"] == "starting":
        r.update(state="running", started_at=stamp)
        db.execute("UPDATE runs SET state='running',started_at=? WHERE run_id=?", (stamp, r["run_id"]))
        # Account the real start on this tick, even after a delayed launch.
        j.update(state="running", started_at=stamp)
        store.save(db, j)
        store.event(db, p["host"], "job.started", j, dict(run=r["run_id"]), stamp)
    if exit_info is not None or orphans == []:
        state, reason, code, end = "lost", "supervisor disappeared", None, now
        launch_failed = False
        if exit_info is not None:
            code, reason, end = exit_info["exit_code"], exit_info["reason"], exit_info["ts"]
            launch_failed = exit_info.get("launch_failed", False)
            reason = j.get("intent") or reason
            if reason in ("timeout", "idle_timeout", "cancelled", "released"):
                state = "timeout" if reason == "idle_timeout" else reason
            elif launch_failed:
                state = "failed"
            else:
                tail = ""
                if code and Path(r["log"]).exists():
                    with open(r["log"], "rb") as f:
                        f.seek(max(0, os.fstat(f.fileno()).st_size - 65536))
                        tail = f.read().decode(errors="replace")
                state = kernel.exit_state(code, tail)
        affected = set(j["gpus"])
        finish(db, j, r, state, reason, code, end, status, launch_failed=launch_failed)
        del nonces[r["nonce"]]
        j.pop("observed_cpus", None)
        j.pop("observed_rss_mib", None)
        # 同一轮下一次授予要看到释放后的容量，已经结束的 nonce 也不能再抵扣预留。
        cards = [c for c in raw["cards"] if c["index"] in affected]
        leases = [l for c in status["gpus"] if c["index"] in affected for l in c["leases"]
                  if l["job"] != j["id"] or j["state"] == "granted"]
        for l in leases:
            if l["job"] == j["id"]:
                l["run"] = None
        drains = {c["uuid"]: c["drain_job"] for c in status["gpus"] if c["index"] in affected}
        refreshed = [kernel.classify(dict(c, drain_job=drains.get(c["uuid"])), p)
                     for c in kernel.account_gpus(cards, leases, raw["procs"], nonces, p)]
        status["gpus"] = sorted([c for c in status["gpus"] if c["index"] not in affected] + refreshed,
                                key=lambda c: c["index"])
    elif orphans:
        if r["state"] != "orphaned":
            db.execute("UPDATE runs SET state='orphaned' WHERE run_id=?", (r["run_id"],))
            j["state"] = "orphaned"
            store.save(db, j)
        if j.get("intent"):
            if "orphan_cancel_at" not in j:
                j["orphan_cancel_at"] = now
                store.save(db, j)
            errors = {}
            sig = signal.SIGKILL if now - j["orphan_cancel_at"] >= p["term_grace_s"] else signal.SIGTERM
            spec = json.loads(r["launch"])
            if spec.get("mps"):
                # As the supervisor does: end MPS GPU work before the signal (mps.terminate).
                checked = set(j.get("mps_checked", []))
                pids = {pid for pid in orphans if pid not in checked and mps.dies_from(pid, sig)}
                if pids:
                    mps.note(folder, mps.terminate(mps.pipe_env(spec["env"]), pids, sig, timeout=5))
                    j["mps_checked"] = sorted(checked | pids)
                    store.save(db, j)
            for pid in orphans:
                error = orphan_signal(pid, r["nonce"], sig)
                if error:
                    errors[str(pid)] = error
            if errors and errors != j.get("signal_errors"):
                j["signal_errors"] = errors
                store.save(db, j)
    elif stamp is not None:
        actions = kernel.run_actions(j, r, utils, now, p["idle_warn_s"])
        if (actions["idle_since"], actions["idle_warned"]) != (r["idle_since"], r["idle_warned"]):
            db.execute("UPDATE runs SET idle_since=?,idle_warned=? WHERE run_id=?",
                       (actions["idle_since"], actions["idle_warned"], r["run_id"]))
        for action in actions["actions"]:
            if action == "job.idle":
                store.event(db, p["host"], action, j, dict(run=r["run_id"]), now)
            elif not r["intent"]:
                r["intent"] = action
                db.execute("UPDATE runs SET intent=? WHERE run_id=?", (action, r["run_id"]))
    intent = j.get("intent") or r["intent"]
    if intent and folder.is_dir() and orphans is None and exit_info is None:
        if not (folder / "cancel").exists() or read_json(folder / "cancel")["reason"] != intent:
            atomic(folder / "cancel", dict(reason=intent))


def reconcile_queue(db, p, now, jobs):
    # Live jobs and their direct predecessors are sufficient, even on nodes
    # that have retained years of job history.
    states = {j["id"]: j["state"] for j in jobs}
    for parent in {pid for j in jobs if j["state"] == "held" for pid in j["after"]} - states.keys():
        row = db.execute("SELECT state FROM jobs WHERE id=?", (parent,)).fetchone()
        if row:
            states[parent] = row[0]
    for j in jobs:
        if j["state"] not in ("held", "granted"):
            continue
        kind, data = None, {}
        if j["state"] == "held":
            action = kernel.dependency_action(j, states)
            if action:
                j.update(action)
                states[j["id"]] = j["state"]
                kind = "job.queued" if j["state"] == "queued" else "job.cancelled"
                if j["state"] == "queued":
                    j["queued_at"] = now
                data = action
        else:
            expiry = claim_deadline(j)
            if now > expiry:
                store.release(db, j, now)
                j["state"], kind = "expired", "lease.expired"
            elif not j["expiring"] and expiry - now <= min(60, j["claim_ttl_s"] / 2):
                j["expiring"], kind = True, "lease.expiring"
                data = dict(claim_by=expiry)
        if kind:
            store.save(db, j)
            store.event(db, p["host"], kind, j, data, now)


def count_day(db, status, now):
    day = time.strftime("%Y-%m-%d", time.gmtime(now))
    db.execute("INSERT OR IGNORE INTO host_day VALUES (?,0,0,0,0,0)", (day,))
    sample = store.meta(db, "day_sample")
    if sample:
        start, counts = sample
        while start < now:
            stop = min(now, (int(start) // 86400 + 1) * 86400)
            day = time.strftime("%Y-%m-%d", time.gmtime(start))
            db.execute("INSERT OR IGNORE INTO host_day VALUES (?,0,0,0,0,0)", (day,))
            db.execute("""UPDATE host_day SET total=total+?,leased=leased+?,external=external+?,
                       idle=idle+?,idle_while_queue_empty=idle_while_queue_empty+? WHERE day=?""",
                       [n * (stop - start) for n in counts] + [day])
            start = stop
    cards = [g for g in status["gpus"] if g["allowed"] and g["healthy"]]
    leased = sum(bool(g["leases"]) for g in cards)
    external = sum(not g["leases"] and g["external_mib"] > status["policy"]["clean_threshold_mib"] for g in cards)
    idle = len(cards) - leased - external
    waiting = any(j["state"] == "queued" for j in status["jobs"])
    store.put(db, "day_sample", [now, [len(cards), leased, external, idle, 0 if waiting else idle]])


def share_cap(db, status, now):
    """Advance the node-local record of how steady other users' memory is on each card."""
    p = status["policy"]
    if p.get("gpu_cap_share"):
        p["gpu_share_state"] = kernel.watch_others(status["gpus"], p, p["gpu_share_state"], now)
        store.put(db, "gpu_share_state", p["gpu_share_state"])
        status["gpus"] = kernel.mark_capped(status["gpus"], p)


def extra_cap(db, status, now):
    """Advance the node-local extra-card state, log its changes and count per day how it went."""
    p = status["policy"]
    if not p.get("gpu_cap_extra"):
        return
    old = p["gpu_cap_state"]
    new = kernel.extra_cards(status["gpus"], p, old, status["cpu"], now)
    p["gpu_cap_state"] = new
    store.put(db, "gpu_cap_state", new)
    status["gpus"] = kernel.mark_capped(status["gpus"], p)
    index = {c["uuid"]: c["index"] for c in status["gpus"]}
    before, after = set(old.get("draining", ())), set(new["draining"])
    notes = ["GPU%s %s" % (index.get(u), what) for what, changed in (
        ("starts to drain", after - before), ("no longer drains", before - after)) for u in changed]
    more = new["leased"] - max(old.get("leased", new["leased"]), p["gpu_cap"])
    if more > 0:
        notes.append("opened %d extra" % more)
    if notes:
        print("%s extra cards: %s; %d held, %d empty" % (time.strftime("%F %T"), ", ".join(sorted(notes)),
              new["leased"], new["empty"]), file=sys.stderr, flush=True)
    days = store.meta(db, "gpu_cap_days", {})
    day = days.setdefault(time.strftime("%F", time.localtime(now)),
                          dict(seconds=0, none_empty=0, extra=0, opened=0, drained=0))
    passed = min(max(0, now - old.get("ts", now)), 120)
    day["seconds"] += passed
    day["none_empty"] += passed * (old.get("empty") == 0)
    day["extra"] += passed * max(0, old.get("leased", 0) - p["gpu_cap"])
    day["shared"] = day.get("shared", 0) + passed * old.get("shared", 0)
    day["opened"] += max(0, more)
    day["drained"] += len(after - before)
    store.put(db, "gpu_cap_days", dict(sorted(days.items())[-30:]))


def tick(db, home):
    with store.transaction(db, True):
        p = store.flush_policy(db, home)
    previous = store.meta(db, "raw", {})
    raw, runs, excluded = probe.sample(db, home, p, previous)
    expired = []
    observed = {r["run_id"]: observe_run(home, r, excluded) for r in runs}
    now = time.time()
    with store.transaction(db, True):
        p = store.effective(db, home)
        store.put(db, "raw", raw)
        status = probe.snapshot(db, home, p, raw)
        utils = card_accounting(db, status, now)
        if raw["failures"] and raw["failures"] != previous.get("failures"):
            store.event(db, p["host"], "host.probe_failed", {}, dict(errors=raw["failures"]), now)
        jobs = {j["id"]: j for j in status["jobs"]}
        runs = db.execute("SELECT * FROM runs WHERE ended_at IS NULL").fetchall()
        nonces = {r["nonce"]: r["job_id"] for r in runs}
        for r in runs:
            if r["run_id"] in observed:
                j = jobs[r["job_id"]]
                reconcile_run(db, home, status, raw, nonces, j, dict(r), observed[r["run_id"]],
                              utils.get(j["id"], []), now)
        reconcile_queue(db, p, now, status["jobs"])
        status["jobs"] = [j for j in jobs.values() if j["state"] in store.LIVE_STATES]
        for c in status["gpus"]:
            c["leases"] = [l for l in c["leases"] if jobs[l["job"]]["state"] != "expired"]
        status.update(kernel.account_host(raw["cpu"], raw["mem"], status["jobs"], p, raw["ts"]))
        share_cap(db, status, now)
        extra_cap(db, status, now)
        grant(db, home, status, now)
        count_day(db, status, now)
        if now - store.meta(db, "last_cleanup", 0) >= 3600:
            db.execute("DELETE FROM events WHERE ts<?", (now - 7 * 86400,))
            db.execute("DELETE FROM requests WHERE ts<?", (now - 86400,))
            cutoff = now - p["log_retention_days"] * 86400
            expired = db.execute("SELECT run_id,log FROM runs WHERE ended_at<=?", (cutoff,)).fetchall()
            store.put(db, "last_cleanup", now)
    for rid, log in expired:
        for path, remove in ((Path(log), Path.unlink), (home / "runs" / rid, shutil.rmtree)):
            try:
                remove(path)
            except FileNotFoundError:
                continue
            except OSError as exc:
                print("cleanup %s: %s" % (path, exc), file=sys.stderr, flush=True)
    return probe.public_snapshot(status)


def launch(home, r, intent):
    folder = home / "runs" / r["run_id"]
    folder.mkdir(parents=True, exist_ok=True)
    lock = acquire(folder / "run.lock", shared=True)
    if lock is None:
        return False
    with lock:
        if (folder / "started.json").exists() or (folder / "exit.json").exists():
            return False
        if r["dispatch_count"] >= 4:
            reason = "supervisor failed before started.json after 3 relaunches"
            atomic(folder / "exit.json", dict(ts=time.time(), exit_code=125, reason=reason, launch_failed=True))
            raise OSError(reason)
        if not (folder / "launch.json").exists():
            spec = json.loads(r["launch"])
            Path(r["log"]).parent.mkdir(parents=True, exist_ok=True)
            Path(spec["env"]["GPU_TURBO_SCRATCH"]).mkdir(parents=True, exist_ok=True)
            atomic(folder / "launch.json", spec)
        if intent:
            atomic(folder / "cancel", dict(reason=intent))
        subprocess.Popen(node_command("supervise", r["run_id"]), env=service_env(),
                         start_new_session=True, stdin=subprocess.DEVNULL)
        return True


def dispatch(db, home, status):
    now = time.time()
    due = db.execute("""SELECT * FROM runs WHERE state='starting'
                        AND (dispatched_at IS NULL OR dispatched_at<=?)""",
                     (now - status["policy"]["supervisor_retry_s"],)).fetchall()
    for r in due:
        r = dict(r)
        card = json.loads(r["launch"]).get("mps")
        problem = None
        if card is not None:
            # Outside the transaction: starting a control daemon takes a moment and RPCs must not wait.
            try:
                mps.start(home, status["policy"], card)
            except mps.Unavailable as exc:
                problem = str(exc)
        with store.transaction(db, True):
            j, = store.jobs(db, "WHERE id=?", (r["job_id"],))
            intent = j.get("intent") or r["intent"]
            if problem is not None and not (home / "runs" / r["run_id"] / "launch.json").exists():
                # The job still runs, on the same card without MPS; only the owner's view records why.
                r["launch"] = json.dumps(mps.without(json.loads(r["launch"])))
                db.execute("UPDATE runs SET launch=? WHERE run_id=?", (r["launch"], r["run_id"]))
                store.event(db, status["policy"]["host"], "mps.unavailable", j,
                            dict(run=r["run_id"], gpu_uuid=card, reason=problem), now)
            try:
                started = launch(home, r, intent)
            except OSError as exc:
                finish(db, j, r, intent or "failed", str(exc), 125, now, status, launch_failed=True)
            else:
                if started:
                    db.execute("UPDATE runs SET dispatched_at=?,dispatch_count=dispatch_count+1 WHERE run_id=?",
                               (now, r["run_id"]))


def tick_interval(status):
    busy = any(j["state"] in ("queued", "starting") for j in status["jobs"])
    return status["policy"]["tick_busy_s" if busy else "tick_idle_s"]


def serve(home, lock, generation_start):
    with lock, store.connect(home) as db:
        lock.seek(0)
        lock.truncate()
        lock.write(str(os.getpid()))
        lock.flush()
        # daemon 离线期间没有采样，不能把这段时间记在上一次的卡状态上。
        db.execute("DELETE FROM meta WHERE key='day_sample'")
        (home / "snapshot.json").unlink(missing_ok=True)
        wake = home / "wake"
        wake.touch()
        idle_mps = {}
        while True:
            before = wake.stat().st_mtime_ns
            status = tick(db, home)
            dispatch(db, home, status)
            in_use = {json.loads(row[0]).get("mps") for row in db.execute(
                "SELECT launch FROM runs WHERE ended_at IS NULL")}
            if status["policy"].get("accelerator") != "npu" and not any(
                    str(c.get("uuid", "")).startswith("NPU-") for c in status["gpus"]):
                mps.reap(home, status["policy"], in_use, idle_mps, time.time())
            with store.transaction(db, True):
                requested = store.meta(db, "shutdown")
                if requested is not None:
                    db.execute("DELETE FROM meta WHERE key='shutdown'")
                    if requested >= generation_start:
                        return
            end = time.monotonic() + tick_interval(status)
            while wake.stat().st_mtime_ns == before and time.monotonic() < end:
                time.sleep(min(0.2, max(0, end - time.monotonic())))


def ensure(home):
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = home / "daemon.lock"
    if "GPU_TURBO_NONCE" in os.environ:
        (home / "wake").touch()
        return path.exists() and locked(path)
    if not locked(path):
        with (home / "daemon.log").open("a") as log:
            subprocess.run(node_command("daemon", "--detach"), env=service_env(), start_new_session=True,
                           stdin=subprocess.DEVNULL, stdout=log, stderr=log, check=True)
    return True


def run(home, detach):
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    generation_start = time.monotonic()
    lock = acquire(home / "daemon.lock", wait=1)
    if lock is None:
        return
    if detach and os.fork():
        lock.close()
        return
    try:
        serve(home, lock, generation_start)
    except Exception:
        with (home / "daemon.log").open("a") as log:
            traceback.print_exc(file=log)
            log.flush()
        sys.exit(1)
