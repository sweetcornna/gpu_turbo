from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import sqlite3
import time
import uuid

from . import mps
from .common import apply_local, atomic, detect_backend, local_limits, policy, pushed, read_json

LIVE_STATES = ("held", "queued", "starting", "running", "granted", "orphaned", "migrating")
LIVE = str(LIVE_STATES)
SCHEMA = """
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE requests(req_id TEXT PRIMARY KEY, ts REAL, response TEXT);
CREATE INDEX requests_ts ON requests(ts);
CREATE TABLE jobs(id TEXT PRIMARY KEY, state TEXT NOT NULL, data TEXT NOT NULL);
CREATE INDEX jobs_state ON jobs(state);
CREATE TABLE batch_ids(id TEXT PRIMARY KEY, job TEXT NOT NULL);
CREATE TABLE runs(run_id TEXT PRIMARY KEY, job_id TEXT, n INTEGER, command TEXT, nonce TEXT,
  state TEXT, created_at REAL, started_at REAL, ended_at REAL, exit_code INTEGER, reason TEXT,
  intent TEXT, dispatched_at REAL, idle_since REAL, idle_warned INTEGER DEFAULT 0, log TEXT, launch TEXT, peaks TEXT DEFAULT '{}',
  dispatch_count INTEGER NOT NULL DEFAULT 0);
CREATE INDEX runs_job ON runs(job_id,n);
CREATE TABLE leases(job_id TEXT, gpu_uuid TEXT, granted_at REAL, released_at REAL, data TEXT);
CREATE UNIQUE INDEX active_lease ON leases(job_id,gpu_uuid) WHERE released_at IS NULL;
CREATE TABLE events(id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, host TEXT, kind TEXT, job TEXT,
  "group" TEXT, project TEXT, session TEXT, data TEXT);
CREATE INDEX events_session ON events(session,id);
CREATE TABLE profiles(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE host_day(day TEXT PRIMARY KEY, total REAL, leased REAL, external REAL, idle REAL,
  idle_while_queue_empty REAL);
"""


def connect(home):
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    db = sqlite3.connect(str(home / "state.db"), timeout=30, isolation_level=None)
    db.row_factory = sqlite3.Row
    if db.execute("pragma user_version").fetchone()[0] < 4:
        # WAL 初始化和首次建表也可能遇到两个同时抵达的 rpc。
        fd = os.open(str(home), os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            version = db.execute("pragma user_version").fetchone()[0]
            if version == 0:
                db.execute("pragma journal_mode=WAL")
                db.executescript("BEGIN IMMEDIATE;" + SCHEMA + "PRAGMA user_version=4; COMMIT;")
            elif version == 1:
                with transaction(db, True):
                    # 搬迁任务的 enqueued_at 来自源机，首次本机入队事件才是到达时间。
                    arrivals = {}
                    for jid, ts in db.execute("SELECT job,ts FROM events WHERE kind='job.queued' ORDER BY id"):
                        arrivals.setdefault(jid, ts)
                    for job in jobs(db):
                        job["arrived_at"] = arrivals[job["id"]]
                        save(db, job)
                    for rowid, data in db.execute("SELECT rowid,data FROM leases"):
                        lease = json.loads(data)
                        if "revoked" in lease:
                            lease["exclusive"] = lease.pop("revoked") or lease["exclusive"]
                            db.execute("UPDATE leases SET data=? WHERE rowid=?", (json.dumps(lease), rowid))
                    db.execute("PRAGMA user_version=2")
            if version in (1, 2):
                with transaction(db, True):
                    db.execute("ALTER TABLE runs ADD COLUMN dispatch_count INTEGER NOT NULL DEFAULT 0")
                    db.execute("UPDATE runs SET dispatch_count=1 WHERE ended_at IS NULL AND dispatched_at IS NOT NULL")
                    for r in db.execute("SELECT job_id,intent FROM runs WHERE ended_at IS NULL "
                                        "AND intent IN ('cancelled','released')"):
                        j, = jobs(db, "WHERE id=?", (r["job_id"],))
                        j["intent"] = r["intent"]
                        save(db, j)
                    db.execute("PRAGMA user_version=3")
            if version in (1, 2, 3):
                with transaction(db, True):
                    for j in jobs(db, "WHERE state IN " + LIVE):
                        if j["after"] and not j["pinned"]:
                            j["pinned"] = True
                            save(db, j)
                    db.execute("PRAGMA user_version=4")
        finally:
            os.close(fd)
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    # Read-only RPCs can use WAL while the daemon is writing. Only recovery
    # needs the writer lock. Recheck inside it in case another caller won.
    if meta(db, "boot_id") == boot:
        return db
    with transaction(db, True):
        if meta(db, "boot_id") != boot:
            now = time.time()
            host = effective(db, home)["host"]
            for j in jobs(db, "WHERE state IN ('starting','running','orphaned')"):
                rid = j["run"]
                db.execute("UPDATE runs SET state='lost',ended_at=?,reason='reboot' WHERE run_id=?", (now, rid))
                release(db, j, now)
                j.update(state="lost", reason="reboot")
                save(db, j)
                event(db, host, "job.finished", j, dict(run=rid, state="lost", reason="reboot"), now)
            db.execute("DELETE FROM meta WHERE key IN ('raw','overcommitted','shutdown','day_sample')")
            put(db, "boot_id", boot)
    return db


@contextmanager
def transaction(db, write=False):
    with db:
        db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        yield


def meta(db, key, default=None):
    row = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else default


def put(db, key, value):
    db.execute("INSERT INTO meta VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value "
               "WHERE value<>excluded.value", (key, json.dumps(value)))


def effective(db, home):
    pending = meta(db, "policy_pending")
    path = home / "policy.json"
    p = policy(home, pending if pending is not None else read_json(path) if path.exists() else {})
    p = apply_local(p, local_limits(home))
    if p.get("gpu_cap_extra"):
        p["gpu_cap_state"] = meta(db, "gpu_cap_state", {})
    if p.get("gpu_cap_share"):
        p["gpu_share_state"] = meta(db, "gpu_share_state", {})
    return p


def flush_policy(db, home):
    p = effective(db, home)
    if meta(db, "policy_pending") is not None or not (home / "policy.json").exists():
        atomic(home / "policy.json", pushed(p))
        db.execute("DELETE FROM meta WHERE key='policy_pending'")
    return p


def jobs(db, clause="", args=()):
    return [dict(json.loads(r[2]), id=r[0], state=r[1])
            for r in db.execute("SELECT id,state,data FROM jobs " + clause, args)]


def save(db, job):
    data = {k: v for k, v in job.items() if k not in ("id", "state", "started_at", "observed_cpus", "observed_rss_mib")}
    db.execute("UPDATE jobs SET state=?,data=? WHERE id=?", (job["state"], json.dumps(data), job["id"]))


def leases(db):
    return [json.loads(row[0]) for row in db.execute("SELECT data FROM leases WHERE released_at IS NULL")]


def save_lease(db, lease):
    data = json.dumps(lease)
    db.execute("UPDATE leases SET data=? WHERE job_id=? AND gpu_uuid=? AND released_at IS NULL AND data<>?",
               (data, lease["job"], lease["gpu_uuid"], data))


def release(db, job, now):
    db.execute("UPDATE leases SET released_at=? WHERE job_id=? AND released_at IS NULL", (now, job["id"]))
    job.update(gpus=[], run=None)


def event(db, host, kind, job, data, now):
    if job.get("name"):
        data = dict(data, name=job["name"])
    db.execute("INSERT INTO events(ts,host,kind,job,\"group\",project,session,data) VALUES (?,?,?,?,?,?,?,?)",
               (now, host, kind, job.get("id"), job.get("group"), job.get("project"), job.get("session"),
                json.dumps(data)))


def launch_spec(home, j, r, p, allocation):
    variant = j["variants"][j["host"]]
    env = dict(variant.get("env", {}))
    gpus = ",".join(str(l["gpu_index"]) for l in allocation)
    if allocation:
        is_npu = any(str(l.get("gpu_uuid", "")).startswith("NPU-") for l in allocation) or (
            p.get("accelerator") == "npu"
            and not any(str(l.get("gpu_uuid", "")).startswith("GPU-") for l in allocation)
        )
    else:
        accel = p.get("accelerator")
        is_npu = accel == "npu" or (accel in (None, "auto") and detect_backend(p)[0] == "npu")
    # Single-card shared jobs use the card's CUDA MPS on NVIDIA hosts that enable it; see node/mps.py.
    use_mps = (not is_npu and p["mps"] and j["res"].get("mps", True) and len(allocation) == 1
               and not j["res"]["exclusive"])
    if is_npu:
        env.update(ASCEND_RT_VISIBLE_DEVICES=gpus, TMUX_TMPDIR=str(home / "runs" / r["run_id"]))
    else:
        env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpus, NVIDIA_VISIBLE_DEVICES=gpus,
                   TMUX_TMPDIR=str(home / "runs" / r["run_id"]))
    cpus = j.get("granted_cpus", j["res"]["cpus"])
    values = dict(JOB=j["id"], RUN=r["run_id"], NONCE=r["nonce"], GROUP=j["group"], ARRAY_INDEX=j["array_index"],
                  ATTEMPT=r["n"], HOST=p["host"], GPUS=gpus, NUM_GPUS=len(allocation),
                  GPU_UUIDS=",".join(l["gpu_uuid"] for l in allocation),
                  VRAM_MIB=",".join(str(l["reserved_mib"]) for l in allocation),
                  VRAM_FRACTION=",".join(str(l["reserved_mib"] / l["total_mib"]) for l in allocation),
                  CPUS=cpus, MEM_MIB=j["res"]["mem_mib"], SCRATCH=p["scratch"], MPS=int(use_mps))
    env.update({"GPU_TURBO_" + k: "" if v is None else str(v) for k, v in values.items()})
    if use_mps:
        # The hard VRAM cap follows an explicit --vram only: an undeclared job's estimate may be too small.
        limit = p["mps_mem_limit"] and bool(j["res"]["vram_mib"])
        env.update(mps.client_env(home, p, allocation[0], limit))
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env.setdefault(k, str(cpus))
    spec = dict(env=env, cwd=variant["cwd"], setup=variant.get("setup", ""), command=r["command"],
                term_grace_s=p["term_grace_s"], log=r["log"])
    if use_mps:
        spec["mps"] = allocation[0]["gpu_uuid"]
    return spec


def new_run(db, home, job, rid, command, p, now):
    job.update(run=rid, attempt=job["attempt"] + 1, state="starting")
    r = dict(run_id=rid, n=job["attempt"], command=command, nonce=uuid.uuid4().hex,
             log=p["log_dir"] + "/" + rid + ".log")
    allocation = [json.loads(row[0]) for row in db.execute(
        "SELECT data FROM leases WHERE job_id=? AND released_at IS NULL ORDER BY rowid", (job["id"],))]
    launch = launch_spec(home, job, r, p, allocation)
    db.execute("""INSERT INTO runs(run_id,job_id,n,command,nonce,state,created_at,log,launch)
                  VALUES (?,?,?,?,?,'starting',?,?,?)""",
               (rid, job["id"], r["n"], command, r["nonce"], now, r["log"], json.dumps(launch)))


def report(db, since):
    now = time.time()
    projects, gpus = {}, {}
    for j in jobs(db):
        projects.setdefault(j["project"], dict(gpu_hours=0, reserved_mib=0, peak_mib=0,
                                               queue_wait_s=0))
        for queued, granted in j["waits"]:
            if granted >= since:
                projects[j["project"]]["queue_wait_s"] += granted - max(since, queued)
    for row in db.execute("SELECT * FROM leases WHERE released_at IS NULL OR released_at>=?", (since,)):
        l = json.loads(row["data"])
        hours = max(0, (row["released_at"] or now) - max(row["granted_at"], since)) / 3600
        gpu = gpus.setdefault(str(l["gpu_index"]), dict(gpu_hours=0, reserved_mib=0, peak_mib=0))
        for out in (projects[l["project"]], gpu):
            out["gpu_hours"] += hours
            out["reserved_mib"] += l["reserved_mib"]
            out["peak_mib"] += l["peak_mib"]
    days = [dict(r) for r in db.execute("SELECT * FROM host_day WHERE day>=date(?,'unixepoch') ORDER BY day", (since,))]
    return dict(projects=projects, gpus=gpus, host_day=days,
                idle_while_queue_empty_gpu_hours=sum(d["idle_while_queue_empty"] for d in days) / 3600)
