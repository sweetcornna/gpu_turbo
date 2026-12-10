import json
import os
from pathlib import Path
import pwd
import subprocess
import time

from gpu_turbo import kernel
from gpu_turbo.kernel.accounting import ACTIVE
from gpu_turbo.kernel.schedule import requested_cpus
from . import mps, store
from .common import VERSION, detect_backend, locked, read_json

PROC = Path("/proc")
APPS = "--query-compute-apps=gpu_uuid,pid,used_memory"
GPU = "--query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu"
FORMAT = "--format=csv,noheader,nounits"


def nonce_of(pid):
    for var in (PROC / str(pid) / "environ").read_bytes().split(b"\0"):
        if var.startswith(b"GPU_TURBO_NONCE="):
            return os.fsdecode(var[16:])
    return None


def stat_fields(path):
    return (path / "stat").read_text(errors="replace").rsplit(")", 1)[1].split()


def gpu_ancestor_nonce(path, excluded):
    # A worker can rewrite its process title and lose the run marker visible in /proc.
    # Follow live parent links only for device accounting, never for signalling.
    fields = stat_fields(path)
    seen = {int(path.name)}
    while True:
        parent_pid = int(fields[1])
        if parent_pid <= 1 or parent_pid in excluded or parent_pid in seen:
            return None
        seen.add(parent_pid)
        parent = PROC / str(parent_pid)
        if parent.stat().st_uid != os.getuid():
            return None
        nonce = nonce_of(parent_pid)
        parent_fields = stat_fields(parent)
        # A process may exit or be reparented between these reads.
        current = stat_fields(path)
        if current[1] != fields[1] or current[19] != fields[19] or int(parent_fields[19]) > int(fields[19]):
            return None
        if nonce is not None:
            return nonce
        path, fields = parent, parent_fields


def service_pids(home, runs):
    pids = set()
    lock = home / "daemon.lock"
    if locked(lock):
        owner = lock.read_text()
        if owner.isdecimal():
            pids.add(int(owner))
    for r in runs:
        folder = home / "runs" / r["run_id"]
        started = folder / "started.json"
        if started.is_file() and locked(folder / "run.lock"):
            pids.add(read_json(started)["pid"])
    return pids


def processes(nonces, gpu_pids, excluded):
    result = {}
    paths = PROC.iterdir() if nonces else (PROC / str(pid) for pid in gpu_pids)
    for path in paths:
        if not path.name.isdecimal():
            continue
        pid = int(path.name)
        try:
            uid = path.stat().st_uid
            if pid in gpu_pids:
                try:
                    user = pwd.getpwuid(uid).pw_name
                except KeyError:
                    user = str(uid)
                result[path.name] = dict(user=user)
            if uid != os.getuid() or not nonces or pid in excluded:
                continue
            nonce = nonce_of(pid)
            if nonce in nonces:
                fields = stat_fields(path)
                result.setdefault(path.name, {}).update(nonce=nonce, start=fields[19],
                    ticks=int(fields[11]) + int(fields[12]), rss=int(fields[21]))
            elif nonce is None and pid in gpu_pids:
                owner = gpu_ancestor_nonce(path, excluded)
                if owner in nonces:
                    result[path.name]["gpu_nonce"] = owner
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return result


def measure(p, previous, runs, excluded, mps_root=None):
    backend, smi = detect_backend(p)
    failures = []

    def query(*args):
        try:
            return subprocess.run([smi] + list(args), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  check=True, timeout=p["probe_timeout_s"]).stdout.decode(errors="replace")
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError, FileNotFoundError) as exc:
            failures.append(str(exc))
            return None

    if backend == "npu":
        info_m = query("info", "-m")
        info1 = query("info")
        info2 = query("info")
        cards = kernel.parse_npus(info_m, info1, info2, previous.get("cards", []))
        for c in cards:
            c["mps"] = False
        failures.extend("unhealthy NPU %s" % c["index"] for c in cards if not c["healthy"])
        empty = (info_m is not None and info1 is not None and info2 is not None
                 and kernel.probe.npu_empty(info_m, info1, info2))
        if info_m is not None and info1 is not None and info2 is not None and not cards and not empty:
            failures.append("invalid npu-smi output")
        no_gpus = empty and not cards and not failures
    else:
        first = query(APPS, FORMAT)
        gpu = query(GPU, FORMAT)
        second = query(APPS, FORMAT)
        pmon = query("pmon", "-c", "1", "-s", "u")
        cards = kernel.parse_gpus(first, gpu, second, pmon, previous.get("cards", []))
        role = mps.roles(mps_root, {a["pid"] for c in cards for a in c["apps"]}) if mps_root else {}
        for c in cards:
            # This host's MPS servers are scheduler overhead (~30 MiB each), not another user's process.
            own = [a for a in c["apps"] if role.get(a["pid"]) == "server"]
            c["mps"] = bool(own)
            if own:
                c["apps"] = [a for a in c["apps"] if role.get(a["pid"]) != "server"]
                if c["used_mib"] is not None:
                    c["used_mib"] = max(0, c["used_mib"] - sum(a["used_mib"] or 0 for a in own))
            for a in c["apps"]:
                if role.get(a["pid"]) == "client" and a["util"] is None:
                    # pmon credits MPS work to the server; the card's utilization bounds each client.
                    a["util"] = c["util"]
        failures.extend("unhealthy GPU %s" % c["index"] for c in cards if not c["healthy"])
        no_gpus = gpu is not None and not gpu.strip() and not cards
    mem = kernel.parse_meminfo((PROC / "meminfo").read_text())
    with (PROC / "stat").open() as counters:
        stat = kernel.parse_stat(counters.readline(), os.cpu_count())
    procs = processes({r["nonce"] for r in runs}, {a["pid"] for c in cards for a in c["apps"]}, excluded)
    now = time.monotonic()
    if previous:
        cpu = kernel.cpu_sample(previous["stat"], stat, previous["cpu"]["busy_ema"], 0.5)
    else:
        cpu = kernel.cpu_sample(dict(ticks=0, idle=0), stat, 0, 1)
    elapsed = now - previous.get("clock", now)
    usage = {}
    for pid, proc in procs.items():
        if "nonce" not in proc:
            continue
        u = usage.setdefault(proc["nonce"], dict(observed_rss_mib=0))
        u["observed_rss_mib"] += proc["rss"] * os.sysconf("SC_PAGE_SIZE") / 1048576
        old = previous.get("procs", {}).get(pid, {})
        if (old.get("start") == proc["start"] and old.get("nonce") == proc["nonce"]
                and elapsed > 0 and proc["ticks"] >= old["ticks"]):
            seconds = (proc["ticks"] - old["ticks"]) / os.sysconf("SC_CLK_TCK")
            u["observed_cpus"] = u.get("observed_cpus", 0) + seconds / elapsed
    return dict(ts=time.time(), clock=now, stat=stat, cpu=cpu, mem=mem, cards=cards, procs=procs,
                usage=usage, failures=failures, no_gpus=no_gpus)


def snapshot(db, home, p, raw):
    jobs = store.jobs(db, "WHERE state IN " + store.LIVE)
    runs = db.execute("SELECT nonce,job_id,started_at,launch FROM runs WHERE ended_at IS NULL").fetchall()
    nonces = {r["nonce"]: r["job_id"] for r in runs}
    on_mps = {r["job_id"] for r in runs if r["launch"] and json.loads(r["launch"]).get("mps")}
    starts = {r["job_id"]: r["started_at"] for r in runs}
    usage = {j: raw["usage"].get(n, {}) for n, j in nonces.items()}
    by_id = {j["id"]: j for j in jobs}
    for job in jobs:
        job.update(usage.get(job["id"], {}))
        if starts.get(job["id"]) is not None:
            job["started_at"] = starts[job["id"]]
    leases = store.leases(db)
    profiles = {r[0]: json.loads(r[1]) for r in db.execute("SELECT * FROM profiles")}
    for lease in leases:
        j = by_id[lease["job"]]
        # Re-evaluate live leases too: older nodes disabled elasticity after an overrun.
        lease.update(run=j["run"], name=j["name"], session=j["session"], started_at=starts.get(j["id"]),
                     mps=j["id"] in on_mps, fixed_vram=j["res"].get("fixed_vram", False),
                     elastic=not lease["exclusive"] and kernel.elastic_vram(j, profiles, p))
    gpus = kernel.account_gpus(raw["cards"], leases, raw["procs"], nonces, p)
    drains = store.meta(db, "drains", {})
    gpus = [kernel.classify(dict(g, drain_job=drains.get(g["uuid"])), p) for g in gpus]
    capacity = kernel.account_host(raw["cpu"], raw["mem"], jobs, p, raw["ts"])
    return dict(capacity, host=p["host"], ts=raw["ts"], boot_id=(PROC / "sys/kernel/random/boot_id").read_text().strip(),
                version=VERSION, daemon_alive=locked(home / "daemon.lock"), policy=p, jobs=jobs, gpus=gpus,
                no_gpus=raw.get("no_gpus", False),
                profiles=profiles,
                last_grant_at=store.meta(db, "last_grant_at", {}))


def public_snapshot(status):
    # Expose this host's default for planning while keeping the submitted request intact.
    for job in status["jobs"]:
        if job["res"]["cpus"] is None:
            job["default_cpus"] = True
            job["res"] = dict(job["res"], cpus=job.get("granted_cpus") if job["state"] in ACTIVE
                              else requested_cpus(job, status))
    return status
