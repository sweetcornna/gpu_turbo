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
CGROUP = Path("/sys/fs/cgroup")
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


def service_pids(home, runs, supervisors=None):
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
            pid = read_json(started)["pid"]
            pids.add(pid)
            if supervisors is not None:
                supervisors[r["nonce"]] = pid
    return pids


def waited_ticks(fields):
    # /proc/<pid>/stat fields 16 and 17 (cutime + cstime), after pid and comm.
    return int(fields[13]) + int(fields[14])


def cgroup_memory(pid):
    """Visible v2 bounds for new children of the daemon, including ancestor groups."""
    try:
        rows = (PROC / str(pid) / "cgroup").read_text().splitlines()
    except (OSError, UnicodeError):
        return {}
    path = next((line[3:] for line in rows if line.startswith("0::/")), None)
    if not path or ".." in Path(path).parts:
        return {}

    def read(group, key):
        try:
            n = int((group / ("memory." + key)).read_bytes())
            return n if n >= 0 else None
        except (OSError, ValueError):  # Includes the literal 'max'.
            return None

    def anon_and_shmem(group, current):
        # File cache counts for immediate room. For later growth charge
        # anonymous and shared memory, including processes outside GTB.
        try:
            stats = dict(line.split() for line in (group / "memory.stat").read_bytes().splitlines())
            anon, shared = int(stats[b"anon"]), int(stats[b"shmem"])
            if min(anon, shared) >= 0:
                return anon + shared
        except (OSError, ValueError, KeyError):
            pass
        return current

    group = CGROUP / path.lstrip("/")
    limits, room, growth = [], [], []
    while True:
        ceiling = min((v for v in (read(group, "high"), read(group, "max")) if v is not None), default=None)
        if ceiling is not None:
            limits.append(ceiling)
            current = read(group, "current")
            if current is not None:
                room.append(ceiling - current)
            used = anon_and_shmem(group, current)
            if used is not None:
                growth.append(ceiling - used)
        if group == CGROUP:
            break
        group = group.parent
    result = {}
    if limits:
        result["cgroup_limit_mib"] = min(limits) // 1048576
    if room:
        result["cgroup_free_mib"] = min(room) // 1048576
    if growth:
        result["cgroup_growth_mib"] = min(growth) // 1048576
    return result


def memory_health(mem, previous, now):
    # These counters are optional on older kernels and in containers.
    try:
        with (PROC / "vmstat").open() as f:
            kills = next(int(s.split()[1]) for s in f if s.startswith("oom_kill "))
        mem["oom_kills"] = kills
        if kills > previous.get("oom_kills", kills):
            mem["oom_until"] = now + 60
    except (OSError, StopIteration, IndexError, ValueError):
        # Keep the last known counter across a transient gap in /proc.
        if "oom_kills" in previous:
            mem["oom_kills"] = previous["oom_kills"]
    if previous.get("oom_until", 0) > now:
        mem["oom_until"] = max(previous["oom_until"], mem.get("oom_until", 0))
    try:
        with (PROC / "pressure/memory").open() as f:
            full = next(s for s in f if s.startswith("full "))
        value = float(next(v[6:] for v in full.split() if v.startswith("avg10=")))
        if 0 <= value <= 100:
            mem["psi_full_avg10"] = value
    except (OSError, StopIteration, ValueError):
        pass


def supervisor_counters(supervisors):
    # The subreaper can inherit orphaned workers. Its own CPU, RSS and PID
    # must stay out of the marked processes used for tracking and signalling.
    counters = {}
    for nonce, pid in supervisors.items():
        try:
            fields = stat_fields(PROC / str(pid))
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        counters[nonce] = ([pid, fields[19]], waited_ticks(fields))
    return counters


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
                    ticks=int(fields[11]) + int(fields[12]), child_ticks=waited_ticks(fields), rss=int(fields[21]))
            elif nonce is None and pid in gpu_pids:
                owner = gpu_ancestor_nonce(path, excluded)
                if owner in nonces:
                    result[path.name]["gpu_nonce"] = owner
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return result


def run_usage(procs, supervisors, previous, now, ncores):
    elapsed = now - previous.get("clock", now)
    hz = os.sysconf("SC_CLK_TCK")
    page_mib = os.sysconf("SC_PAGE_SIZE") / 1048576
    usage, totals, paired = {}, {}, {}
    for pid, proc in procs.items():
        if "nonce" not in proc:
            continue
        nonce = proc["nonce"]
        u = usage.setdefault(nonce, dict(observed_rss_mib=0))
        u["observed_rss_mib"] += proc["rss"] * page_mib
        # A child's cumulative time moves to its parent at wait(). Sum across
        # the whole run BEFORE differencing, including children new this tick.
        totals[nonce] = totals.get(nonce, 0) + proc["ticks"] + proc.get("child_ticks", 0)
        old = previous.get("procs", {}).get(pid, {})
        if (old.get("start") == proc["start"] and old.get("nonce") == nonce
                and elapsed > 0 and proc["ticks"] >= old["ticks"]):
            paired[nonce] = paired.get(nonce, 0) + proc["ticks"] - old["ticks"]

    counters = {}
    for nonce, ticks in totals.items():
        supervisor, waited = supervisors.get(nonce, (None, 0))
        ticks += waited
        old = previous.get("cpu_totals", {}).get(nonce)
        if nonce in paired:
            delta = paired[nonce]
            if old and old["supervisor"] == supervisor:
                # A worker may disappear one scan before its parent reaps it.
                # Never charge that dip again, or lose surviving PIDs' progress.
                ticks = max(ticks, old["ticks"] + delta)
                extra = ticks - old["ticks"]
                # Rebase impossible jumps (late historical counters) without
                # attributing more than an entire host to this interval.
                if extra <= ncores * (elapsed * hz + 1):
                    delta = extra
            usage[nonce]["observed_cpus"] = delta / hz / elapsed
        counters[nonce] = dict(supervisor=supervisor, ticks=ticks)
    return usage, counters


def measure(p, previous, runs, excluded, mps_root=None, supervisors=None):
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
        if not cards and not failures and not kernel.probe.npu_empty(info_m, info1, info2):
            failures.append("invalid npu-smi output")
        no_gpus = not cards and not failures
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
    with (PROC / "stat").open() as counters:
        stat = kernel.parse_stat(counters.readline(), os.cpu_count())
    reaped = supervisor_counters(supervisors or {})
    procs = processes({r["nonce"] for r in runs}, {a["pid"] for c in cards for a in c["apps"]}, excluded)
    mem = kernel.parse_meminfo((PROC / "meminfo").read_text())
    memory_health(mem, previous.get("mem", {}), time.time())
    now = time.monotonic()
    if previous:
        cpu = kernel.cpu_sample(previous["stat"], stat, previous["cpu"]["busy_ema"], 0.5)
    else:
        cpu = kernel.cpu_sample(dict(ticks=0, idle=0), stat, 0, 1)
    usage, totals = run_usage(procs, reaped, previous, now, cpu["ncores"])
    return dict(ts=time.time(), clock=now, stat=stat, cpu=cpu, mem=mem, cards=cards, procs=procs,
                usage=usage, cpu_totals=totals, failures=failures, no_gpus=no_gpus)


def sample(db, home, p, previous):
    runs = db.execute("SELECT run_id,nonce FROM runs WHERE ended_at IS NULL").fetchall()
    supervisors = {}
    excluded = service_pids(home, runs, supervisors)
    pipes = None if p.get("accelerator") == "npu" else mps.root(home, p)
    raw = measure(p, previous, runs, excluded, pipes, supervisors=supervisors)
    # A fresh status RPC can run in a different login scope than the scheduler.
    daemon = excluded.difference(supervisors.values())
    if len(daemon) == 1:
        raw["mem"].update(cgroup_memory(daemon.pop()))
    return raw, runs, excluded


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
    blocked, room = kernel.card_cap(gpus, p)
    if room is not None:
        gpus = [kernel.classify(dict(g, capped=g["index"] in blocked or (room == 0 and not g["leases"])), p)
                for g in gpus]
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
