"""Host-level CUDA MPS: one control daemon per GPU, started on demand by the node daemon.

The daemons outlive the node daemon (they serve running clients), so every call works from the
pipe directory alone: a control daemon that answers on its pipe is reused, anything else is stale.
"""
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

from .common import atomic, read_json, service_env

CONTROL = "nvidia-cuda-mps-control"
SERVER = "nvidia-cuda-mps-server"
# Debian installs the server in /usr/sbin, which a normal user's PATH does not include. The control
# daemon finds the server on its PATH, and a server it cannot exec dies before writing any log.
SEARCH = ("/usr/sbin", "/usr/bin", "/usr/local/cuda/bin")
PIPE_ENV = b"CUDA_MPS_PIPE_DIRECTORY="
# Some drivers (550 on the UCloud 4090s) give each MPS server a small named region in /dev/shm; others
# (580, 595) use an anonymous one. With /dev/shm full, such a server dies right after it starts and every
# client fails with CUDA error 805 ("MPS client failed to connect").
SHM = "/dev/shm"
SHM_MIN_MIB = 64


class Unavailable(Exception):
    pass


def search_path(first=None):
    dirs = [first] + os.environ.get("PATH", os.defpath).split(os.pathsep) + list(SEARCH)
    return os.pathsep.join(dict.fromkeys(d for d in dirs if d))


def control():
    path = os.environ.get("GPU_TURBO_MPS_CONTROL") or shutil.which(CONTROL, path=search_path())
    if not path:
        raise Unavailable(CONTROL + " not found")
    return path


def root(home, p):
    return Path(p.get("mps_dir") or home / "mps")


def folder(home, p, uuid):
    # Unix socket paths are limited to ~107 bytes, so the directory uses a short form of the UUID.
    return root(home, p) / uuid.split("-", 1)[-1][:8]


def variables(home, p, uuid):
    d = folder(home, p, uuid)
    return dict(CUDA_MPS_PIPE_DIRECTORY=str(d / "pipe"), CUDA_MPS_LOG_DIRECTORY=str(d / "log"))


def client_env(home, p, lease, limit):
    """Environment for a job that uses the card's MPS. MPS clients must name the GPU by UUID:
    the server only sees its own card, so a physical index does not resolve."""
    env = dict(variables(home, p, lease["gpu_uuid"]), CUDA_VISIBLE_DEVICES=lease["gpu_uuid"], GPU_TURBO_MPS="1")
    if limit:
        env["CUDA_MPS_PINNED_DEVICE_MEM_LIMIT"] = "0=%dM" % lease["reserved_mib"]
    return env


def without(spec):
    """The same launch without MPS, for a card whose MPS could not be started."""
    env = {k: v for k, v in spec["env"].items() if not k.startswith("CUDA_MPS_")}
    env.update(CUDA_VISIBLE_DEVICES=env["GPU_TURBO_GPUS"], GPU_TURBO_MPS="0")
    return dict({k: v for k, v in spec.items() if k != "mps"}, env=env)


def send(home, p, uuid, command, timeout=10):
    env = dict(service_env(), **variables(home, p, uuid))
    return subprocess.run([control()], input=command + "\n", env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, timeout=timeout)


def ask(env, command, timeout):
    """One command to a card's control daemon, addressed by a client's MPS variables. The control
    program exits 0 even on errors ("Server 1 not found"): the answer is what it prints."""
    return subprocess.run([control()], input=command + "\n", env=dict(service_env(), **env), stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, timeout=timeout).stdout


def numbers(text):
    return [int(line) for line in text.splitlines() if line.strip().isdigit()]


def pipe_env(env):
    """The MPS variables of a run's launch environment, enough to reach its card's control daemon."""
    return {k: env[k] for k in ("CUDA_MPS_PIPE_DIRECTORY", "CUDA_MPS_LOG_DIRECTORY") if k in env}


def dies_from(pid, sig):
    """Whether `sig` ends the process outright: SIGKILL always, another signal unless the process catches
    or ignores it. A process that catches SIGTERM can still finish its GPU work and exit normally."""
    if sig == signal.SIGKILL:
        return True
    try:
        fields = dict(line.split(":", 1) for line in Path("/proc/%d/status" % pid).read_text().splitlines()
                      if ":" in line)
        handled = int(fields["SigCgt"], 16) | int(fields["SigIgn"], 16)
    except (OSError, KeyError, ValueError):
        return False  # already gone
    return not handled >> (sig - 1) & 1


def terminate(env, pids, sig, timeout=10):
    """End the GPU work of those `pids` that are MPS clients on this card, before a signal reaches them.

    NVIDIA does not support killing an MPS client that still has GPU work in flight: the server can take
    a fatal fault and end every client on the card. gtb hit this on 3090 and l40, where cancelling one job
    took down other projects' jobs that had run for 10 hours. `terminate_client` ends one client's work
    safely; its next CUDA call fails with cudaErrorMpsClientTerminated and it can then be signalled.
    Failures are recorded, not raised: the signals follow either way. Returns a record for the run folder."""
    record = dict(ts=time.time(), signal=int(sig), checked=len(pids), clients={}, terminated=[], failed={})
    try:
        for server in numbers(ask(env, "get_server_list", timeout)):
            clients = numbers(ask(env, "get_client_list %d" % server, timeout))
            record["clients"][str(server)] = len(clients)
            for client in clients:
                if client in pids:
                    out = ask(env, "terminate_client %d %d" % (server, client), timeout)
                    if out.split()[-1:] == ["0"]:
                        record["terminated"].append(client)
                    else:
                        record["failed"][str(client)] = out.strip()[-200:]
    except (OSError, subprocess.SubprocessError, Unavailable) as exc:
        record["error"] = str(exc)[-200:]
    return record


def note(folder, record):
    """Append a terminate() record to the run's terminate.json."""
    path = Path(folder) / "terminate.json"
    try:
        records = read_json(path) if path.exists() else []
    except (OSError, ValueError):
        records = []
    atomic(path, records + [record])


def alive(home, p, uuid):
    if not (folder(home, p, uuid) / "pipe").is_dir():
        return False
    try:
        return send(home, p, uuid, "get_server_list").returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def named_shm(home, p):
    """Whether this host's MPS servers keep their region in /dev/shm, from the servers' own logs (the last
    region each log records). Unknown counts as yes."""
    seen = set()
    for log in root(home, p).glob("*/log/server.log"):
        try:
            with open(log, "rb") as f:
                f.seek(max(0, os.fstat(f.fileno()).st_size - 65536))
                tail = f.read()
        except OSError:
            continue
        named, anonymous = tail.rfind(b"Created named shared memory"), tail.rfind(b"Created anonymous shared memory")
        if named >= 0 or anonymous >= 0:
            seen.add(named > anonymous)
    return seen != {False}


def shm_problem(home, p):
    """Why a new MPS server could not start here, or None."""
    try:
        st = os.statvfs(SHM)
    except OSError:
        return None
    free = st.f_bavail * st.f_frsize // 2 ** 20
    if free < int(os.environ.get("GPU_TURBO_SHM_MIN_MIB", SHM_MIN_MIB)) and named_shm(home, p):
        return "%s has %d MiB free; this driver's MPS server needs room there (CUDA error 805)" % (SHM, free)
    return None


def serving(home, p, uuid):
    """Whether the card's control daemon has a server up (a client then connects without a new one)."""
    try:
        return bool(numbers(send(home, p, uuid, "get_server_list").stdout))
    except (OSError, subprocess.SubprocessError):
        return False


def start(home, p, uuid):
    """Make sure the card's control daemon is running and a server can serve it; raise Unavailable if not."""
    if str(uuid).startswith("NPU-") or p.get("accelerator") == "npu":
        raise Unavailable("CUDA MPS is not supported on NPU")
    if alive(home, p, uuid):
        if not serving(home, p, uuid):
            problem = shm_problem(home, p)
            if problem:
                raise Unavailable(problem)
        return False
    problem = shm_problem(home, p)
    if problem:
        raise Unavailable(problem)
    d = folder(home, p, uuid)
    pipe, log = d / "pipe", d / "log"
    if len(str(pipe / "control")) > 100:
        raise Unavailable("MPS pipe path too long: " + str(pipe))
    binary = control()
    path = search_path(os.path.dirname(binary))
    if not shutil.which(SERVER, path=path):
        raise Unavailable(SERVER + " not found")
    # Left over from a crash or reboot: a fresh control daemon refuses to reuse stale pipes.
    shutil.rmtree(pipe, ignore_errors=True)
    for sub in (pipe, log):
        sub.mkdir(mode=0o700, parents=True, exist_ok=True)
    (d / "uuid").write_text(uuid)
    env = dict(service_env(), CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=uuid, PATH=path,
               **variables(home, p, uuid))
    try:
        r = subprocess.run([binary, "-d"], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, timeout=10, start_new_session=True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise Unavailable("cannot start MPS: %s" % exc) from exc
    end = time.monotonic() + 5
    while time.monotonic() < end:
        if alive(home, p, uuid):
            return True
        time.sleep(0.1)
    raise Unavailable("MPS control daemon did not answer (exit %s %s); see %s" % (
        r.returncode, r.stdout.strip()[-200:], log / "control.log"))


def stop(home, p, uuid):
    """Ask the control daemon to quit. It waits for any remaining clients before exiting."""
    if alive(home, p, uuid):
        send(home, p, uuid, "quit")


def started(home, p):
    """UUIDs of cards that have (or had) a control daemon under this host's MPS directory."""
    base = root(home, p)
    if not base.is_dir():
        return []
    return [(d / "uuid").read_text() for d in sorted(base.iterdir()) if (d / "uuid").is_file()]


def reap(home, p, in_use, idle, now):
    """Stop control daemons that served no run for mps_idle_stop_s. `idle` maps UUID -> idle since."""
    if p.get("accelerator") == "npu":
        return
    for uuid in started(home, p):
        if str(uuid).startswith("NPU-"):
            continue
        if uuid in in_use:
            idle.pop(uuid, None)
            continue
        since = idle.setdefault(uuid, now)
        if now - since >= p["mps_idle_stop_s"] or not p["mps"]:
            try:
                stop(home, p, uuid)
            except (OSError, subprocess.SubprocessError, Unavailable):
                continue
            # No longer listed until the next start; the pipe directory is cleaned then.
            (folder(home, p, uuid) / "uuid").unlink(missing_ok=True)
            idle.pop(uuid, None)


def roles(base, pids):
    """Which GPU processes use this host's MPS. Servers and clients both carry a pipe directory under
    `base`; the server is the MPS binary itself (comm is cut to 15 bytes). Servers are scheduler
    overhead; clients are jobs and stay accounted to their runs."""
    prefix = PIPE_ENV + os.fsencode(str(base)) + b"/"
    found = {}
    for pid in pids:
        try:
            if any(var.startswith(prefix) for var in Path("/proc/%d/environ" % pid).read_bytes().split(b"\0")):
                comm = Path("/proc/%d/comm" % pid).read_text().strip()
                found[pid] = "server" if comm == SERVER[:15] else "client"
        except OSError:
            continue
    return found
