import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import sys
import tempfile
import time

VERSION = "0.2.25"
WATCH_BATCH = 256
WATCH_SECONDS = 5
LOG_CHUNK = 65536
DEFAULTS = dict(vram_margin_mib=512, foreign_headroom_mib=2048, clean_threshold_mib=256,
                squeeze_foreign=True, reserve_empty=0, reserve_patience_s=600, starvation_after_s=600,
                gpus_allowed=None, elastic=True, cpu_reserve=2, mem_reserve_mib=8192, mem_limit_mib=None,
                tags=[], tick_busy_s=2,
                tick_idle_s=15, log_retention_days=7, claim_ttl_s=600, settle_min_s=180, settle_window_s=300,
                probe_timeout_s=10, idle_warn_s=900, term_grace_s=30, supervisor_retry_s=30,
                mps=True, mps_idle_stop_s=600, mps_mem_limit=False, mps_dir=None)


def detect_backend(p=None):
    mode = (p or {}).get("accelerator")
    if not mode or mode == "auto":
        mode = os.environ.get("GPU_TURBO_ACCELERATOR", "auto")
    nvidia_env = os.environ.get("GPU_TURBO_NVIDIA_SMI")
    npu_env = os.environ.get("GPU_TURBO_NPU_SMI")
    nvidia_smi = nvidia_env or "nvidia-smi"
    npu_smi = npu_env or "npu-smi"
    if mode == "nvidia":
        return "nvidia", nvidia_smi
    if mode == "npu":
        return "npu", npu_smi
    if nvidia_env:
        return "nvidia", nvidia_smi
    if npu_env:
        return "npu", npu_smi
    if shutil.which(nvidia_smi):
        return "nvidia", nvidia_smi
    if shutil.which(npu_smi):
        return "npu", npu_smi
    return "nvidia", nvidia_smi


def home_dir():
    if "GPU_TURBO_HOME" in os.environ:
        nvidia_env = os.environ.get("GPU_TURBO_NVIDIA_SMI")
        npu_env = os.environ.get("GPU_TURBO_NPU_SMI")
        if not nvidia_env and not npu_env:
            raise ValueError("GPU_TURBO_HOME requires GPU_TURBO_NVIDIA_SMI or GPU_TURBO_NPU_SMI")
        if nvidia_env:
            fake = shutil.which(nvidia_env)
            driver = shutil.which("nvidia-smi", path=os.defpath)
            if fake and driver and os.path.samefile(fake, driver):
                raise ValueError("GPU_TURBO_HOME requires a fake nvidia-smi")
        if npu_env:
            fake = shutil.which(npu_env)
            driver = shutil.which("npu-smi", path=os.defpath)
            if fake and driver and os.path.samefile(fake, driver):
                raise ValueError("GPU_TURBO_HOME requires a fake npu-smi")
        return Path(os.environ["GPU_TURBO_HOME"]).resolve()
    return Path.home() / ".local/state/gpu-turbo"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def identifier(value):
    check(isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", value),
          "invalid id: %r" % (value,))
    return value


def number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def strings(value):
    return isinstance(value, list) and all(isinstance(s, str) for s in value)


def policy(home, overrides):
    result = dict(DEFAULTS, host=socket.gethostname(), scratch=str(home / "scratch"), log_dir=str(home / "logs"))
    check(isinstance(overrides, dict), "policy must be an object")
    for k, v in overrides.items():
        if k == "gpus_allowed":
            valid = v is None or isinstance(v, list) and all(type(i) is int and i >= 0 for i in v)
        elif k == "mem_limit_mib":
            valid = v is None or number(v) and v > 0
        elif k == "tags":
            valid = strings(v)
        elif k in ("log_dir", "scratch", "mps_dir"):
            valid = (isinstance(v, str) and os.path.isabs(v) and "\0" not in v
                     or k == "mps_dir" and v is None)
        elif k == "host":
            valid = isinstance(v, str) and bool(v)
        elif k == "accelerator":
            valid = v in ("auto", "nvidia", "npu")
        elif k in ("elastic", "squeeze_foreign", "mps", "mps_mem_limit"):
            valid = type(v) is bool
        elif k in result:
            valid = number(v) and (k not in ("tick_busy_s", "tick_idle_s", "probe_timeout_s") or v > 0)
            if k in ("reserve_empty", "vram_margin_mib", "foreign_headroom_mib", "clean_threshold_mib"):
                valid = valid and type(v) is int
        else:
            valid = False
        check(valid, "invalid policy field: " + k)
        result[k] = v
    return result


# Node-local limits from <home>/local.json. Controllers never push or hash them, so a host owner can
# set them without every controller agreeing on a new policy. A local `gpus_allowed` replaces the pushed
# card set; the pushed one is kept under PUSHED_GPUS so the hash and policy.json still match controllers.
LOCAL_KEYS = ("gpu_cap", "gpu_cap_prefer", "gpu_cap_extra", "gpu_cap_share")
LOCAL_FILE_KEYS = LOCAL_KEYS + ("gpus_allowed",)
PUSHED_GPUS = "pushed_gpus_allowed"
NOT_PUSHED = LOCAL_KEYS + ("gpu_cap_state", "gpu_share_state", "local_error", PUSHED_GPUS)
EXTRA_DEFAULTS = dict(empty_s=600, cpu_max=0.85)
SHARE_DEFAULTS = dict(ours=0.2, others=0.6, steady_s=600)


def local_limits(home):
    """Read the node-local limits. A broken file closes every new card rather than lifting the cap."""
    def broken(reason):
        return dict(gpu_cap=0, gpu_cap_prefer=[], local_error=reason)
    path = home / "local.json"
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        return broken("unreadable local.json")
    result = {}
    cap = data.get("gpu_cap") if isinstance(data, dict) else None
    prefer = data.get("gpu_cap_prefer", []) if isinstance(data, dict) else None
    if not isinstance(data, dict) or set(data) - set(LOCAL_FILE_KEYS):
        return broken("unknown fields in local.json")
    if "gpus_allowed" in data:
        cards = data["gpus_allowed"]
        if not (cards is None or isinstance(cards, list) and all(type(i) is int and i >= 0 for i in cards)):
            return broken("invalid gpus_allowed")
        result["gpus_allowed"] = cards
    if cap is not None:
        if type(cap) is not int or cap < 0:
            return broken("invalid gpu_cap")
        if not (isinstance(prefer, list) and all(type(i) is int and i >= 0 for i in prefer)):
            return broken("invalid gpu_cap_prefer")
        result.update(gpu_cap=cap, gpu_cap_prefer=prefer)
    if data.get("gpu_cap_extra") is not None:
        extra = data["gpu_cap_extra"]
        if cap is None or not isinstance(extra, dict) or set(extra) - set(EXTRA_DEFAULTS) - {"keep_empty"}:
            return broken("invalid gpu_cap_extra")
        extra = dict(EXTRA_DEFAULTS, **extra)
        keep = extra.get("keep_empty")
        if not (isinstance(keep, list) and keep and all(type(n) is int and n >= 0 for n in keep)
                and keep == sorted(keep)
                and all(type(extra[k]) in (int, float) and extra[k] > 0 for k in EXTRA_DEFAULTS)
                and extra["cpu_max"] <= 1):
            return broken("invalid gpu_cap_extra")
        result["gpu_cap_extra"] = extra
    if data.get("gpu_cap_share") is not None:
        share = data["gpu_cap_share"]
        if cap is None or not isinstance(share, dict) or set(share) - set(SHARE_DEFAULTS):
            return broken("invalid gpu_cap_share")
        share = dict(SHARE_DEFAULTS, **share)
        if not (all(type(v) in (int, float) and v > 0 for v in share.values())
                and share["ours"] <= 1 and share["others"] <= 1):
            return broken("invalid gpu_cap_share")
        result["gpu_cap_share"] = share
    return result


def apply_local(p, local):
    """The effective policy: the pushed one with node-local limits on top."""
    result = dict(p, **{k: v for k, v in local.items() if k != "gpus_allowed"})
    if "gpus_allowed" in local:
        result[PUSHED_GPUS] = p["gpus_allowed"]
        result["gpus_allowed"] = local["gpus_allowed"]
    return result


def pushed(p):
    """The policy as controllers pushed it, without node-local limits."""
    result = {k: v for k, v in p.items() if k not in NOT_PUSHED}
    if PUSHED_GPUS in p:
        result["gpus_allowed"] = p[PUSHED_GPUS]
    return result


# Policy fields added in 0.2.12. At their defaults they stay out of the hash, so 0.2.11
# controllers, which do not know them, still match a node that keeps them at the defaults.
HASH_OPTIONAL = ("mps", "mps_idle_stop_s", "mps_mem_limit", "mps_dir")


def policy_hash(p):
    p = {k: v for k, v in pushed(p).items() if not (k in HASH_OPTIONAL and v == DEFAULTS[k])}
    return hashlib.sha256(json.dumps(p, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def atomic(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=str(path.parent), delete=False) as f:
        json.dump(value, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)
    fd = os.open(str(path.parent), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def acquire(path, shared=False, wait=0):
    f = path.open("a+")
    end = time.monotonic() + wait
    mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
    while True:
        try:
            fcntl.flock(f, mode | fcntl.LOCK_NB)
            return f
        except BlockingIOError:
            remaining = end - time.monotonic()
            if remaining <= 0:
                f.close()
                return None
            time.sleep(min(0.02, remaining))


def locked(path):
    f = acquire(path, shared=True)
    if f is None:
        return True
    f.close()
    return False


def node_command(*args):
    prefix = [sys.argv[0]] if sys.argv[0].endswith(".pyz") else [
        "-I", "-B", "-S", "-c", "import sys; sys.path.insert(0, sys.argv.pop(1)); "
        "from gpu_turbo.__main__ import main; sys.exit(main())", str(Path(__file__).resolve().parents[2])]
    return [sys.executable] + prefix + ["node"] + list(args)


def service_env():
    return {k: v for k, v in os.environ.items()
            if not k.startswith("GPU_TURBO_") or k in ("GPU_TURBO_HOME", "GPU_TURBO_NVIDIA_SMI",
                                                       "GPU_TURBO_NPU_SMI", "GPU_TURBO_ACCELERATOR",
                                                       "GPU_TURBO_MPS_CONTROL", "GPU_TURBO_SHM_MIN_MIB")}
