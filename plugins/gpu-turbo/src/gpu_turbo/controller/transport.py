from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
from functools import lru_cache
import io
import json
from pathlib import Path
import shlex
import subprocess
import time
import zipfile

from gpu_turbo import kernel
from gpu_turbo.node.common import acquire
from .local import Failure, digest, paths

_deadline = ContextVar("ssh_deadline", default=None)

_next_follow_ssh = ContextVar("next_follow_ssh", default=None)


@contextmanager
def follow_requests(enabled=True):
    token = _next_follow_ssh.set(0 if enabled else None)
    try:
        yield
    finally:
        _next_follow_ssh.reset(token)


SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "ControlMaster=auto",
       "-o", "ControlPath=~/.ssh/gt2-%C", "-o", "ControlPersist=60", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=2"]
NODE = 'python3 "$HOME/.local/share/gpu-turbo/gpu_turbo.pyz" node '

# Keep two channels available for writes and their metadata lookups even
# with saturated read slots. Long polls never compete with normal queries.
POLL = (0, 1)
READ = (2, 3, 4, 5)
CONTROL = (6, 7) + READ


class Unreachable(Failure):
    pass


class RPCError(Failure):
    def __init__(self, error):
        super().__init__(error["message"])
        self.kind = error["code"]


@contextmanager
def channel(target, slots, timeout):
    root = paths()[1] / "ssh" / digest(target)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    end = time.monotonic() + timeout
    if _deadline.get() is not None:
        end = min(end, _deadline.get())
    while True:
        for slot in slots:
            lock = acquire(root / str(slot))
            if lock is not None:
                with lock:
                    left = end - time.monotonic()
                    if left <= 0:
                        raise Unreachable(target + ": ssh channel timeout")
                    yield left
                return
        left = end - time.monotonic()
        if left <= 0:
            raise Unreachable(target + ": ssh channel timeout")
        time.sleep(min(left, 0.05))


@lru_cache(maxsize=1)
def archive():
    output = io.BytesIO()
    pkg = Path(__file__).resolve().parents[1]
    with zipfile.ZipFile(output, "w") as z:
        z.writestr(zipfile.ZipInfo("__main__.py"), "from gpu_turbo.__main__ import main\nraise SystemExit(main())\n")
        files = [pkg / "__init__.py", pkg / "__main__.py"]
        for directory in ("kernel", "node"):
            files.extend((pkg / directory).rglob("*.py"))
        for file in sorted(files):
            z.writestr(zipfile.ZipInfo(file.relative_to(pkg.parent).as_posix()), file.read_bytes())
    return output.getvalue()


@lru_cache(maxsize=1)
def content_hash():
    return hashlib.sha256(archive()).hexdigest()


@lru_cache(maxsize=1)
def remote_script():
    return Path(__file__).with_name("remote.py").read_text()


class Transport:
    def __init__(self, config):
        self.config = config

    def connection(self, host):
        # Alternate routes to a host share one budget. Separate controllers
        # with different lock directories must not share a control socket.
        target = self.config["hosts"][host]["ssh"][0]
        key = digest([str(paths()[1]), target])[:10]
        args = [a.replace("gt2-%C", "gt2-" + key + "-%C") for a in SSH]
        return target, args

    def shell(self, host, command, data=b"", timeout=65, slots=READ):
        errors = []
        target, ssh = self.connection(host)
        for alias in self.config["hosts"][host]["ssh"]:
            next_call = _next_follow_ssh.get()
            if next_call is not None:
                time.sleep(max(0, next_call - time.monotonic()))
                _next_follow_ssh.set(time.monotonic() + 1)
            try:
                with channel(target, slots, timeout) as left:
                    r = subprocess.run(ssh + [alias, command], input=data, capture_output=True, timeout=left)
            except subprocess.TimeoutExpired:
                errors.append(alias + ": ssh timeout")
                continue
            if r.returncode == 0:
                return r.stdout
            errors.append(r.stderr.decode(errors="replace").strip())
            if r.returncode != 255:
                break
        raise Unreachable(host + ": " + " / ".join(errors))

    def json(self, host, command, data=b"", **options):
        raw = self.shell(host, command, data, **options)
        for line in reversed(raw.splitlines()):
            try:
                return json.loads(line)
            except (ValueError, UnicodeError):
                continue
        raise Unreachable(host + ": non-JSON response")

    def remote(self, host, op, *args, data=b""):
        return self.json(host, shlex.join(["python3", "-c", remote_script(), op, *args]), data,
                         slots=CONTROL if op == "meta" else READ)

    def rpc(self, host, req):
        slots = POLL if req["op"] in ("watch", "wait") else CONTROL if "req_id" in req else READ
        reply = self.json(host, NODE + "rpc", json.dumps(req).encode(), slots=slots)
        if not isinstance(reply, dict) or type(reply.get("ok")) is not bool:
            raise Unreachable(host + ": invalid RPC response")
        if not reply["ok"]:
            error = reply.get("error")
            if not isinstance(error, dict) or not {"code", "message"} <= error.keys():
                raise Unreachable(host + ": invalid RPC error")
            if error["code"] in ("busy", "daemon_not_running"):
                raise Unreachable(host + ": " + error["message"])
            raise RPCError(error)
        if not isinstance(reply.get("result"), dict):
            raise Unreachable(host + ": invalid RPC result")
        return reply["result"]

    def ensure(self, host):
        self.shell(host, NODE + "ensure")

    def sync(self, host, root, variant, excludes):
        target, ssh = self.connection(host)
        args = ["rsync", "-az", "-e", shlex.join(ssh)]
        for pattern in excludes:
            args.extend(["--exclude", pattern])
        for alias in self.config["hosts"][host]["ssh"]:
            with channel(target, READ[:2], 65):
                r = subprocess.run(args + ["--", str(root) + "/", alias + ":" + shlex.quote(variant["cwd"]) + "/"],
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if r.returncode == 0:
                return
            if r.returncode != 255:
                break
        raise Failure(r.stderr.decode(errors="replace"))


def probe(transport, host, effective):
    args = [effective["accelerator"]] if "accelerator" in effective else []
    raw = transport.remote(host, "probe", *args)
    if raw.get("accelerator") == "npu" or "npu" in raw:
        cards = kernel.parse_npus(*raw["npu"])
    else:
        cards = kernel.parse_gpus(*raw["gpu"])
    before, after = [kernel.parse_stat(raw[k], raw["ncores"]) for k in ("start", "end")]
    cpu = kernel.cpu_sample(before, after, 0, 1)
    result = kernel.account_host(cpu, kernel.parse_meminfo(raw["mem"]), [], effective)
    gpus = kernel.account_gpus(cards, [], raw["users"], {}, effective)
    return dict(result, host=host, ts=time.time(), deployed=False, policy=effective, jobs=[], gpus=gpus,
                profiles={}, last_grant_at={})


def parallel(hosts, fn, deadline=None):
    def read(h):
        _deadline.set(deadline)
        try:
            return fn(h)
        except Failure as exc:
            return dict(host=h, unreachable=str(exc))
    pool = ThreadPoolExecutor()
    try:
        tasks = {pool.submit(read, h): h for h in hosts}
        if deadline is None:
            return {h: task.result() for task, h in tasks.items()}
        done, _ = wait(tasks, timeout=max(0, deadline - time.monotonic()))
        return {tasks[task]: task.result() for task in done}
    finally:
        pool.shutdown(wait=deadline is None)

