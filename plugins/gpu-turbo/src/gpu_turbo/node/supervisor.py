from contextlib import ExitStack
import ctypes
import os
from pathlib import Path
import signal
import time

from . import mps
from .common import acquire, atomic, read_json
from .probe import nonce_of

LIBC = ctypes.CDLL(None, use_errno=True)


def orphan_signal(pid, nonce, sig):
    # 打开后即使该 PID 被复用，fd 也只指向原来的进程。
    fd = LIBC.syscall(434, pid, 0)
    if fd < 0:
        return os.strerror(ctypes.get_errno())
    try:
        if nonce_of(pid) == nonce:
            if LIBC.syscall(424, fd, sig, None, 0) < 0:
                return os.strerror(ctypes.get_errno())
    except (ProcessLookupError, FileNotFoundError, PermissionError) as exc:
        return str(exc)
    finally:
        os.close(fd)
    return None


def signal_children(sig, sent):
    pid = os.getpid()
    children = Path("/proc/%d/task/%d/children" % (pid, pid)).read_text().split()
    # 单线程收割者在这一轮发完信号前不会 wait，子 PID 不能被复用。
    for child in map(int, children):
        if sent.get(child) == sig:
            continue
        try:
            os.kill(child, sig)
            sent[child] = sig
        except ProcessLookupError:
            continue


def descendants():
    """Every process below the supervisor. Orphans of the run are reparented to it (it is their
    subreaper), so the tree holds the whole run."""
    found, todo = set(), [os.getpid()]
    while todo:
        pid = todo.pop()
        try:
            tasks = os.listdir("/proc/%d/task" % pid)
        except OSError:
            continue
        for tid in tasks:
            try:
                kids = Path("/proc/%d/task/%s/children" % (pid, tid)).read_text().split()
            except OSError:
                continue
            for kid in map(int, kids):
                if kid not in found:
                    found.add(kid)
                    todo.append(kid)
    return found


def end_gpu_work(folder, spec, sig, checked):
    """Before `sig` goes out: end the MPS GPU work of the run's processes it would kill (mps.terminate).
    Each process is looked at once; one that handles SIGTERM is looked at again before SIGKILL."""
    pids = {pid for pid in descendants() if pid not in checked and mps.dies_from(pid, sig)}
    if pids:
        checked |= pids
        mps.note(folder, mps.terminate(mps.pipe_env(spec["env"]), pids, sig))


def child(spec, env):
    os.setsid()
    fd = os.open(spec["log"], os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.close(fd)
    os.chdir(spec["cwd"])
    command = spec["command"]
    if spec["setup"]:
        command = "{\n" + spec["setup"] + "\n} && {\n" + command + "\n}"
    os.execvpe("bash", ["bash", "-c", command], env)


def supervise(home, rid):
    folder = home / "runs" / rid
    lock = acquire(folder / "run.lock", wait=1)
    if lock is None:
        return
    with ExitStack() as finished, lock:
        if (folder / "started.json").exists() or (folder / "exit.json").exists():
            return
        # Reconcile the exit after releasing run.lock, including an exit before exec.
        finished.callback((home / "wake").touch)
        cancel = folder / "cancel"
        if cancel.exists():
            atomic(folder / "exit.json", dict(ts=time.time(), exit_code=120, reason=read_json(cancel)["reason"]))
            return
        spec = read_json(folder / "launch.json")
        if LIBC.prctl(36, 1, 0, 0, 0) < 0:  # PR_SET_CHILD_SUBREAPER
            raise OSError(ctypes.get_errno(), "PR_SET_CHILD_SUBREAPER")
        env = dict(os.environ, **spec["env"])
        env.pop("TMUX", None)
        atomic(folder / "started.json", dict(pid=os.getpid(), ts=time.time()))
        read_error, write_error = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(read_error)
            try:
                child(spec, env)
            except OSError as exc:
                os.write(write_error, str(exc).encode())
                os.write(2, (str(exc) + "\n").encode())
            os._exit(125)
        os.close(write_error)
        with os.fdopen(read_error) as pipe:
            startup_error = pipe.read() or None
        code = reason = deadline = None
        sent, checked = {}, set()
        while True:
            try:
                while True:
                    done, status = os.waitpid(-1, os.WNOHANG)
                    if not done:
                        break
                    sent.pop(done, None)
                    if done == pid:
                        code = os.WEXITSTATUS(status) if os.WIFEXITED(status) else 128 + os.WTERMSIG(status)
            except ChildProcessError:
                break
            if reason is None and cancel.exists():
                reason = read_json(cancel)["reason"]
            if code is not None or reason is not None:
                sig = signal.SIGKILL if deadline is not None and time.monotonic() >= deadline else signal.SIGTERM
                if spec.get("mps"):
                    end_gpu_work(folder, spec, sig, checked)
                if deadline is None:
                    deadline = time.monotonic() + spec["term_grace_s"]
                signal_children(sig, sent)
            time.sleep(0.5)
        atomic(folder / "exit.json", dict(ts=time.time(), exit_code=code, reason=reason or startup_error,
                                         launch_failed=startup_error is not None))
