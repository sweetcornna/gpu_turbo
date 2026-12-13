"""Coalesce independent CLI waiters without a resident controller service."""
import fcntl
import json
from pathlib import Path
import tempfile
import time

from gpu_turbo.node.common import VERSION, WATCH_BATCH, WATCH_SECONDS
from . import local


def _pending(root):
    pending = {}
    for path in root.glob("*.wait"):
        try:
            with path.open("r+") as f:
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pending.setdefault(f.read(), []).append(path)
                else:
                    # The owner died. A live owner holds its lock from before
                    # publishing the marker until its wait finishes.
                    path.unlink(missing_ok=True)
        except FileNotFoundError:
            continue
    return pending


def _poll(client, host, root, end):
    pending = _pending(root)
    checks = list(pending)
    for start in range(0, len(checks), WATCH_BATCH):
        left = end - time.monotonic()
        if left <= 0:
            return
        group = checks[start:start + WATCH_BATCH]
        reply = client.read(host, "watch", checks=[json.loads(c) for c in group],
                            timeout_s=min(WATCH_SECONDS if len(checks) <= WATCH_BATCH else 1, left))
        for index in reply["ready"]:
            # Unique names prevent a late reply waking a subsequent wait.
            # Only signal readiness. Each owner retrieves its own result.
            for path in pending[group[index]]:
                path.unlink(missing_ok=True)


def ready(client, host, check, timeout, stopped=None):
    """Share wakeups for this host. Persist only the live wait conditions."""
    end = time.monotonic() + timeout
    key = local.digest([host, client.config["hosts"][host], client.config["defaults"], VERSION])
    root = local.paths()[1] / "watch" / key
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as marker:
        path = Path(marker.name)
        try:
            fcntl.flock(marker, fcntl.LOCK_EX)
            json.dump(check, marker, sort_keys=True)
            marker.flush()
            path = path.rename(path.with_suffix(".wait"))
            while path.exists():
                left = end - time.monotonic()
                if left <= 0 or (stopped is not None and stopped.is_set()):
                    return False
                with local.lock(root / "poll.lock", blocking=False) as leader:
                    if leader and path.exists():
                        _poll(client, host, root, end)
                if path.exists():
                    time.sleep(max(0, min(0.1, end - time.monotonic())))
            return True
        finally:
            path.unlink(missing_ok=True)
