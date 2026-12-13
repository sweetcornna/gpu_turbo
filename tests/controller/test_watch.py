from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from gpu_turbo.controller import transport, watch
from gpu_turbo.controller.client import Client
from gpu_turbo.node import rpc, store


class WatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, GPU_TURBO_CTL_HOME=tmp.name)
        env.start()
        self.addCleanup(env.stop)
        self.client = Client(dict(defaults={}, hosts={"h": dict(ssh=["local"])}))
        self.check = dict(id="j-first", states=["succeeded", "failed", "moved"])

    def test_node_checks_jobs_and_events_without_consuming(self):
        db = store.connect(self.root)
        self.addCleanup(db.close)
        for jid, state in (("j-first", "running"), ("j-other", "failed")):
            db.execute("INSERT INTO jobs VALUES (?, ?, '{}')", (jid, state))
        store.event(db, "h", "job.started", dict(session="s"), {}, time.time())
        checks = [self.check, dict(self.check, id="j-other"), dict(self.check, id="missing"),
                  dict(session="s", cursor=0), dict(session="other", cursor=0), dict(session="s", cursor=1)]
        for _ in range(2):
            self.assertEqual(rpc.watch(db, dict(checks=checks)), dict(ready=[1, 2, 3]))
        self.assertEqual(rpc.watch(db, dict(checks=[self.check], timeout_s=0.01)), dict(ready=[]))
        for bad in [[], [{}], [None], [dict(id="bad/id", states=["ok"])], [dict(session="s", cursor=-1)],
                    [dict(session="s", cursor=True)], [dict(id="j", states=[])], [self.check] * 257]:
            with self.assertRaises(ValueError):
                rpc.watch(db, dict(checks=bad))
        with self.assertRaises(ValueError):
            rpc.watch(db, dict(checks=checks, timeout_s=100))

    def test_wal_change_wakes_a_poll(self):
        db = store.connect(self.root)
        self.addCleanup(db.close)
        db.execute("INSERT INTO jobs VALUES ('j-first', 'running', '{}')")
        def change():
            other = store.connect(self.root)
            try:
                time.sleep(.1)
                other.execute("UPDATE jobs SET state='moved'")
            finally:
                other.close()
        with ThreadPoolExecutor() as pool:
            update = pool.submit(change)
            self.assertEqual(rpc.watch(db, dict(checks=[self.check], timeout_s=2)), dict(ready=[0]))
            update.result()

    def test_one_poll_multiple_owners_and_distinct_conditions(self):
        seen, started, resume = [], threading.Event(), threading.Event()
        checks = [self.check] * 8 + [dict(session="s", cursor=2), dict(self.check, id="j-second")]
        def read(host, op, checks, timeout_s):
            self.assertEqual((host, op), ("h", "watch"))
            seen.append(checks)
            if len(seen) == 1:
                started.set()
                self.assertTrue(resume.wait(3))
                return dict(ready=[])
            return dict(ready=[i for i,c in enumerate(checks) if c != self.check or len(seen) > 2])

        with patch.object(self.client, "read", side_effect=read), ThreadPoolExecutor(len(checks)) as pool:
            waits = [pool.submit(watch.ready, self.client, "h", c, 5) for c in checks]
            self.assertTrue(started.wait(2))
            end = time.monotonic() + 2
            while len(list(self.root.rglob("*.wait"))) < len(checks) and time.monotonic() < end:
                time.sleep(.01)
            resume.set()
            self.assertTrue(all(t.result() for t in waits))
        self.assertEqual(len(seen), 3)
        self.assertEqual([len(x) for x in seen[1:]], [3, 1])
        self.assertEqual(seen[-1], [self.check])
        self.assertFalse(list(self.root.rglob("*.wait")))

    def test_stale_owner_does_not_block_replacement(self):
        prog = """
from gpu_turbo.controller import watch
from gpu_turbo.controller.client import Client
import time
client = Client(dict(defaults={}, hosts={"h": dict(ssh=["local"])}))
def stalled(*args, **kwargs):
    print('polling', flush=True)
    time.sleep(10)
client.read = stalled
watch.ready(client, 'h', dict(id='stale', states=['moved']), 15)
"""
        env = dict(os.environ, PYTHONPATH=str(Path(watch.__file__).resolve().parents[2]))
        with subprocess.Popen([sys.executable, "-B", "-c", prog], stdout=subprocess.PIPE, env=env) as child:
            try:
                self.assertEqual(child.stdout.readline(), b"polling\n")
                self.assertFalse(watch.ready(self.client, "h", self.check, .03))
            finally:
                child.kill()
        self.assertEqual(len(list(self.root.rglob("*.wait"))), 1)
        with patch.object(self.client, "read", return_value=dict(ready=[0])) as read:
            self.assertTrue(watch.ready(self.client, "h", self.check, 1))
            self.assertEqual(read.call_args.kwargs["checks"], [self.check])
        self.assertFalse(list(self.root.rglob("*.wait")))
        with patch.object(self.client, "read", side_effect=transport.Unreachable("network")):
            with self.assertRaises(transport.Unreachable):
                watch.ready(self.client, "h", self.check, 1)
        self.assertFalse(list(self.root.rglob("*.wait")))

    def test_channel_budget_deadline_control_reserve_and_host_isolation(self):
        with ExitStack() as locks:
            for _ in range(2):
                locks.enter_context(transport.channel("local", transport.POLL, 1))
            for _ in range(4):
                locks.enter_context(transport.channel("local", transport.READ, 1))
            with self.assertRaises(transport.Unreachable):
                self.client.transport.shell("h", "true", timeout=.03)
            with transport.channel("other", transport.READ, .5):
                pass
            ok = subprocess.CompletedProcess([], 0, stdout=json.dumps(dict(ok=True, result={})).encode())
            with patch.object(transport.subprocess, "run", return_value=ok):
                self.assertEqual(self.client.transport.rpc("h", dict(op="cancel", req_id="id")), {})
            data = transport.parallel(["h"], lambda h: self.client.transport.shell(h, "true"),
                                      deadline=time.monotonic()+.05)
            self.assertTrue(not data or "unreachable" in data["h"])
        with transport.channel("local", transport.POLL, .5):
            pass

    def test_alternate_routes_do_not_multiply_channel_budget(self):
        t = self.client.transport
        target, first = t.connection("h")
        t.config["hosts"]["h"]["ssh"].append("backup")
        self.assertEqual(t.connection("h"), (target, first))
        with patch.dict(os.environ, GPU_TURBO_CTL_HOME=str(self.root / "another")):
            self.assertNotEqual(t.connection("h")[1], first)
        with ExitStack() as locks, patch.object(transport.subprocess, "run") as run:
            for _ in transport.READ:
                locks.enter_context(transport.channel(target, transport.READ, .5))
            with self.assertRaises(transport.Unreachable):
                t.shell("h", "true", timeout=.02)
            run.assert_not_called()
