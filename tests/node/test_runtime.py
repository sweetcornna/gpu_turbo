from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import io
import json
import shlex
import signal
import threading
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from unittest.mock import patch

from gpu_turbo import kernel
from gpu_turbo.node import daemon, probe, rpc, store, supervisor
from gpu_turbo.node.common import acquire, atomic, locked, policy, policy_hash, read_json
from gpu_turbo.node.supervisor import LIBC

NODE = [sys.executable, "-m", "gpu_turbo", "node"]
FAKE = str(Path(__file__).with_name("fake_smi.py").resolve())
FAKE_MPS = str(Path(__file__).with_name("fake_mps.py").resolve())


@unittest.skipUnless(sys.platform == "linux", "Linux /proc, flock and subreaper")
class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 收养故意杀 supervisor 的用例留下的孤儿，测试不依赖远端 PID 1 的收割行为。
        if LIBC.prctl(36, 1, 0, 0, 0):
            raise OSError("cannot become subreaper")

    @classmethod
    def tearDownClass(cls):
        LIBC.prctl(36, 0, 0, 0, 0)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="n-")
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        env = patch.dict(os.environ, GPU_TURBO_HOME=tmp.name, GPU_TURBO_NVIDIA_SMI=FAKE)
        env.start()
        self.addCleanup(env.stop)
        self.settings = dict(host="test", tick_busy_s=0.12, tick_idle_s=0.12, claim_ttl_s=60,
                             term_grace_s=0.2, probe_timeout_s=2, supervisor_retry_s=0.3,
                             cpu_reserve=0, mem_reserve_mib=0, mps=False)
        self.configure()
        self.gpus([0])
        self.db = store.connect(self.home)
        self.children = []
        self.addCleanup(self.clean)

    def clean(self):
        if locked(self.home / "daemon.lock"):
            with store.transaction(self.db, True):
                store.put(self.db, "shutdown", time.monotonic())
            (self.home / "wake").touch()
            self.until(lambda: not locked(self.home / "daemon.lock"))
        for folder in (self.home / "runs").glob("*"):
            atomic(folder / "cancel", dict(reason="cancelled"))
        (self.home / "finish").touch()
        for child in self.children:
            child.wait(timeout=10)
        # 这里只 wait 自己启动和收养的进程；检查所有后台进程确已退出。
        def drained():
            try:
                return os.waitpid(-1, os.WNOHANG)[0] > 0 and drained()
            except ChildProcessError:
                return True
        self.until(drained)
        self.db.close()

    def configure(self, **values):
        self.settings.update(values)
        atomic(self.home / "policy.json", self.settings)

    def gpus(self, used, **extras):
        atomic(self.home / "smi.json", dict(used=used, **extras))

    def until(self, condition):
        end = time.monotonic() + 15
        while time.monotonic() < end:
            result = condition()
            if result:
                return result
            time.sleep(0.025)
        log = self.home / "daemon.log"
        self.fail("condition timed out; daemon.log: " + (log.read_text()[-3000:] if log.exists() else "(foreground)"))

    def start(self, *args):
        child = subprocess.Popen(NODE + list(args))
        self.children.append(child)
        return child

    def stop(self):
        self.call("shutdown")
        self.until(lambda: not locked(self.home / "daemon.lock"))

    def message(self, op, req_id=None, **args):
        return dict(v=1, op=op, args=args, req_id=req_id or uuid.uuid4().hex)

    def send(self, req):
        run = subprocess.run(NODE + ["rpc"], input=json.dumps(req), stdout=subprocess.PIPE, text=True,
                             check=True, timeout=20)
        return json.loads(run.stdout)

    def call(self, op, **args):
        res = self.send(self.message(op, **args))
        self.assertTrue(res["ok"], res)
        return res["result"]

    def spec(self, jid, command=":", cpu=False, reserve=False, cpus=1, **extras):
        j = dict(id=jid, project="p", name=jid, owner=dict(session="s"), retries_oom=0,
                 variants={"test": dict(cwd=str(self.home))}, res=dict(gpus=[0, 0] if cpu else [1, 1],
                 vram_mib=20480), command=command, kind="reserve" if reserve else "batch")
        if cpus is not None:
            j["res"]["cpus"] = cpus
        if not reserve:
            j["run_ids"] = [jid + "-1"]
        j.update(extras)
        return j

    def submit(self, *specs):
        result = self.call("submit", jobs=list(specs))
        self.assertEqual([i["status"] for i in result["jobs"]], ["accepted"] * len(specs))

    def state(self, jid):
        return store.jobs(self.db, "WHERE id=?", (jid,))[0]["state"]

    def reaches(self, jid, state):
        self.until(lambda: self.state(jid) == state)

    def prepared(self, specs):
        with acquire(self.home / "daemon.lock"):
            with store.transaction(self.db, True):
                items = rpc.submit(self.db, specs, policy(self.home, self.settings), time.time())["jobs"]
                self.assertTrue(all(i["status"] == "accepted" for i in items), items)
            return daemon.tick(self.db, self.home)

    def launch_file(self, status, jid):
        j = next(j for j in status["jobs"] if j["id"] == jid)
        r = self.db.execute("SELECT * FROM runs WHERE run_id=?", (j["run"],)).fetchone()
        folder = self.home / "runs" / j["run"]
        folder.mkdir(parents=True)
        Path(r["log"]).parent.mkdir(exist_ok=True)
        atomic(folder / "launch.json", json.loads(r["launch"]))
        return folder

    def test_status_and_tick_apply_the_same_daemon_memory_scope(self):
        limits = dict(cgroup_limit_mib=1024, cgroup_free_mib=123)
        with acquire(self.home / "daemon.lock") as lock, patch.object(
                probe, "cgroup_memory", return_value=limits) as read:
            lock.write("4001")
            lock.flush()
            tick = daemon.tick(self.db, self.home)
            raw = store.meta(self.db, "raw")
            store.put(self.db, "raw", dict(raw, ts=0))  # Force a separate RPC probe.
            fresh = rpc.read_op(self.db, self.home, "status", {}, tick["policy"])
        self.assertEqual([call.args for call in read.call_args_list], [(4001,), (4001,)])
        for snap in (tick, fresh):
            self.assertEqual(snap["mem"]["commit_limit_mib"], 1024)
            self.assertLessEqual(snap["mem"]["free_mib"], 123)

    def test_watch_does_not_wait_for_an_unrelated_write_transaction(self):
        # On an already initialized boot a reader only needs the last committed state.
        def read():
            with closing(store.connect(self.home)) as db:
                return rpc.watch(db, dict(checks=[dict(session="s", cursor=0)]))

        with ThreadPoolExecutor(1) as pool:
            with store.transaction(self.db, True):
                store.event(self.db, "test", "pending", dict(session="s"), {}, time.time())
                self.assertEqual(pool.submit(read).result(timeout=2), dict(ready=[]))
        self.assertEqual(read(), dict(ready=[0]))

    def test_b01_concurrent_submit(self):
        env = dict(os.environ)
        del env["GPU_TURBO_NVIDIA_SMI"]
        invalid = subprocess.run(NODE + ["ensure"], env=env, capture_output=True)
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn(b"GPU_TURBO_NVIDIA_SMI", invalid.stderr)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(self.submit, [self.spec(j, reserve=True) for j in ("a", "b")]))
        self.until(lambda: "granted" in (self.state("a"), self.state("b")))
        result = self.call("status")
        self.assertCountEqual([j["state"] for j in result["jobs"]], ["granted", "queued"])
        self.assertEqual(len(result["gpus"][0]["leases"]), 1)

    def test_b02_committed_grant_restarts_once(self):
        self.prepared([self.spec("a", "echo x >> count")])
        self.assertEqual(self.state("a"), "starting")
        self.assertFalse((self.home / "runs/a-1/started.json").exists())
        self.start("daemon")
        self.reaches("a", "succeeded")
        self.assertEqual((self.home / "count").read_text(), "x\n")
        self.assertEqual(len(self.call("info", id="a")["runs"]), 1)

    def test_b03_dead_supervisor_holds_lease(self):
        cmd = "echo x >> count; while [ ! -f finish ]; do sleep .05; done"
        status = self.prepared([self.spec("a", cmd)])
        folder = self.launch_file(status, "a")
        sup = self.start("supervise", "a-1")
        self.until(lambda: (self.home / "count").exists())
        self.assertEqual(read_json(folder / "started.json")["pid"], sup.pid)
        sup.kill()
        sup.wait(timeout=5)
        self.start("daemon")
        self.reaches("a", "orphaned")
        self.assertEqual(len(store.leases(self.db)), 1)
        (self.home / "finish").touch()
        self.reaches("a", "lost")
        self.assertEqual(store.leases(self.db), [])
        self.assertEqual((self.home / "count").read_text(), "x\n")

    def test_b04_two_supervisors(self):
        status = self.prepared([self.spec("a", "echo x >> count")])
        folder = self.launch_file(status, "a")
        pair = [self.start("supervise", "a-1") for _ in range(2)]
        self.assertEqual([p.wait(timeout=5) for p in pair], [0, 0])
        self.assertEqual(read_json(folder / "exit.json")["exit_code"], 0)
        self.assertEqual((self.home / "count").read_text(), "x\n")

        for marker in ("exit.json", "started.json"):
            path = folder / marker
            path.rename(folder / "saved")
            self.assertEqual(self.start("supervise", "a-1").wait(timeout=5), 0)
            self.assertFalse(path.exists())
            self.assertEqual((self.home / "count").read_text(), "x\n")
            (folder / "saved").rename(path)

    def test_b05_cancel_descendants(self):
        decoy = subprocess.Popen(["sleep", "120"], env=dict(os.environ, GPU_TURBO_NONCE="same-name-different-value"))
        self.children.append(decoy)
        self.addCleanup(lambda: decoy.terminate() if decoy.poll() is None else None)
        tmux = shutil.which("tmux")
        cmd = ["sleep 120 & echo $! > background",
               "( setsid sh -c 'echo $$ > detached; exec sleep 120' & wait ) &"]
        if tmux:
            cmd += ["tmux -f /dev/null new-session -d 'sleep 120'",
                    "tmux display-message -p '#{pid}' > server"]
        cmd += ["trap 'echo term > term' TERM", "echo $$ > main",
                "while [ ! -f finish ]; do sleep .05; done"]
        self.submit(self.spec("tree", "\n".join(cmd)))
        files = ["background", "detached", "main"] + (["server"] if tmux else [])
        self.until(lambda: all((self.home / f).exists() and (self.home / f).read_text().strip() for f in files))
        pids = [int((self.home / f).read_text()) for f in files]
        self.assertTrue(all(Path("/proc", str(pid)).exists() for pid in pids))
        self.call("cancel", id="tree")
        self.reaches("tree", "cancelled")
        self.assertTrue(all(not Path("/proc", str(pid)).exists() for pid in pids))
        self.assertTrue((self.home / "term").exists())
        self.assertEqual(self.call("info", id="tree")["runs"][0]["exit_code"], 137)
        self.assertIsNone(decoy.poll())

    def test_b05_explicit_orphan_cancel(self):
        cmd = "echo $$ > child; trap '' TERM; while [ ! -f finish ]; do sleep .05; done"
        status = self.prepared([self.spec("a", cmd)])
        self.launch_file(status, "a")
        sup = self.start("supervise", "a-1")
        self.until(lambda: (self.home / "child").exists())
        sup.kill()
        sup.wait(timeout=5)
        daemon.tick(self.db, self.home)
        self.assertEqual(self.state("a"), "orphaned")
        decoy = subprocess.Popen(["sleep", "120"], env=dict(os.environ, GPU_TURBO_NONCE="different"))
        self.children.append(decoy)
        self.addCleanup(lambda: decoy.terminate() if decoy.poll() is None else None)
        nonce, = self.db.execute("SELECT nonce FROM runs").fetchone()
        self.assertNotIn(str(decoy.pid), probe.processes({nonce}, set(), set()))
        with acquire(self.home / "daemon.lock"):
            self.call("cancel", id="a")
            # 模拟扫描后 PID 指向诱饵，送信号前仍须从 pidfd 对应的进程复核。
            real_nonce = probe.nonce_of
            with patch.object(probe, "nonce_of", side_effect=lambda pid: nonce if pid == decoy.pid else real_nonce(pid)), \
                    patch.object(supervisor.os, "kill", side_effect=AssertionError("expected pidfd")):
                daemon.tick(self.db, self.home)
            self.assertIsNone(decoy.poll())
        self.start("daemon")
        self.reaches("a", "lost")
        self.assertFalse(store.leases(self.db))
        self.assertFalse((self.home / "finish").exists())

    def test_b06_replay_submit_exec_cancel(self):
        requests = [self.message("submit", jobs=[self.spec("r", reserve=True)]),
                    self.message("exec", id="r", run_id="cmd", command="echo x >> count; exec sleep 120"),
                    self.message("cancel", id="r")]
        for req, state in zip(requests, ("granted", "running", "cancelled")):
            first = self.send(req)
            self.assertTrue(first["ok"], first)
            self.reaches("r", state)
            self.assertEqual(self.send(req), first)
        self.assertEqual((self.home / "count").read_text(), "x\n")
        info = self.call("info", id="r")
        self.assertEqual(len(info["runs"]), 1)
        self.assertEqual(len(info["leases"]), 1)
        self.assertEqual([e["kind"] for e in self.call("events")["events"]].count("job.cancelled"), 1)

    def test_b07_expiry_unblocks_next(self):
        self.configure(claim_ttl_s=0.5)
        self.submit(self.spec("a", reserve=True), self.spec("b"))
        self.reaches("a", "expired")
        self.reaches("b", "succeeded")
        events = [e["kind"] for e in self.call("events", job="a")["events"]]
        self.assertIn("lease.expiring", events)
        self.assertIn("lease.expired", events)

    def test_b07_claim_races_expiry(self):
        status = self.prepared([self.spec("a", reserve=True)])
        j, = status["jobs"]
        opened, start, entered = (threading.Event() for _ in range(3))

        def claim():
            db = store.connect(self.home)
            db.set_trace_callback(lambda sql: entered.set() if sql == "BEGIN IMMEDIATE" else None)
            opened.set()
            self.assertTrue(start.wait(5))
            with patch.object(store, "connect", return_value=db):
                return rpc.handle(self.home, self.message("exec", id="a", run_id="claim", command=":"))

        with acquire(self.home / "daemon.lock"), ThreadPoolExecutor(1) as pool:
            future = pool.submit(claim)
            self.assertTrue(opened.wait(5))
            with store.transaction(self.db, True):
                start.set()
                self.assertTrue(entered.wait(5))
                self.assertFalse(future.done())
                daemon.reconcile_queue(self.db, status["policy"], j["granted_at"] + j["claim_ttl_s"] + 1, [j])
            reply = future.result(timeout=5)
        self.assertEqual(reply["error"]["code"], "invalid_request")
        self.assertEqual(self.state("a"), "expired")
        self.assertFalse(self.db.execute("SELECT * FROM runs").fetchall())
        self.assertEqual(self.db.execute("SELECT count(*) FROM events WHERE kind='lease.expired'").fetchone()[0], 1)

    def test_b08_bad_card(self):
        self.gpus([0, 0], bad=[0])
        self.submit(self.spec("gpu", reserve=True), self.spec("cpu", cpu=True), self.spec("q", reserve=True))
        self.reaches("gpu", "granted")
        self.reaches("cpu", "succeeded")
        s = self.call("status")
        self.assertEqual([c["healthy"] for c in s["gpus"]], [False, True])
        self.assertEqual(self.state("q"), "queued")
        self.assertEqual(store.leases(self.db)[0]["gpu_index"], 1)

    def test_b08_timeout_continues_cpu(self):
        self.configure(probe_timeout_s=0.3)
        self.gpus([0], delay=2)
        self.submit(self.spec("gpu"), self.spec("cpu", cpu=True))
        self.reaches("cpu", "succeeded")
        self.assertEqual(self.state("gpu"), "queued")
        self.assertTrue(self.call("events", kind="host.probe_failed")["events"])
        self.assertTrue(locked(self.home / "daemon.lock"))
        self.gpus([0])
        self.reaches("gpu", "succeeded")

    def test_b09_dependencies_restart(self):
        cmd = "while [ ! -f finish ]; do sleep .05; done"
        self.submit(self.spec("p", cmd, cpu=True), self.spec("f", cmd + "; exit 7", cpu=True),
                    self.spec("ok", after=["p"], cpu=True), self.spec("no", after=["f"], cpu=True))
        self.reaches("p", "running")
        self.reaches("f", "running")
        self.assertTrue(self.call("info", id="p")["job"]["pinned"])
        self.assertEqual((self.state("ok"), self.state("no")), ("held", "held"))
        self.stop()
        (self.home / "finish").touch()
        self.start("daemon")
        self.reaches("ok", "succeeded")
        self.reaches("no", "cancelled")
        self.assertEqual(self.call("info", id="no")["job"]["reason"], "dep_failed")

    def test_b10_boot_change(self):
        self.gpus([0, 0, 0])
        self.prepared([self.spec(j) for j in ("a", "b", "c")] + [self.spec("q", tags=["other"])])
        with store.transaction(self.db, True):
            store.put(self.db, "boot_id", "previous-boot")
            for j, state in [("b", "running"), ("c", "orphaned")]:
                self.db.execute("UPDATE jobs SET state=? WHERE id=?", (state, j))
                self.db.execute("UPDATE runs SET state=? WHERE job_id=?", (state, j))
        with acquire(self.home / "daemon.lock"):
            reply = self.send(self.message("cancel", id="a"))
            self.assertTrue(reply["ok"], reply)
            self.assertEqual(self.state("c"), "lost")
        self.assertEqual([self.state(j) for j in "abcq"], ["lost", "lost", "lost", "queued"])
        self.assertEqual(store.leases(self.db), [])
        self.assertEqual({r[0] for r in self.db.execute("SELECT reason FROM runs")}, {"reboot"})

    def test_b11_environment(self):
        self.submit(self.spec("gpu", "env > gpu.env", cpus=None), self.spec("cpu", "env > cpu.env", cpu=True, cpus=None))
        self.reaches("cpu", "succeeded")
        self.reaches("gpu", "succeeded")
        env = dict(line.split("=", 1) for line in (self.home / "gpu.env").read_text().splitlines() if "=" in line)
        self.assertEqual(env["GPU_TURBO_CPUS"], str(min(8, os.cpu_count())))
        self.assertIn("GPU_TURBO_CPUS=1", (self.home / "cpu.env").read_text().splitlines())
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0")
        self.assertEqual(env["GPU_TURBO_VRAM_MIB"], "20480")
        nonce = self.db.execute("SELECT nonce FROM runs WHERE job_id='gpu'").fetchone()[0]
        self.assertTrue(nonce)
        self.assertEqual(env["GPU_TURBO_NONCE"], nonce)
        self.assertEqual(env["TMUX_TMPDIR"], str(self.home / "runs/gpu-1"))
        self.assertIn("CUDA_VISIBLE_DEVICES=", (self.home / "cpu.env").read_text().splitlines())

    def test_b12_oom_retry_and_final(self):
        self.gpus([1400])
        j = self.spec("oom", "echo 'CUDA out of memory'; exit 5", retries_oom=2, run_ids=["r1", "r2", "r3"])
        self.submit(j)
        self.until(lambda: store.jobs(self.db)[0].get("retry_gpu_uuid"))
        self.assertEqual(self.state("oom"), "queued")
        self.gpus([0])
        self.reaches("oom", "oom")
        info = self.call("info", id="oom")
        self.assertEqual([r["state"] for r in info["runs"]], ["oom", "oom"])
        self.assertEqual([l["reserved_mib"] for l in info["leases"]], [20480, 24064])
        self.assertEqual(info["job"]["retries_oom"], 1)
        self.assertIn("out of memory", self.call("logs", run_id="r2")["text"])

    def test_b12_oom_after_policy_closes_gpu(self):
        self.gpus([1400])
        cmd = "while [ ! -f finish ]; do sleep .05; done; echo CUDA_ERROR_OUT_OF_MEMORY; exit 1"
        self.submit(self.spec("a", cmd, retries_oom=1, run_ids=["a1", "a2"]))
        self.reaches("a", "running")
        changed = self.call("set_policy", policy=dict(self.settings, gpus_allowed=[]))
        self.assertEqual(self.call("hello")["policy_hash"], changed["policy_hash"])
        (self.home / "finish").touch()
        self.reaches("a", "queued")
        self.assertEqual(self.call("info", id="a")["runs"][0]["state"], "oom")
        self.gpus([0])
        self.call("set_policy", policy=self.settings)
        self.reaches("a", "oom")

    def test_b13_ensure_single_daemon(self):
        self.assertFalse(locked(self.home / "daemon.lock"))
        subprocess.run(NODE + ["ensure"], check=True)
        path = self.home / "daemon.lock"
        self.until(lambda: path.read_text() and locked(path))
        pid = int(path.read_text())
        subprocess.run(NODE + ["ensure"], check=True)
        self.assertEqual(int(path.read_text()), pid)
        self.assertTrue(self.call("hello")["daemon_alive"])
        self.stop()
        self.assertFalse(locked(path))

    def test_b14_events_and_wait(self):
        self.submit(self.spec("a", "while [ ! -f finish ]; do sleep .05; done"))
        self.reaches("a", "running")
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(self.call, "wait", id="a", states=["succeeded"], timeout_s=10)
            time.sleep(0.25)
            self.assertFalse(future.done())
            (self.home / "finish").touch()
            self.assertEqual(future.result()["job"]["state"], "succeeded")
        page = self.call("events", session="s", limit=2)
        next_page = self.call("events", project="p", cursor=page["cursor"], limit=2)
        events = page["events"] + next_page["events"]
        self.assertEqual([e["kind"] for e in events], ["job.queued", "job.granted", "job.started", "job.finished"])
        self.assertEqual(sorted(set(e["id"] for e in events)), [e["id"] for e in events])
        self.assertEqual(self.call("events", cursor=next_page["cursor"])["events"], [])

    def test_upgrade_reconciles_legacy_running_lease(self):
        self.prepared([self.spec("train")])
        lease, = store.leases(self.db)
        lease.pop("fixed_vram")
        now = time.time()
        lease.update(elastic=False, reserved_mib=24063, peak_mib=20924, peak_at=now-400)
        store.save_lease(self.db, lease)
        self.db.execute("UPDATE runs SET started_at=?", (now-1000,))
        nonce, = self.db.execute("SELECT nonce FROM runs").fetchone()
        raw = store.meta(self.db, "raw")
        raw["cards"][0].update(used_mib=17848, free_mib=6500, apps=[dict(pid=12345, used_mib=17848, util=50)])
        raw["procs"] = {"12345": dict(nonce=nonce)}
        p = store.effective(self.db, self.home)
        snap = probe.snapshot(self.db, self.home, p, raw)
        c, = snap["gpus"]
        self.assertTrue(c["leases"][0]["elastic"])
        reconciled = kernel.reconcile_card(c, {"train": now-1000}, snap["profiles"], p, now, False)["card"]
        self.assertEqual(reconciled["leases"][0]["reserved_mib"], 21436)
        self.assertGreaterEqual(reconciled["sched_free_mib"], 2048)

    def test_reaped_children_count_once_across_samples(self):
        p = policy(self.home, self.settings)
        hz = os.sysconf("SC_CLK_TCK")
        parent = dict(nonce="work", start="10", ticks=5, child_ticks=500 * hz, rss=50)
        child = dict(nonce="work", start="11", ticks=hz, child_ticks=hz, rss=20)
        raw = {}
        # First, a short child starts and finishes between samples. A second
        # child is observed alive with 2 CPU seconds and reaped with 3.
        for children, live, expected in [(500, False, None), (502, False, 2),
                                         (502, True, 2), (505, False, 1), (505, False, 0)]:
            procs = {"1": dict(parent, child_ticks=children * hz)}
            if live:
                procs["2"] = child
            with patch.object(probe, "processes", return_value=procs):
                prev = raw
                if prev:
                    prev["clock"] = time.monotonic() - 2
                raw = probe.measure(p, prev, [{"nonce": "work"}], set())
            usage = raw["usage"]["work"]
            self.assertEqual(usage["observed_rss_mib"], (70 if live else 50) * os.sysconf("SC_PAGE_SIZE") / 1048576)
            if expected is None:
                self.assertNotIn("observed_cpus", usage)
            else:
                self.assertAlmostEqual(usage["observed_cpus"] * (raw["clock"] - prev["clock"]), expected)

    def test_only_a_paired_cpu_sample_can_lend_idle_cores_to_next_grant(self):
        p = policy(self.home, self.settings)
        tenant = self.spec("tenant", cpu=True)
        tenant["res"]["cpus"] = 8
        self.prepared([tenant])
        nonce, = self.db.execute("SELECT nonce FROM runs WHERE job_id='tenant'").fetchone()
        start = time.time() - 100
        self.db.execute("UPDATE runs SET state='running',started_at=? WHERE job_id='tenant'", (start,))
        running, = store.jobs(self.db)
        running.update(state="running")
        running["res"].pop("fixed_cpus")
        store.save(self.db, running)
        waiting = self.spec("waiting", cpu=True)
        waiting["res"]["cpus"] = 8
        rpc.submit(self.db, [waiting], p, time.time())
        procs = {"123": dict(nonce=nonce, start="11", ticks=20, rss=10)}
        with patch.object(probe, "processes", return_value=procs):
            first = probe.measure(p, {}, [dict(nonce=nonce)], set())
            second = probe.measure(p, first, [dict(nonce=nonce)], set())
        self.assertNotIn("observed_cpus", first["usage"][nonce])
        self.assertEqual(second["usage"][nonce]["observed_cpus"], 0)
        for raw, expected_free, state in [(first, 2, "queued"), (second, 10, "starting")]:
            raw["cpu"] = dict(ncores=12, busy=2, busy_ema=2)
            s = probe.snapshot(self.db, self.home, p, raw)
            self.assertEqual(s["cpu"]["free"], expected_free)
            with patch.object(probe, "measure", return_value=raw), patch.object(daemon, "observe_run", return_value=(start, None, None)):
                daemon.tick(self.db, self.home)
            self.assertEqual(self.state("waiting"), state)
        stored = json.loads(self.db.execute("SELECT data FROM jobs WHERE id='tenant'").fetchone()[0])
        self.assertNotIn("started_at", stored)
        self.assertNotIn("observed_cpus", stored)

    def test_elastic_memory_legacy_job_releases_only_with_paired_live_sample(self):
        self.configure(mem_limit_mib=256)
        p = policy(self.home, self.settings)
        tenant = self.spec("tenant", cpu=True)
        tenant["res"].update(mem_mib=256, fixed_cpus=True)
        self.prepared([tenant])
        nonce, launch = self.db.execute("SELECT nonce,launch FROM runs WHERE job_id='tenant'").fetchone()
        self.assertEqual(json.loads(launch)["env"]["GPU_TURBO_MEM_MIB"], "256")
        start = time.time() - 60
        self.db.execute("UPDATE runs SET state='running',started_at=?", (start,))
        running, = store.jobs(self.db)
        running["state"] = "running"
        running["res"].pop("fixed_mem")
        store.save(self.db, running)
        waiting = self.spec("waiting", cpu=True)
        waiting["res"].update(mem_mib=128, fixed_mem=True)
        rpc.submit(self.db, [waiting], p, time.time())
        procs = {"42": dict(nonce=nonce, start="11", ticks=20, rss=1024)}
        with patch.object(probe, "processes", return_value=procs):
            first = probe.measure(p, {}, [dict(nonce=nonce)], set())
            second = probe.measure(p, first, [dict(nonce=nonce)], set())
        for raw, expected in [(first, "queued"), (second, "starting")]:
            raw["cpu"] = dict(ncores=8, busy=2, busy_ema=2)
            s = probe.snapshot(self.db, self.home, p, raw)
            rss = raw["usage"][nonce]["observed_rss_mib"]
            self.assertEqual(s["mem"]["managed_mib"], 256 if expected == "queued" else rss)
            with patch.object(probe, "measure", return_value=raw), patch.object(
                    daemon, "observe_run", return_value=(start, None, None)):
                daemon.tick(self.db, self.home)
            self.assertEqual(self.state("waiting"), expected)
        stored, = store.jobs(self.db, "WHERE id='tenant'")
        self.assertNotIn("observed_rss_mib", stored)
        self.assertEqual(stored["res"]["mem_mib"], 256)
        self.assertTrue(store.jobs(self.db, "WHERE id='waiting'")[0]["res"]["fixed_mem"])

    def test_large_memory_start_guard_survives_new_tick_then_expires(self):
        # A very high MemAvailable and tiny RSS must not immediately reopen
        # capacity for a second large start on the next accounting pass.
        specs = [self.spec(j, cpu=True) for j in ("first", "second", "tiny")]
        for s, size in zip(specs, [43008, 43008, 256]):
            s["res"].update(cpus=1, mem_mib=size)
        p = policy(self.home, self.settings)
        rpc.submit(self.db, specs, p, time.time())
        raw = probe.measure(p, {}, [], set())
        raw.update(cpu=dict(ncores=64, busy=1, busy_ema=1), mem=dict(total_mib=386582, available_mib=300000))
        with patch.object(probe, "measure", return_value=raw):
            daemon.tick(self.db, self.home)
        self.assertEqual([self.state(s["id"]) for s in specs], ["starting", "queued", "starting"])
        rows = self.db.execute("SELECT job_id,nonce FROM runs").fetchall()
        # The supervisor may take longer than the warm-up interval to start.
        # Let reconcile discover the real start instead of pre-setting it.
        for j in store.jobs(self.db, "WHERE state='starting'"):
            j["granted_at"] -= 60
            store.save(self.db, j)
        for row in rows:
            raw["usage"][row["nonce"]] = dict(observed_cpus=0, observed_rss_mib=1)
        start = time.time()
        with patch.object(probe, "measure", return_value=raw), patch.object(
                daemon, "observe_run", return_value=(start, None, None)):
            for age, state in [(5, "queued"), (30, "starting")]:
                raw["ts"] = start + age
                daemon.tick(self.db, self.home)
                self.assertEqual(self.state("first"), "running")
                self.assertEqual(self.state("second"), state)

    def test_fixed_memory_rpc_validation(self):
        p = policy(self.home, self.settings)
        spec = self.spec("test", cpu=True)
        for size, fixed in [(0, True), (-1, True), (1, "yes"), (1, 1), (None, False), (True, True)]:
            spec["res"].update(mem_mib=size, fixed_mem=fixed)
            with self.assertRaises(ValueError):
                rpc.normalize(spec, p, time.time())

    def test_b15_status_predicts_grant(self):
        self.gpus([0, 0])
        # Use the default GPU CPU preference. An explicit CPU requirement
        # would make the predicted winner depend on the host's current load.
        self.prepared([self.spec("tenant", reserve=True, cpus=None)])
        with acquire(self.home / "daemon.lock"):
            self.submit(self.spec("large", reserve=True, cpus=None), self.spec("later", reserve=True, cpus=None))
            stale = store.meta(self.db, "raw")
            stale["ts"] -= 10
            store.put(self.db, "raw", stale)
            s = self.call("status")
            self.assertGreater(s["ts"], stale["ts"] + 5)
        self.assertTrue(set("host ts boot_id version daemon_alive policy gpus cpu mem jobs profiles last_grant_at".split()) <= s.keys())
        card = s["gpus"][0]
        self.assertTrue(set("index uuid name total_mib used_mib free_mib util healthy allowed class external_mib "
                            "sched_free_mib drain_job external leases".split()) <= card.keys())
        self.assertTrue(set("job run project session name reserved_mib observed_mib peak_mib util exclusive "
                            "elastic granted_at".split()) <= card["leases"][0].keys())
        self.assertTrue(set("ncores busy_ema free".split()) <= s["cpu"].keys())
        self.assertTrue(set("total_mib available_mib free_mib".split()) <= s["mem"].keys())
        self.assertTrue(set("id prev state kind project session group name priority enqueued_at starving pinned "
                            "blocked_reason res gpus hosts profile skipped_since retry_gpu_uuid after tags "
                            "claim_ttl_s retries_oom".split()) <= s["jobs"][0].keys())
        predicted = kernel.schedule(s, s, s["policy"], time.time())["grants"]
        self.assertEqual(len(predicted), 1)
        self.start("daemon")
        winner = predicted[0]
        self.reaches(winner["job"], "granted")
        actual = next(l for l in store.leases(self.db) if l["job"] == winner["job"])
        self.assertEqual((actual["gpu_uuid"], actual["reserved_mib"]),
                         (winner["leases"][0]["gpu_uuid"], winner["leases"][0]["reserved_mib"]))
        self.assertEqual(len(store.leases(self.db)), 2)
        self.call("release", id=winner["job"])
        self.assertEqual(self.state(winner["job"]), "released")
        self.assertEqual(len(self.call("list", all=True)["jobs"]), 3)
        report = self.call("report")
        self.assertGreater(report["projects"]["p"]["gpu_hours"], 0)
        self.assertGreaterEqual(report["projects"]["p"]["reserved_mib"], 40960)
        self.assertTrue(report["host_day"])

    def test_arrival_on_destination(self):
        self.configure(reserve_empty=1, reserve_patience_s=60)
        spec = self.spec("next", reserve=True, cpus=None, prev="original", arrived_at=1, enqueued_at=1)
        before = time.time()
        status = self.prepared([spec])
        j = status["jobs"][0]
        self.assertEqual((j["state"], j["enqueued_at"]), ("queued", 1))
        self.assertGreaterEqual(j["arrived_at"], before)
        self.assertEqual(j["res"]["cpus"], min(8, status["cpu"]["ncores"]))
        for age, grants in [(59, []), (60, ["next"])]:
            result = kernel.schedule(status, status, status["policy"], j["arrived_at"] + age)
            self.assertEqual([g["job"] for g in result["grants"]], grants)

    def test_missing_card_at_run_exit(self):
        j = self.spec("victim", "echo CUDA_ERROR_OUT_OF_MEMORY; exit 1", cpus=None, retries_oom=1, run_ids=["r1", "r2"])
        status = self.prepared([j])
        saved = store.leases(self.db)
        self.launch_file(status, "victim")
        self.gpus([])
        store.put(self.db, "raw", {})
        with acquire(self.home / "daemon.lock"):
            missing = daemon.tick(self.db, self.home)
            self.assertEqual(store.leases(self.db), saved)
            card, = missing["gpus"]
            self.assertEqual((card["class"], card["leases"][0]["job"]), ("closed", "victim"))
            self.assertEqual(self.start("supervise", "r1").wait(timeout=5), 0)
            daemon.tick(self.db, self.home)
            self.assertEqual(self.state("victim"), "queued")
            self.assertFalse(store.leases(self.db))
            self.gpus([0])
            healthy = daemon.tick(self.db, self.home)
            self.assertEqual(healthy["jobs"][0]["run"], "r2")
            self.assertEqual(store.leases(self.db)[0]["reserved_mib"], 24064)

    def test_gpu_worker_without_run_marker_uses_existing_reservation(self):
        worker = "echo $$ > worker.pid; while [ ! -f finish ]; do sleep .05; done"
        engine = "sh -c %s & wait" % shlex.quote(worker)
        job = self.spec("train", "env -u GPU_TURBO_NONCE sh -c %s & wait" % shlex.quote(engine))
        job["res"]["vram_mib"] = 23040
        self.launch_file(self.prepared([job]), "train")
        self.start("supervise", "train-1")
        pidfile = self.home / "worker.pid"
        self.until(lambda: pidfile.exists() and pidfile.read_text().strip())
        pid = int(pidfile.read_text())
        self.assertIsNone(probe.nonce_of(pid))
        self.gpus([21668], apps="GPU-0, %d, 21644" % pid)
        with acquire(self.home / "daemon.lock"):
            card, = daemon.tick(self.db, self.home)["gpus"]
        lease, = card["leases"]
        self.assertEqual((lease["reserved_mib"], lease["observed_mib"]), (23040, 21644))
        self.assertEqual((card["class"], card["external_mib"], card["sched_free_mib"]), ("own", 24, 1000))
        nonce, = self.db.execute("SELECT nonce FROM runs").fetchone()
        self.assertNotIn(str(pid), probe.processes({nonce}, set(), set()))

    def test_gpu_ancestry_stops_at_ownership_boundaries(self):
        proc = self.home / "proc"
        proc.mkdir()

        def process(pid, parent, marker=None, started=None):
            path = proc / str(pid)
            path.mkdir()
            fields = ["0"] * 22
            fields[0], fields[1], fields[19] = "S", str(parent), str(pid if started is None else started)
            (path / "stat").write_text("%d (worker) %s" % (pid, " ".join(fields)))
            (path / "environ").write_bytes(b"" if marker is None else b"GPU_TURBO_NONCE=" + marker.encode() + b"\0")

        process(10, 1, "first")
        process(11, 10, "ended")
        process(12, 11)                 # Closest marker belongs to an old run.
        process(13, 10)
        process(14, 13)                 # A GTB service is in the parent chain.
        process(15, 10, started=5)      # The PID now refers to a newer parent.
        process(16, 1)                  # Unrelated process under the same account.
        process(17, 10, "second")
        process(18, 17)                 # Nearest active run wins.
        process(19, 10, "ended")        # Stale marker on the GPU process itself.
        process(20, 10)
        (proc / "20" / "environ").unlink()
        process(21, 20)                 # Cannot verify the intermediate process.
        gpu_pids = {12, 14, 15, 16, 18, 19, 21}
        with patch.object(probe, "PROC", proc):
            found = probe.processes({"first", "second"}, gpu_pids, excluded={13})
        owners = {pid: found[str(pid)]["gpu_nonce"] for pid in gpu_pids if "gpu_nonce" in found[str(pid)]}
        self.assertEqual(owners, {18: "second"})

    def test_run_cannot_start_daemon_and_services_exec_clean(self):
        node = shlex.join(NODE)
        cmd = "%s ensure 2> ensure.err; echo %s | %s rpc > reply; while [ ! -f finish ]; do sleep .05; done" % (
            node, shlex.quote(json.dumps(self.message("submit", jobs=[self.spec("nested")]))), node)
        spec = self.spec("managed", cmd)
        spec["variants"]["test"]["env"] = {"PYTHONPATH": str(Path(daemon.__file__).resolve().parents[2])}
        status = self.prepared([spec])
        self.launch_file(status, "managed")
        with patch.dict(os.environ, GPU_TURBO_NONCE="outer", GPU_TURBO_HOST="outer"):
            sup = self.start("supervise", "managed-1")
        reply = self.home / "reply"
        self.until(lambda: reply.exists() and reply.stat().st_size)
        self.assertEqual(read_json(reply)["error"]["code"], "daemon_not_running")
        self.assertIn("daemon not running", (self.home / "ensure.err").read_text())
        self.assertTrue((self.home / "wake").exists())
        lock = self.home / "daemon.lock"
        self.assertFalse(locked(lock))
        self.assertEqual([j["id"] for j in store.jobs(self.db)], ["managed"])
        env = Path("/proc/%d/environ" % sup.pid).read_bytes().split(b"\0")
        self.assertEqual({v.split(b"=")[0] for v in env if v.startswith(b"GPU_TURBO_")},
                         {b"GPU_TURBO_HOME", b"GPU_TURBO_NVIDIA_SMI"})
        with patch.dict(os.environ, GPU_TURBO_SESSION="outer"):
            self.call("hello")
        self.until(lambda: lock.read_text())
        pid = int(lock.read_text())
        self.assertIn(b"node\0daemon\0", Path("/proc/%d/cmdline" % pid).read_bytes())
        self.assertNotIn(b"GPU_TURBO_SESSION=", Path("/proc/%d/environ" % pid).read_bytes())
        rows = self.db.execute("SELECT * FROM runs").fetchall()
        supervisors = {}
        excluded = probe.service_pids(self.home, rows, supervisors)
        self.assertTrue({sup.pid, pid} <= excluded)
        self.assertEqual(supervisors, {rows[0]["nonce"]: sup.pid})
        with patch.object(probe, "nonce_of", side_effect=lambda p: "outer" if p in (sup.pid, pid) else None):
            self.assertFalse(probe.processes({"outer"}, set(), excluded))

    def test_busy_rpc_is_json(self):
        self.assertEqual(self.db.execute("PRAGMA busy_timeout").fetchone()[0], 30000)
        with acquire(self.home / "daemon.lock"), store.transaction(self.db, True):
            req = self.message("submit", jobs=[self.spec("a")])
            reply = subprocess.run(NODE + ["rpc"], input=json.dumps(req), capture_output=True,
                                   text=True, check=True, timeout=45)
            self.assertEqual(json.loads(reply.stdout)["error"]["code"], "busy")
        self.assertFalse(store.jobs(self.db))

    def test_dispatch_failure_is_local_to_run(self):
        bad = self.home / "bad-scratch"
        bad.touch()
        self.configure(scratch=str(bad))
        self.prepared([self.spec("bad")])
        self.configure(scratch=str(self.home / "scratch"))
        with acquire(self.home / "daemon.lock"):
            self.submit(self.spec("good", "echo ok > ran", cpu=True))
        self.start("daemon")
        self.reaches("good", "succeeded")
        self.assertEqual(self.state("bad"), "failed")
        self.assertIn(str(bad), self.call("info", id="bad")["runs"][0]["reason"])
        self.assertFalse(store.leases(self.db))
        self.assertEqual((self.home / "ran").read_text(), "ok\n")

    def test_fatal_traceback_in_daemon_log(self):
        (self.home / "policy.json").write_text("{")
        subprocess.run(NODE + ["ensure"], check=True)
        path = self.home / "daemon.log"
        self.until(lambda: "JSONDecodeError" in path.read_text())
        self.assertIn("Traceback (most recent call last)", path.read_text())
        self.assertFalse(locked(self.home / "daemon.lock"))

    def test_running_cancel_survives_dead_supervisor(self):
        status = self.prepared([self.spec("a", "echo ready > child; while [ ! -f finish ]; do sleep .05; done")])
        self.launch_file(status, "a")
        sup = self.start("supervise", "a-1")
        self.until(lambda: (self.home / "child").exists())
        daemon.tick(self.db, self.home)
        self.assertEqual(self.state("a"), "running")
        os.kill(sup.pid, signal.SIGSTOP)
        try:
            with acquire(self.home / "daemon.lock"):
                self.call("cancel", id="a")
        finally:
            sup.kill()
            sup.wait(timeout=5)
        self.start("daemon")
        self.reaches("a", "lost")
        self.assertFalse(store.leases(self.db))
        self.assertFalse((self.home / "finish").exists())

    def test_release_wins_over_completed_reserve_exec(self):
        self.prepared([self.spec("r", reserve=True)])
        with acquire(self.home / "daemon.lock"):
            self.call("exec", id="r", run_id="r1", command=":")
            status = daemon.tick(self.db, self.home)
            folder = self.launch_file(status, "r")
            self.assertEqual(self.start("supervise", "r1").wait(timeout=5), 0)
            self.assertIsNone(read_json(folder / "exit.json")["reason"])
            self.call("release", id="r")
            daemon.tick(self.db, self.home)
        self.assertEqual(self.state("r"), "released")
        self.assertFalse(store.leases(self.db))

    def test_starting_cancel_skips_command(self):
        self.prepared([self.spec("a", "echo ran > ran")])
        with acquire(self.home / "daemon.lock"):
            self.call("cancel", id="a")
        self.start("daemon")
        self.reaches("a", "cancelled")
        folder = self.home / "runs/a-1"
        self.assertEqual(read_json(folder / "exit.json")["reason"], "cancelled")
        self.assertFalse((folder / "started.json").exists())
        self.assertFalse((self.home / "ran").exists())

    def test_stale_grant_cannot_revive_cancelled_job(self):
        with acquire(self.home / "daemon.lock"):
            self.submit(self.spec("a"))
            stale = self.call("status")
            self.call("cancel", id="a")
            with store.transaction(self.db, True):
                daemon.grant(self.db, self.home, stale, time.time())
        self.assertEqual(self.state("a"), "cancelled")
        self.assertFalse(store.leases(self.db))
        self.assertFalse(self.db.execute("SELECT * FROM runs").fetchall())

    def test_m5_migrating_and_grant_race(self):
        p = policy(self.home, self.settings)
        with acquire(self.home / "daemon.lock"), ThreadPoolExecutor(1) as pool:
            for first in ("migration", "grant"):
                with self.subTest(first=first):
                    spec = self.spec(first)
                    spec["variants"]["other"] = dict(cwd="/other")
                    with store.transaction(self.db, True):
                        rpc.submit(self.db, [spec], p, time.time() - 61)
                    stale = self.call("status")
                    args = dict(id=first, to="other", successor=first + "-next")
                    opened, start, entered = (threading.Event() for _ in range(3))
                    def contend():
                        db = store.connect(self.home)
                        try:
                            db.set_trace_callback(lambda sql: entered.set() if sql == "BEGIN IMMEDIATE" else None)
                            opened.set()
                            self.assertTrue(start.wait(5))
                            with store.transaction(db, True):
                                if first == "grant":
                                    return rpc.mutate(db, self.home, "migrate_out", args, p, time.time())
                                daemon.grant(db, self.home, stale, time.time())
                        finally:
                            db.close()
                    contender = pool.submit(contend)
                    self.assertTrue(opened.wait(5))
                    with store.transaction(self.db, True):
                        start.set()
                        self.assertTrue(entered.wait(5))
                        self.assertFalse(contender.done())
                        if first == "migration":
                            result = rpc.mutate(self.db, self.home, "migrate_out", args, p, time.time())
                            self.assertEqual(result["job"]["state"], "migrating")
                        else:
                            daemon.grant(self.db, self.home, stale, time.time())
                    reply = contender.result()
                    if first == "migration":
                        current = self.call("status")
                        self.assertFalse(kernel.schedule(current, current, p, time.time())["grants"])
                        self.assertEqual(self.state(first), "migrating")
                        self.assertFalse(self.call("info", id=first)["runs"])
                        self.assertFalse(store.leases(self.db))
                    else:
                        self.assertIsNone(reply["job"])
                        self.assertEqual(self.state(first), "starting")
                        self.assertEqual(len(self.call("info", id=first)["runs"]), 1)

    def test_probe_transition_and_weekly_retention(self):
        now = time.time()
        for age in (8, 6):
            store.event(self.db, "test", "old-%d" % age, {}, {}, now - age * 86400)
        for bad in ([0], [0], [], [0]):
            self.gpus([0], bad=bad)
            daemon.tick(self.db, self.home)
        kinds = [r[0] for r in self.db.execute("SELECT kind FROM events ORDER BY id")]
        self.assertEqual(kinds, ["old-6", "host.probe_failed", "host.probe_failed"])
        store.event(self.db, "test", "late-old", {}, {}, now - 8 * 86400)
        daemon.tick(self.db, self.home)
        self.assertTrue(self.db.execute("SELECT id FROM events WHERE kind='late-old'").fetchone())
        store.put(self.db, "last_cleanup", now - 3600)
        daemon.tick(self.db, self.home)
        self.assertFalse(self.db.execute("SELECT id FROM events WHERE kind='late-old'").fetchone())

    def test_startup_waits_for_lock_probe(self):
        status = self.prepared([self.spec("a", "echo ran > ran")])
        folder = self.launch_file(status, "a")
        for file, args, ready in [(folder / "run.lock", ("supervise", "a-1"), folder / "started.json"),
                                  (self.home / "daemon.lock", ("daemon",), self.home / "wake")]:
            with self.subTest(args=args):
                with acquire(file, shared=True):
                    child = self.start(*args)
                    def waiting():
                        return child.poll() is not None or any(
                            os.path.realpath(fd) == str(file) for fd in Path("/proc/%d/fd" % child.pid).iterdir())
                    self.until(waiting)
                    self.assertIsNone(child.poll())
                self.until(ready.exists)
                if args == ("daemon",):
                    # An exiting supervisor can touch wake before this daemon acquires its lock.
                    self.until(lambda: file.read_text() == str(child.pid))

    def test_prestart_failures_stop_after_three_relaunches(self):
        status = self.prepared([self.spec("broken", "echo ran > ran")])
        folder = self.launch_file(status, "broken")
        (folder / "launch.json").write_text("{")
        subprocess.run(NODE + ["ensure"], check=True)
        self.reaches("broken", "failed")
        run, = self.call("info", id="broken")["runs"]
        self.assertEqual(run["dispatch_count"], 4)
        self.assertIn("3 relaunches", run["reason"])
        self.assertFalse(store.leases(self.db))
        self.assertFalse((self.home / "ran").exists())

    def test_tick_reads_one_snapshot_and_leaves_unchanged_queue(self):
        status = self.prepared([self.spec("a"), self.spec("waiting", tags=["absent"])])
        self.launch_file(status, "a")
        self.assertEqual(self.start("supervise", "a-1").wait(timeout=5), 0)
        self.db.execute("CREATE TEMP TRIGGER unchanged BEFORE UPDATE ON jobs WHEN OLD.id='waiting' "
                        "BEGIN SELECT RAISE(ABORT,'rewrote unchanged job'); END")
        with patch.object(probe, "snapshot", wraps=probe.snapshot) as snapshot:
            status = daemon.tick(self.db, self.home)
        self.assertEqual(snapshot.call_count, 1)
        self.assertEqual([j["id"] for j in status["jobs"]], ["waiting"])
        self.assertEqual(status["gpus"][0]["leases"], [])

    def test_run_files_expire_hourly(self):
        self.configure(log_retention_days=2)
        self.prepared([self.spec("live")])
        folder = self.home / "runs"
        folder.mkdir()
        now = time.time()
        for rid, age in [("old", 3), ("fresh", 1), ("live-1", None)]:
            (folder / rid).mkdir()
            (folder / rid / "launch.json").touch()
            log = self.home / (rid + ".log")
            log.touch()
            if age:
                self.db.execute("INSERT INTO runs(run_id,log,state,ended_at) VALUES (?,?,'succeeded',?)",
                                (rid, str(log), now - age * 86400))
            else:
                self.db.execute("UPDATE runs SET log=? WHERE run_id=?", (str(log), rid))
        daemon.tick(self.db, self.home)
        self.assertTrue((folder / "old").is_dir())
        store.put(self.db, "last_cleanup", now - 3600)
        daemon.tick(self.db, self.home)
        for rid in ("old", "fresh", "live-1"):
            self.assertEqual((folder / rid).exists(), rid != "old")
            self.assertEqual((self.home / (rid + ".log")).exists(), rid != "old")
        self.assertEqual(self.db.execute("SELECT count(*) FROM runs").fetchone()[0], 3)

    def test_blocked_numbers_refresh_after_thirty_seconds(self):
        self.gpus([8000])
        original = self.prepared([self.spec("waiting")])["jobs"][0]
        self.db.execute("CREATE TEMP TABLE writes(reason)")
        self.db.execute("CREATE TEMP TRIGGER changed AFTER UPDATE ON jobs BEGIN INSERT INTO writes VALUES(NEW.data); END")
        self.gpus([8500])
        second = daemon.tick(self.db, self.home)["jobs"][0]
        self.assertEqual(original["blocked_reason"], second["blocked_reason"])
        self.assertEqual(self.db.execute("SELECT count(*) FROM writes").fetchone()[0], 0)
        with patch.object(time, "time", return_value=original["blocked_reason_at"] + 31):
            third = daemon.tick(self.db, self.home)["jobs"][0]
        self.assertNotEqual(third["blocked_reason"], original["blocked_reason"])
        self.gpus([8500], bad=[0])
        self.assertIn("probe failed", daemon.tick(self.db, self.home)["jobs"][0]["blocked_reason"])

    def test_cleanup_error_leaves_tick_committed(self):
        log = self.home / "old.log"
        log.mkdir()  # unlink on a directory fails even when the tests run as root.
        folder = self.home / "runs" / "old"
        folder.mkdir(parents=True)
        self.db.execute("INSERT INTO runs(run_id,log,state,ended_at) VALUES ('old',?,'succeeded',0)", (str(log),))
        with patch.object(sys, "stderr", new_callable=io.StringIO) as errors:
            daemon.tick(self.db, self.home)
        self.assertIn(str(log), errors.getvalue())
        self.assertFalse(folder.exists())
        stamp = store.meta(self.db, "last_cleanup")
        self.assertGreater(stamp, 0)
        self.assertEqual(self.prepared([self.spec("next")])["jobs"][0]["state"], "starting")
        self.assertEqual(store.meta(self.db, "last_cleanup"), stamp)

    def test_idle_held_and_stable_reservation_reason(self):
        self.configure(reserve_empty=1, reserve_patience_s=600, tick_idle_s=15, tick_busy_s=2)
        status = self.prepared([self.spec("parent"), self.spec("child", after=["parent"])])
        jobs = {j["id"]: j for j in status["jobs"]}
        parent, child = jobs["parent"], jobs["child"]
        self.assertEqual((parent["state"], child["state"]), ("queued", "held"))
        self.assertIn("reserved", parent["blocked_reason"])
        again = daemon.tick(self.db, self.home)
        self.assertEqual(next(j["blocked_reason"] for j in again["jobs"] if j["id"] == "parent"),
                         parent["blocked_reason"])
        self.assertEqual(daemon.tick_interval(dict(status, jobs=[child])), 15)
        self.assertEqual(daemon.tick_interval(status), 2)
        self.assertFalse((self.home / "snapshot.json").exists())

    # ---- host MPS (node/mps.py) ----

    def mps_on(self, control=FAKE_MPS, **values):
        env = patch.dict(os.environ, GPU_TURBO_MPS_CONTROL=control)
        env.start()
        self.addCleanup(env.stop)
        self.configure(**dict(dict(mps=True, mps_mem_limit=True), **values))

    def mps_calls(self, op=None):
        path = self.home / "mps-calls.jsonl"
        calls = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        return [c for c in calls if op is None or c["op"] == op]

    def environment(self, name):
        return dict(line.split("=", 1) for line in (self.home / name).read_text().splitlines() if "=" in line)

    def test_mps_single_card_jobs_share_one_daemon(self):
        self.mps_on()
        jobs = [self.spec(jid, "env > %s.env" % jid) for jid in ("a", "b")]
        for j in jobs:
            j["res"]["vram_mib"] = 4096
        self.submit(*jobs)
        self.reaches("a", "succeeded")
        self.reaches("b", "succeeded")
        pipe = str(self.home / "mps" / "0" / "pipe")
        for jid in ("a", "b"):
            env = self.environment(jid + ".env")
            self.assertEqual((env["CUDA_VISIBLE_DEVICES"], env["GPU_TURBO_GPUS"], env["GPU_TURBO_MPS"]), ("GPU-0", "0", "1"))
            self.assertEqual(env["CUDA_MPS_PIPE_DIRECTORY"], pipe)
            self.assertEqual(env["CUDA_MPS_PINNED_DEVICE_MEM_LIMIT"], "0=%sM" % env["GPU_TURBO_VRAM_MIB"])
        start, = self.mps_calls("start")
        self.assertEqual((start["cvd"], start["pipe"]), ("GPU-0", pipe))
        # The control daemon execs the server from its PATH; Debian keeps the server in /usr/sbin.
        self.assertEqual(start["path"].split(":")[:1], [str(Path(FAKE_MPS).parent)])
        self.assertIn("/usr/sbin", start["path"].split(":"))

    def test_mps_skips_multi_card_exclusive_opt_out_and_disabled_hosts(self):
        self.gpus([0, 0])
        self.mps_on()
        multi = self.spec("multi", "env > multi.env", res=dict(gpus=[2, 2], vram_mib=4096, cpus=1))
        excl = self.spec("excl", "env > excl.env", res=dict(gpus=[1, 1], vram_mib=4096, cpus=1, exclusive=True))
        out = self.spec("out", "env > out.env", res=dict(gpus=[1, 1], vram_mib=4096, cpus=1, mps=False))
        free = self.spec("free", "env > free.env", res=dict(gpus=[1, 1], cpus=1))
        self.submit(multi, excl, out, free)
        for jid in ("multi", "excl", "out", "free"):
            self.reaches(jid, "succeeded")
        self.assertEqual(sorted(self.environment("multi.env")["CUDA_VISIBLE_DEVICES"].split(",")), ["0", "1"])
        for jid in ("multi", "excl", "out"):
            env = self.environment(jid + ".env")
            self.assertEqual(env["GPU_TURBO_MPS"], "0")
            self.assertNotIn("CUDA_MPS_PIPE_DIRECTORY", env)
        free = self.environment("free.env")
        self.assertEqual(free["GPU_TURBO_MPS"], "1")
        self.assertNotIn("CUDA_MPS_PINNED_DEVICE_MEM_LIMIT", free)  # no --vram, no hard cap
        self.configure(mps=False)
        self.submit(self.spec("off", "env > off.env", res=dict(gpus=[1, 1], vram_mib=4096, cpus=1)))
        self.reaches("off", "succeeded")
        self.assertEqual(self.environment("off.env")["GPU_TURBO_MPS"], "0")
        bad = self.call("submit", jobs=[self.spec("bad", res=dict(gpus=[1, 1], cpus=1, mps="no"))])["jobs"]
        self.assertEqual(bad[0]["status"], "rejected")

    def test_mps_unavailable_runs_job_without_it(self):
        self.mps_on(control=str(self.home / "missing-mps-control"))
        self.submit(self.spec("a", "env > a.env"))
        self.reaches("a", "succeeded")
        env = self.environment("a.env")
        self.assertEqual((env["CUDA_VISIBLE_DEVICES"], env["GPU_TURBO_MPS"]), ("0", "0"))
        self.assertFalse([k for k in env if k.startswith("CUDA_MPS_")])
        kind, data = self.db.execute("SELECT kind,data FROM events WHERE job='a' AND kind LIKE 'mps.%'").fetchone()
        self.assertEqual((kind, json.loads(data)["gpu_uuid"]), ("mps.unavailable", "GPU-0"))
        launch = json.loads(self.db.execute("SELECT launch FROM runs WHERE job_id='a'").fetchone()[0])
        self.assertNotIn("mps", launch)

    def test_mps_skipped_when_dev_shm_is_full_for_a_named_shm_driver(self):
        # 550 drivers keep each MPS server's region in /dev/shm: with it full the server dies at start and
        # clients fail with error 805. The run then goes without MPS; a running server or an anonymous-shm
        # driver needs no room there.
        self.mps_on()
        full = patch.dict(os.environ, GPU_TURBO_SHM_MIN_MIB=str(10 ** 12))
        full.start()
        self.addCleanup(full.stop)
        self.submit(self.spec("a", "env > a.env"))
        self.reaches("a", "succeeded")
        self.assertEqual(self.environment("a.env")["GPU_TURBO_MPS"], "0")
        data, = self.db.execute("SELECT data FROM events WHERE job='a' AND kind='mps.unavailable'").fetchone()
        self.assertIn("/dev/shm has", json.loads(data)["reason"])
        self.assertEqual(self.mps_calls("start"), [])
        log = self.home / "mps/0/log"
        log.mkdir(parents=True)
        (log / "server.log").write_text("[x Server 1] Created named shared memory region /cuda.shm.1\n"
                                        "[x Server 2] Created anonymous shared memory region mps.shm.0.2\n")
        self.submit(self.spec("b", "env > b.env"))
        self.reaches("b", "succeeded")
        self.assertEqual(self.environment("b.env")["GPU_TURBO_MPS"], "1")
        # A server already up serves new clients without a new region.
        (log / "server.log").write_text("[x Server 3] Created named shared memory region /cuda.shm.3\n")
        self.submit(self.spec("c", "env > c.env"))
        self.reaches("c", "succeeded")
        self.assertEqual(self.environment("c.env")["GPU_TURBO_MPS"], "1")
        self.assertEqual(len(self.mps_calls("start")), 1)

    def test_mps_daemon_is_adopted_after_restart_and_stopped_when_idle(self):
        self.mps_on()
        self.submit(self.spec("a", ":"))
        self.reaches("a", "succeeded")
        self.stop()
        self.submit(self.spec("b", ":"))
        self.reaches("b", "succeeded")
        self.assertEqual(len(self.mps_calls("start")), 1)  # the new daemon reused the running one
        self.stop()
        self.configure(mps_idle_stop_s=0.3)
        self.call("status")  # any request starts the daemon
        self.until(lambda: self.mps_calls("quit"))
        self.submit(self.spec("c", ":"))
        self.reaches("c", "succeeded")
        self.assertEqual(len(self.mps_calls("start")), 2)

    def test_mps_server_is_overhead_and_clients_stay_accounted(self):
        self.mps_on()
        self.submit(self.spec("a", "echo $$ > a.pid; while [ ! -f finish ]; do sleep .05; done"))
        self.reaches("a", "running")
        client = int(self.until(lambda: (self.home / "a.pid").exists() and (self.home / "a.pid").read_text().strip()))
        server = int((self.home / "mps" / "0" / "pipe" / "control.pid").read_text())
        # Real pmon credits MPS work to the server and shows "-" for its clients.
        self.gpus([530], util=[40], apps="GPU-0, %d, 30\nGPU-0, %d, 500" % (server, client),
                  pmon="    0 %d C 40 3 - - - - nvidia-cuda-mps\n    0 %d M+C - - - - - - bash" % (server, client))
        self.until(lambda: self.call("status")["gpus"][0]["mps"])
        card = self.call("status")["gpus"][0]
        self.assertEqual((card["external_mib"], card["external"]), (0, []))
        lease, = card["leases"]
        self.assertEqual((lease["mps"], lease["observed_mib"], lease["util"]), (True, 500, 40))
        # `status` probes again itself when the daemon's sample is older than 5 s; that probe must know MPS too.
        self.configure(tick_busy_s=60, tick_idle_s=60)
        time.sleep(0.6)
        with store.transaction(self.db, True):
            store.put(self.db, "raw", dict(store.meta(self.db, "raw", {}), ts=0))
        card = self.call("status")["gpus"][0]
        self.assertEqual((card["mps"], card["external_mib"], card["external"]), (True, 0, []))

    def mps_clients(self):
        """A job with three fake MPS clients: `plain` dies from SIGTERM, `caught` exits from its own
        SIGTERM handler, `ignored` ignores SIGTERM and needs SIGKILL."""
        py = shlex.quote(sys.executable)
        catch = ("import os,signal,sys,time; signal.signal(signal.SIGTERM, lambda *a: sys.exit(0)); "
                 "open('caught','w').write(str(os.getpid())); time.sleep(120)")
        ignore = ("import os,signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                  "open('ignored','w').write(str(os.getpid())); time.sleep(120)")
        return "\n".join(["export FAKE_MPS_CLIENT=1", "sleep 120 & echo $! > plain",
                          "%s -c %s &" % (py, shlex.quote(catch)), "%s -c %s &" % (py, shlex.quote(ignore)),
                          "unset FAKE_MPS_CLIENT", "while [ ! -f finish ]; do sleep .05; done"])

    def client_pids(self, *names):
        self.until(lambda: all((self.home / f).exists() and (self.home / f).read_text().strip() for f in names))
        return [int((self.home / f).read_text()) for f in names]

    def decoy_client(self):
        """An MPS client of another run on the same card."""
        env = dict(os.environ, FAKE_MPS_CLIENT="1", CUDA_MPS_PIPE_DIRECTORY=str(self.home / "mps/0/pipe"))
        decoy = subprocess.Popen(["sleep", "120"], env=env)
        self.children.append(decoy)
        self.addCleanup(lambda: decoy.terminate() if decoy.poll() is None else None)
        return decoy

    def test_mps_cancel_ends_gpu_work_before_the_signal_that_kills(self):
        # Killing an MPS client with GPU work in flight can fault the server and end every client on the
        # card; terminate_client first ends the work safely. Clients of other runs are left alone.
        self.mps_on(term_grace_s=2)
        self.submit(self.spec("a", self.mps_clients()))
        plain, caught, ignored = self.client_pids("plain", "caught", "ignored")
        decoy = self.decoy_client()
        self.call("cancel", id="a")
        self.reaches("a", "cancelled")
        records = read_json(self.home / "runs/a-1/terminate.json")
        # plain: before SIGTERM. caught: never, its handler exits normally. ignored: before SIGKILL.
        self.assertEqual([(r["signal"], r["terminated"]) for r in records if r["terminated"]],
                         [(signal.SIGTERM, [plain]), (signal.SIGKILL, [ignored])])
        self.assertEqual(sorted(c["client"] for c in self.mps_calls("terminate")), sorted([plain, ignored]))
        self.assertTrue(all(not r["failed"] and "error" not in r for r in records))
        self.assertTrue(all(not Path("/proc", str(pid)).exists() for pid in (plain, caught, ignored)))
        self.assertIsNone(decoy.poll())

    def test_mps_orphan_cancel_ends_gpu_work_first(self):
        self.mps_on()
        cmd = "export FAKE_MPS_CLIENT=1; sleep 120 & echo $! > plain; unset FAKE_MPS_CLIENT; " \
              "trap '' TERM; while [ ! -f finish ]; do sleep .05; done"
        self.submit(self.spec("a", cmd))
        plain, = self.client_pids("plain")
        decoy = self.decoy_client()
        os.kill(read_json(self.home / "runs/a-1/started.json")["pid"], signal.SIGKILL)
        self.reaches("a", "orphaned")
        self.call("cancel", id="a")
        self.reaches("a", "lost")
        records = read_json(self.home / "runs/a-1/terminate.json")
        self.assertEqual([(r["signal"], r["terminated"]) for r in records if r["terminated"]],
                         [(signal.SIGTERM, [plain])])
        self.assertEqual([c["client"] for c in self.mps_calls("terminate")], [plain])
        self.assertFalse(Path("/proc", str(plain)).exists())
        self.assertIsNone(decoy.poll())

    def test_mps_terminate_records_failures_and_never_raises(self):
        from gpu_turbo.node import mps
        with patch.dict(os.environ, GPU_TURBO_MPS_CONTROL="/nonexistent/control"):
            record = mps.terminate(dict(CUDA_MPS_PIPE_DIRECTORY=str(self.home)), {1}, signal.SIGTERM)
        self.assertEqual((record["terminated"], record["checked"]), ([], 1))
        self.assertIn("error", record)
        self.assertEqual(mps.numbers("Server 99 not found\n12\n 34 \n"), [12, 34])
        self.assertTrue(mps.dies_from(os.getpid(), signal.SIGKILL))
        self.assertFalse(mps.dies_from(2 ** 22 + 7, signal.SIGTERM))  # no such process

    def test_mps_fields_at_defaults_keep_the_old_policy_hash(self):
        p = policy(self.home, dict(mem_limit_mib=1024, reserve_empty=2))
        old = {k: v for k, v in p.items() if k not in ("mps", "mps_idle_stop_s", "mps_mem_limit", "mps_dir")}
        digest = hashlib.sha256(json.dumps(old, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self.assertEqual(policy_hash(p), digest)
        self.assertEqual((p["mps"], p["mps_mem_limit"]), (True, False))  # MPS on by default, no hard cap
        for changed in (dict(mps=False), dict(mps_mem_limit=True)):
            self.assertNotEqual(policy_hash(policy(self.home, dict(mem_limit_mib=1024, reserve_empty=2, **changed))), digest)

    def test_local_card_cap_stays_out_of_policy(self):
        self.gpus([0, 0, 0])
        before = self.call("hello")["policy_hash"]
        atomic(self.home / "local.json", dict(gpu_cap=0, gpu_cap_prefer=[]))
        self.assertEqual(self.call("hello")["policy_hash"], before)
        self.assertEqual(store.effective(self.db, self.home)["gpu_cap"], 0)
        changed = self.call("set_policy", policy=dict(self.settings, reserve_empty=1))
        self.until(lambda: read_json(self.home / "policy.json").get("reserve_empty") == 1)
        self.assertEqual(self.call("hello")["policy_hash"], changed["policy_hash"])
        self.assertFalse({"gpu_cap", "gpu_cap_prefer", "local_error"} & set(read_json(self.home / "policy.json")))
        self.assertEqual(store.effective(self.db, self.home)["gpu_cap"], 0)
        cards = self.call("status")["gpus"]
        self.assertEqual([(c["allowed"], c["class"], c["capped"]) for c in cards], [(False, "closed", True)] * 3)
        for bad in ("oops", dict(gpu_cap=-1), dict(gpu_cap=2, gpu_cap_prefer="0"), dict(gpu_cap=1, extra=1)):
            atomic(self.home / "local.json", bad)
            p = store.effective(self.db, self.home)
            self.assertEqual(p["gpu_cap"], 0)  # a broken file must not lift the cap
            self.assertIn("local_error", p)
            self.assertEqual(policy_hash(p), changed["policy_hash"])

    def test_local_extra_cards_state_and_validation(self):
        self.gpus([0, 0, 0, 0])
        before = self.call("hello")["policy_hash"]
        extra = dict(keep_empty=[1, 2], empty_s=1)
        atomic(self.home / "local.json", dict(gpu_cap=1, gpu_cap_extra=extra))
        self.until(lambda: self.call("status")["policy"].get("gpu_cap_state", {}).get("max") == 3)
        p = self.call("status")["policy"]
        self.assertEqual(p["gpu_cap_extra"], dict(keep_empty=[1, 2], empty_s=1, cpu_max=0.85))
        self.assertEqual(self.call("hello")["policy_hash"], before)
        self.assertFalse({"gpu_cap_extra", "gpu_cap_state"} & set(read_json(self.home / "policy.json")))
        self.until(lambda: store.meta(self.db, "gpu_cap_days") is not None)
        day, = store.meta(self.db, "gpu_cap_days").values()
        self.assertEqual(set(day), {"seconds", "none_empty", "extra", "shared", "opened", "drained"})
        for bad in (dict(gpu_cap_extra=extra), dict(gpu_cap=1, gpu_cap_extra=[1]), dict(gpu_cap=1, gpu_cap_extra={}),
                    dict(gpu_cap=1, gpu_cap_extra=dict(keep_empty=[2, 1])),
                    dict(gpu_cap=1, gpu_cap_extra=dict(extra, cpu_max=85)),
                    dict(gpu_cap=1, gpu_cap_extra=dict(extra, job_s=7200))):
            atomic(self.home / "local.json", bad)
            p = store.effective(self.db, self.home)
            self.assertEqual((p["gpu_cap"], p["local_error"]), (0, "invalid gpu_cap_extra"))
            self.assertNotIn("gpu_cap_extra", p)
        # Without the extra fields the plain cap works as before and the old state is ignored.
        atomic(self.home / "local.json", dict(gpu_cap=1))
        self.assertNotIn("gpu_cap_state", store.effective(self.db, self.home))

    def test_local_extra_card_opens_for_a_job_without_a_time_limit(self):
        self.gpus([0, 0, 0])
        atomic(self.home / "local.json", dict(gpu_cap=1, gpu_cap_extra=dict(keep_empty=[1], empty_s=1, cpu_max=1)))
        self.submit(*[self.spec(jid, "sleep 60") for jid in ("one", "two", "three")])
        self.until(lambda: [self.state(jid) for jid in ("one", "two", "three")].count("running") == 2)
        state = self.call("status")["policy"]["gpu_cap_state"]
        self.assertEqual((state["leased"], state["max"]), (2, 2))
        waiting, = [jid for jid in ("one", "two", "three") if self.state(jid) == "queued"]
        self.until(lambda: "2-card cap reached" in (
            store.jobs(self.db, "WHERE id=?", (waiting,))[0]["blocked_reason"] or ""))
        self.until(lambda: list(store.meta(self.db, "gpu_cap_days").values())[0]["opened"] == 1)

    def test_local_share_settings_and_state(self):
        self.gpus([4096, 4096])
        before = self.call("hello")["policy_hash"]
        local = dict(gpu_cap=1, gpu_cap_share=dict(steady_s=1), gpu_cap_extra=dict(keep_empty=[0], empty_s=1))
        atomic(self.home / "local.json", local)
        self.submit(self.spec("beside", "sleep 60", res=dict(gpus=[1, 1], vram_mib=1024, cpus=1)),
                    self.spec("large", "sleep 60"))
        self.reaches("beside", "running")
        p = self.call("status")["policy"]
        self.assertEqual(p["gpu_cap_share"], dict(ours=0.2, others=0.6, steady_s=1))
        self.assertEqual(len(p["gpu_share_state"]["steady"]), 2)
        self.assertEqual(self.call("hello")["policy_hash"], before)
        self.assertFalse({"gpu_cap_share", "gpu_share_state"} & set(read_json(self.home / "policy.json")))
        self.assertEqual(self.state("large"), "queued")
        self.until(lambda: "beside others gtb holds up to" in (
            store.jobs(self.db, "WHERE id=?", ("large",))[0]["blocked_reason"] or ""))
        total = self.call("status")["gpus"][0]["total_mib"]
        self.assertLessEqual(max(c["sched_free_mib"] for c in self.call("status")["gpus"] if c["class"] == "ext"),
                             0.2 * total - 1024)
        for bad in (dict(gpu_cap_share={}), dict(gpu_cap=1, gpu_cap_share=[1]),
                    dict(gpu_cap=1, gpu_cap_share=dict(ours=20)), dict(gpu_cap=1, gpu_cap_share=dict(others=0)),
                    dict(gpu_cap=1, gpu_cap_share=dict(steady_s="1")), dict(gpu_cap=1, gpu_cap_share=dict(more=1))):
            atomic(self.home / "local.json", bad)
            p = store.effective(self.db, self.home)
            self.assertEqual((p["gpu_cap"], p["local_error"]), (0, "invalid gpu_cap_share"))
            self.assertNotIn("gpu_cap_share", p)

    def test_local_gpus_allowed_replaces_the_pushed_card_set(self):
        self.gpus([0, 0, 0])
        first = self.call("set_policy", policy=dict(self.settings, gpus_allowed=[0]))
        self.until(lambda: read_json(self.home / "policy.json").get("gpus_allowed") == [0])
        self.assertEqual([c["allowed"] for c in self.call("status")["gpus"]], [True, False, False])
        atomic(self.home / "local.json", dict(gpus_allowed=None, gpu_cap=2))
        self.assertEqual(self.call("hello")["policy_hash"], first["policy_hash"])
        p = store.effective(self.db, self.home)
        self.assertEqual((p["gpus_allowed"], p["pushed_gpus_allowed"], p["gpu_cap"]), (None, [0], 2))
        self.assertEqual([c["allowed"] for c in self.call("status")["gpus"]], [True, True, True])
        # A later push replaces only the pushed set; the local one still decides.
        again = self.call("set_policy", policy=dict(self.settings, gpus_allowed=[1], reserve_empty=1))
        self.until(lambda: read_json(self.home / "policy.json").get("gpus_allowed") == [1])
        self.assertNotIn("pushed_gpus_allowed", read_json(self.home / "policy.json"))
        self.assertEqual(self.call("hello")["policy_hash"], again["policy_hash"])
        self.assertEqual([c["allowed"] for c in self.call("status")["gpus"]], [True, True, True])
        atomic(self.home / "local.json", dict(gpus_allowed=[2]))
        self.assertEqual([c["allowed"] for c in self.call("status")["gpus"]], [False, False, True])
        atomic(self.home / "local.json", dict(gpus_allowed="all"))
        p = store.effective(self.db, self.home)
        self.assertEqual((p["gpu_cap"], p["gpus_allowed"]), (0, [1]))
        self.assertEqual(policy_hash(p), again["policy_hash"])

    def test_mem_limit_policy_field(self):
        self.assertIsNone(policy(self.home, {})["mem_limit_mib"])
        self.assertEqual(policy(self.home, dict(mem_limit_mib=358400))["mem_limit_mib"], 358400)
        for bad in (0, -1, "1G"):
            with self.assertRaises(ValueError):
                policy(self.home, dict(mem_limit_mib=bad))

    def test_mps_policy_fields(self):
        p = policy(self.home, dict(mps=True, mps_idle_stop_s=30, mps_mem_limit=False, mps_dir="/run/x"))
        self.assertEqual((p["mps"], p["mps_idle_stop_s"], p["mps_mem_limit"], p["mps_dir"]), (True, 30, False, "/run/x"))
        self.assertIsNone(policy(self.home, dict(mps_dir=None))["mps_dir"])
        for bad in (dict(mps="yes"), dict(mps_dir="relative"), dict(mps_idle_stop_s=-1), dict(mps_mem_limit=1)):
            with self.assertRaises(ValueError):
                policy(self.home, bad)
