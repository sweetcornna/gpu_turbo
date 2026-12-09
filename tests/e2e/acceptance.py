import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import time
import unittest
import uuid

from gpu_turbo.controller import local
from gpu_turbo.controller.client import Client
from gpu_turbo.controller.transport import SSH, probe
from gpu_turbo.node.common import atomic

GTB = str(Path(__file__).resolve().parents[2] / "plugins/gpu-turbo/bin/gtb")
HOG = Path(__file__).with_name("vram_hog.py")
HOSTS = ("4090x2", "v100x4")


def ssh(h, cmd, data=None):
    return subprocess.run(SSH + [h, cmd], input=data, capture_output=True, check=True).stdout.decode().strip()


def used(h):
    return [int(s) for s in ssh(h, "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits").splitlines()]


def stop_external(h, pid, directory):
    script = """import os, signal, sys
pid = int(sys.argv[1])
try:
    fd = os.pidfd_open(pid)
    if os.readlink('/proc/%d/cwd' % pid) == sys.argv[2]:
        signal.pidfd_send_signal(fd, signal.SIGTERM)
except (ProcessLookupError, FileNotFoundError):
    pass"""
    ssh(h, shlex.join(["python3", "-c", script, str(pid), directory]))


def collect_run_files(client, h, project, folder):
    jobs = client.read(h, "list", all=True, project=project)["jobs"]
    runs = [r for j in jobs for r in client.read(h, "info", id=j["id"])["runs"]]
    # Keep the official SQLite ledger for report; remove only this project's completed run files.
    script = """import json, shutil, sys
from pathlib import Path
folder = Path(sys.argv[1])
for rid, log in json.load(sys.stdin):
    for src, dst in [(Path(log), folder/(rid+'.log')), (Path.home()/'.local/state/gpu-turbo/runs'/rid, folder/rid)]:
        if src.exists() and not folder in src.parents:
            shutil.move(str(src), str(dst))
"""
    ssh(h, shlex.join(["python3", "-c", script, folder]),
        json.dumps([(r["run_id"], r["log"]) for r in runs]).encode())


class Fleet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.local_home = local.paths()[1]
        if "GPU_TURBO_CTL_HOME" not in os.environ:
            raise RuntimeError("set GPU_TURBO_CTL_HOME to a temporary test directory")
        cls.local_home.mkdir(parents=True, exist_ok=True)
        cls.folder = Path(tempfile.mkdtemp(dir=str(cls.local_home)))
        cls.project = "m3-" + uuid.uuid4().hex[:10]
        cls.remote = {}
        cls.external = {}
        cls.baseline = {h: used(h) for h in HOSTS}
        config = local.default_fleet()
        cls.defaults = dict(config, hosts={h: config["hosts"][h] for h in HOSTS})
        cls.allowed = {}
        cls.outside_cards = {h: set() for h in HOSTS}
        for h in HOSTS:
            uuids = ssh(h, "nvidia-smi --query-gpu=uuid --format=csv,noheader").splitlines()
            busy = ssh(h, "nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader").splitlines()
            threshold = local.overrides(cls.defaults, h)["clean_threshold_mib"]
            cls.allowed[h] = [i for i, mib in enumerate(cls.baseline[h]) if mib < threshold and uuids[i] not in busy]
        cls.config = dict(cls.defaults, hosts={h: dict(cfg, gpus_allowed=cls.allowed[h], squeeze_foreign=False)
                                               for h, cfg in cls.defaults["hosts"].items()})
        atomic(local.paths()[0], cls.config)
        cls.client = Client()
        cls.addClassCleanup(atomic, local.paths()[0], cls.defaults)
        (cls.folder / "hog.py").write_bytes(HOG.read_bytes())
        for h in HOSTS:
            cls.remote[h] = ssh(h, "mktemp -d /dev/shm/gt-test-XXXXXXXX")
            cls.addClassCleanup(ssh, h, "rm -r -- " + shlex.quote(cls.remote[h]))
            cls.addClassCleanup(Client(cls.defaults).push_policy, h)
            cls.addClassCleanup(cls.cleanup_host, h)
        (cls.folder / ".gpu-turbo.json").write_text(json.dumps(dict(project=cls.project,
            hosts={h: dict(cwd=d) for h, d in cls.remote.items()})))
        print("project", cls.project, "baseline", cls.baseline, "allowed", cls.allowed, flush=True)

    @classmethod
    def cleanup_host(cls, h):
        path = cls.remote[h]
        if h in cls.external:
            stop_external(h, cls.external.pop(h), path)
        if cls.client.meta(h)["version"]:
            rows = cls.client.read(h, "list", project=cls.project)["jobs"]
            for j in rows:
                cls.client.write(h, "cancel", id=j["id"])
            for j in rows:
                cls.client.read(h, "wait", id=j["id"], states=["cancelled", "released", "expired",
                                "succeeded", "timeout", "failed", "oom", "lost"], timeout_s=50)
            assert not cls.client.read(h, "list", project=cls.project)["jobs"]
            collect_run_files(cls.client, h, cls.project, path)
        print("cleanup", h, "GPU", used(h), path, flush=True)

    def setUp(self):
        self.env = dict(os.environ, GPU_TURBO_SESSION=self.project + "-" + self._testMethodName)

    def tearDown(self):
        for h in HOSTS:
            rows = self.client.read(h, "list", session=self.env["GPU_TURBO_SESSION"])["jobs"]
            for j in rows:
                self.client.write(h, "cancel", id=j["id"])
            for j in rows:
                self.client.read(h, "wait", id=j["id"], states=["cancelled", "succeeded", "expired"], timeout_s=50)

    def cli(self, *args, code=0, text=False):
        cmd = [GTB] + ([] if text else ["--json"]) + list(args)
        p = subprocess.run(cmd, cwd=self.folder, env=self.env, capture_output=True, text=True)
        self.assertEqual(p.returncode, code, (cmd, p.stdout, p.stderr))
        return p.stdout.strip() if text else json.loads(p.stdout)

    def require_cards(self, h, count):
        if len(self.allowed[h]) < count:
            self.skipTest("%s needs %d clean GPUs, found %d %s" % (h, count, len(self.allowed[h]), self.allowed[h]))

    def memory_restored(self, h, indices):
        current = used(h)
        return all(current[i] == self.baseline[h][i] for i in indices)

    def submit(self, h, name, *args, cmd):
        return self.cli("submit", "-H", h, "--name", name, "--cpus", "1", *args, "--", cmd)["jobs"][0]["id"]

    def eventually(self, fn, desc):
        end = time.monotonic() + 110
        while True:
            found = fn()
            if found:
                return found
            self.assertLess(time.monotonic(), end, desc)
            time.sleep(.5)

    def snap(self, h):
        return self.client.status(h)

    def active(self, h, jid, state):
        return next((j for j in self.snap(h)["jobs"] if j["id"] == jid and j["state"] == state), None)

    def terminal(self, h, jid, state="succeeded"):
        r = self.client.read(h, "wait", id=jid, states=[state], timeout_s=50)
        self.assertEqual(r["job"]["state"], state, r)
        return r["job"]

    def test_e01_deploy(self):
        self.cli("fleet", "deploy", *HOSTS)
        doctor = self.cli("fleet", "doctor", *HOSTS)["hosts"]
        self.assertTrue(all(doctor[h]["ok"] for h in HOSTS), doctor)
        again = self.cli("fleet", "deploy", *HOSTS)["hosts"]
        self.assertTrue(all(not r["uploaded"] and not r["policy_changed"] for r in again.values()))
        print("doctor", doctor, "redeploy", again, flush=True)
        fast = dict(self.config, defaults=dict(self.config["defaults"], tick_busy_s=.4, tick_idle_s=.8,
                    settle_min_s=3, settle_window_s=3, claim_ttl_s=24))
        fast["hosts"] = {h: dict(cfg, log_dir=self.remote[h] + "/logs", scratch=self.remote[h] + "/scratch")
                         for h, cfg in self.config["hosts"].items()}
        self.cli("sync", *HOSTS)
        atomic(local.paths()[0], fast)
        self.client.config = fast
        for h in HOSTS:
            self.client.push_policy(h)

    def test_e02_queue(self):
        h = HOSTS[0]
        self.require_cards(h, 2)
        r = self.cli("submit", "-H", h, "--vram", "14G", "--array", "1-3", "--", "python3 hog.py 14336 18")
        ids = {j["id"] for j in r["jobs"]}

        samples = []

        def sample(s):
            samples.append([g["used_mib"] for g in s["gpus"]])
            for g in s["gpus"]:
                self.assertLessEqual(g["used_mib"], g["total_mib"])

        def queued():
            s = self.snap(h)
            sample(s)
            live = [g for g in s["gpus"] if g["index"] in self.allowed[h] and g["used_mib"] >= 14336]
            waiting = [j for j in s["jobs"] if j["id"] in ids and j["blocked_reason"]]
            if len(live) == 2 and len(waiting) == 1:
                return waiting[0]
        third = self.eventually(queued, "two distinct GPUs and a blocked third job")
        def finished():
            s = self.snap(h)
            sample(s)
            return all(j["id"] != third["id"] for j in s["jobs"])
        self.eventually(finished, "third job finishes")
        self.terminal(h, third["id"])
        info = {jid: self.client.read(h, "info", id=jid) for jid in ids}
        starts = sorted((v["runs"][0]["started_at"], k) for k, v in info.items())
        self.assertEqual(starts[-1][1], third["id"])
        self.assertGreaterEqual(starts[-1][0], min(info[k]["runs"][0]["ended_at"] for _, k in starts[:2]))
        print("E2", third["blocked_reason"], "starts", starts, "samples", len(samples), "peaks",
              list(map(max, zip(*samples))), flush=True)

    def test_e03_elastic(self):
        h = HOSTS[1]
        self.require_cards(h, 1)
        guards = []
        count = len(self.allowed[h]) - 1
        if count:
            guards = self.cli("submit", "-H", h, "--array", "1-%d" % count, "--cpus", "1", "--exclusive",
                              "--", "python3 hog.py 64 160")["jobs"]
            ids = {j["id"] for j in guards}
            self.eventually(lambda: sum(l["job"] in ids for g in self.snap(h)["gpus"]
                                        for l in g["leases"]) == count, "exclusive guards")
        j = self.submit(h, self.project + "-elastic", cmd="python3 hog.py 6144 30")
        def lease():
            return next((l for c in self.snap(h)["gpus"] for l in c["leases"] if l["job"] == j), {})
        first = self.eventually(lease, "whole card")
        self.assertGreater(first["reserved_mib"], 30000)
        def shrunk():
            l = lease()
            return l if l.get("shrunk") else None
        small = self.eventually(shrunk, "shrunk after measured peak")
        self.assertGreaterEqual(small["peak_mib"], 6144)
        self.assertEqual(small["reserved_mib"], small["peak_mib"] + 512)
        second = self.submit(h, "shared", "--vram", "8G", cmd="python3 hog.py 8192 9")
        card = self.eventually(lambda: next((c for c in self.snap(h)["gpus"] if
            {j, second} <= {l["job"] for l in c["leases"] if l["observed_mib"] > 6000}), None), "shared GPU")
        self.terminal(h, j)
        repeat = self.submit(h, self.project + "-elastic", cmd="python3 hog.py 128 3")
        self.terminal(h, repeat)
        allocation = self.client.read(h, "info", id=repeat)["leases"][0]
        granted, = self.client.read(h, "events", job=repeat, kind="job.granted")["events"]
        estimated, = granted["data"]["reserved_mib"]
        self.assertEqual(estimated, (small["peak_mib"] * 115 + 99) // 100 + 512)
        self.assertTrue(allocation["elastic"])
        if guards:
            self.cli("cancel", *[j["id"] for j in guards])
        for v in guards:
            self.terminal(h, v["id"], "cancelled")
        print("E3 whole/peak/shrunk/estimated", first["reserved_mib"], small["peak_mib"], small["reserved_mib"],
              estimated, "shared GPU", card["index"], flush=True)

    def test_e04_range(self):
        h = HOSTS[1]
        self.require_cards(h, 3)
        guard = self.submit(h, "exclusive", "--exclusive", cmd="python3 hog.py 64 45")
        taken = self.eventually(lambda: self.active(h, guard, "running"), "guard")
        result = self.cli("run", "-H", h, "--gpus", "1-4", "--", "python3 hog.py 64 2")
        self.assertIn("count=%d" % (len(self.allowed[h]) - 1), result["log"])
        visible = result["log"].split("visible=")[1].split()[0]
        self.assertEqual(set(map(int, visible.split(","))), set(self.allowed[h]) - set(taken["gpus"]))
        self.cli("cancel", guard)
        self.terminal(h, guard, "cancelled")
        print("E4", result["log"].strip(), flush=True)

    def test_e05_wait(self):
        h = HOSTS[0]
        self.require_cards(h, 1)
        # Only this job can free a slot in the project's single-host profile.
        self.folder = self.folder / "wake"
        self.folder.mkdir()
        (self.folder / ".gpu-turbo.json").write_text(json.dumps(dict(
            project=self.project, hosts={h: dict(cwd=self.remote[h])})))
        # Leave room for an unattributed CUDA context and foreign headroom, but less than a 4 GiB slot.
        j = self.submit(h, "session-wait", "--vram", "20G", "--gpus", str(len(self.allowed[h])),
                        cmd="python3 hog.py 64 12")
        # The waiter starts before its first snapshot containing this job.
        cache = local.cache()
        cache["hosts"].pop(h, None)
        local.save_cache(dict(cache, ts=time.time()))
        before = time.time()
        remote_now = float(ssh(h, "date +%s.%N"))
        after = time.time()
        offset = remote_now - (before + after) / 2
        msg = self.cli("wait", "--timeout", "90s", text=True)
        returned = time.time()
        self.assertTrue(msg.startswith("gtb:"))
        self.assertIn("FINISHED " + j, msg)
        self.assertIn("IDLE for project " + self.project, msg)
        events = self.cli("events")["events"]
        self.assertIn(("job.finished", j), [(e["kind"], e.get("job")) for e in events])
        self.assertIn("capacity.idle", [e["kind"] for e in events])
        end = self.client.read(h, "info", id=j)["runs"][-1]["ended_at"]
        again = time.monotonic()
        self.assertEqual(self.cli("wait", "--timeout", "5s", code=124, text=True),
                         "gtb: no events (timed out) — restart: gtb wait")
        self.assertGreaterEqual(time.monotonic() - again, 5)
        print("E5 run exit to waiter return %.3fs (clock uncertainty +/-%.3fs)" %
              (returned + offset - end, (after - before) / 2), msg.splitlines()[0], flush=True)

    def test_e06_reservation(self):
        h = HOSTS[0]
        self.require_cards(h, 1)
        def grant():
            jid = self.cli("reserve", "--vram", "8G", "-H", h)["jobs"][0]["id"]
            events = self.cli("wait", "--timeout", "45s")["events"]
            self.assertIn(("job.granted", jid), [(e["kind"], e.get("job")) for e in events])
            return jid
        jid = grant()
        run = self.cli("exec", jid, "--", "python3 hog.py 512 3")["run_id"]
        self.eventually(lambda: any(r["run_id"] == run and r["state"] == "succeeded"
            for r in self.client.read(h, "info", id=jid)["runs"]), "reservation exec exits")
        failed = self.cli("exec", jid, "--", "echo reserve-output; exit 17", code=17)
        self.assertEqual((failed["log"].strip(), failed["exit_code"]), ("reserve-output", 17))
        detached = self.cli("exec", jid, "--detach", "--", "sleep 2; echo detached", text=True)
        self.assertRegex(detached.splitlines()[0], r"^r-[a-z0-9]{10} accepted$")
        self.eventually(lambda: self.job_at(h, jid)["state"] == "granted", "detached command finishes")
        self.cli("release", jid)
        self.assertTrue(all(l["released_at"] for l in self.client.read(h, "info", id=jid)["leases"]))
        self.env["GPU_TURBO_SESSION"] += "-unclaimed"
        unused = grant()
        self.terminal(h, unused, "expired")
        found = self.cli("wait", "--timeout", "20s")["events"]
        self.assertIn(("lease.expired", unused), [(e["kind"], e.get("job")) for e in found])
        print("E6 GRANTED, exec succeeded, released, unclaimed expired", flush=True)

    def test_e07_dependencies(self):
        h = HOSTS[0]
        self.require_cards(h, 1)
        ends = []
        for cmd in ("true", "false"):
            parent = self.submit(h, "parent", cmd="sleep 12; " + cmd)
            child = self.submit(h, "child", "--after", parent, cmd="true")
            self.assertEqual(self.client.read(h, "info", id=child)["job"]["state"], "held")
            ends.append(child)
        time.sleep(17)
        self.terminal(h, ends[0])
        self.assertEqual(self.terminal(h, ends[1], "cancelled")["reason"], "dep_failed")
        print("E7 succeeded / cancelled(dep_failed)", flush=True)

    def test_e08_cancel(self):
        h, path = HOSTS[0], self.remote[HOSTS[0]]
        self.require_cards(h, 2)
        gpu = self.allowed[h][0]
        self.outside_cards[h].add(gpu)
        pid = int(ssh(h, "cd %s && { CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=%d python3 hog.py 768 150 > other.log 2>&1 < /dev/null & echo $!; }" % (path, gpu)))
        self.external[h] = pid
        try:
            def outside():
                return next((c for c in self.snap(h)["gpus"] if any(
                    p["pid"] == pid and p["used_mib"] >= 768 for p in c["external"])), None)
            other = self.eventually(outside, "external allocation")
            self.assertGreaterEqual(other["external_mib"], 768)
            j = self.submit(h, "cancel", "--vram", "8G", cmd="python3 hog.py 8192 80")
            def allocated():
                return next((c for c in self.snap(h)["gpus"] if any(
                    l["job"] == j and l["observed_mib"] >= 8192 for l in c["leases"])), None)
            managed = self.eventually(allocated, "managed allocation")
            start = time.monotonic()
            self.cli("cancel", j)
            self.terminal(h, j, "cancelled")
            self.assertLessEqual(used(h)[managed["index"]], self.baseline[h][managed["index"]])
            self.assertLess(time.monotonic() - start, self.client.policy(h)["term_grace_s"])
            self.assertTrue(outside())
            print("E8 external pid", pid, "still holds", other["external_mib"], "MiB", flush=True)
        finally:
            stop_external(h, self.external.pop(h), path)

    def test_e08_m6_migration(self):
        a, b = HOSTS
        for h in HOSTS:
            self.require_cards(h, 1)
        self.cli("sync", *HOSTS)
        guards = {}
        for h, count, mib in [(a, len(self.allowed[a]), 20480), (b, len(self.allowed[b]), 28672)]:
            guards[h] = self.cli("submit", "-H", h, "--array", "1-%d" % count, "--exclusive", "--cpus", "1",
                                 "--", "python3 hog.py %d 240" % mib)["group"]
            self.eventually(lambda: all(n >= mib for i, n in enumerate(used(h)) if i in self.allowed[h]), h + " hogs allocated")
        # One CPU slot fits on either host, so the initial full-host tie goes to 4090x2.
        item, = self.cli("submit", "-H", ",".join(HOSTS), "--exclusive", "--cpus", "22", "--vram", "16G",
                         "--", 'echo "$GPU_TURBO_HOST $GPU_TURBO_JOB"; python3 hog.py 128 4')["jobs"]
        self.assertEqual(item["host"], a)
        old = item["id"]
        queued = self.job_at(a, old)
        self.assertEqual((queued["state"], set(queued["variants"])), ("queued", set(HOSTS)))
        self.cli("cancel", guards[b])
        self.eventually(lambda: self.memory_restored(b, self.allowed[b]), "V100 hogs released")
        # A single-job waiter contacts only its node. A controller pump drives the cross-host move.
        def moved():
            self.cli("pump")
            return self.job_at(a, old)["state"] == "moved"
        self.eventually(moved, "pump migrates queued job")
        result, = self.cli("wait", old, "--timeout", "160s")["jobs"]
        new = result["id"]
        self.assertEqual((result["was"], result["host"], result["prev"], result["state"]), (old, b, old, "succeeded"))
        self.assertGreater(result["arrived_at"] - queued["arrived_at"], 60)
        source = self.job_at(a, old)
        self.assertEqual((source["state"], source["to"], source["successor"]), ("moved", b, new))
        self.assertIn(new + " (was " + old + ")", self.cli("info", old, text=True))
        log = self.cli("logs", old)["log"]
        self.assertIn(b + " " + new, log)
        self.assertIn("mib=128", log)
        self.cli("cancel", guards[a])
        self.eventually(lambda: self.memory_restored(a, self.allowed[a]), "4090 hogs released")
        print("M6", a, old, "moved ->", b, new, result["state"], log.strip(), flush=True)

    def job_at(self, host, jid):
        return self.client.read(host, "info", id=jid)["job"]

    def test_e09_status_report(self):
        status = self.cli("status", *HOSTS)["hosts"]
        readonly = Client(local.default_fleet())
        for h in set(readonly.hosts) - set(HOSTS):
            status[h] = probe(readonly.transport, h, readonly.policy(h))
            status[h]["deployed"] = readonly.meta(h)["version"] is not None
        self.assertFalse({h: s["unreachable"] for h, s in status.items() if "unreachable" in s}, status)
        self.assertEqual({h for h, s in status.items() if not s["deployed"]}, {"3090", "4090x4", "l40"})
        self.assertFalse(status["l40"]["gpus"][3]["allowed"])
        self.assertTrue(all("leases" in c for h in HOSTS for c in status[h]["gpus"]))
        if not any(self.allowed.values()):
            self.skipTest("GPU-hour report needs a clean GPU on either test host")
        report = self.cli("report")["totals"][self.project]
        for k in ("gpu_hours", "peak_mib", "reserved_mib"):
            self.assertGreater(report[k], 0)
        print("E9 report", report, flush=True)

    def test_e10_restore(self):
        atomic(local.paths()[0], self.defaults)
        self.client.config = self.defaults
        for h in HOSTS:
            self.client.push_policy(h)
            s = self.snap(h)
            self.assertEqual(s["policy"], self.client.policy(h))
            self.assertFalse(any(j["project"] == self.project for j in s["jobs"]))
            self.assertFalse(any(l["project"] == self.project for c in s["gpus"] for l in c["leases"]))
            jobs = self.client.read(h, "list", project=self.project, all=True)["jobs"]
            tested = self.outside_cards[h] | {l["gpu_index"] for j in jobs for l in
                                              self.client.read(h, "info", id=j["id"])["leases"]}
            self.assertLessEqual(tested, set(self.allowed[h]))
            self.assertTrue(self.memory_restored(h, tested), (h, tested, used(h), self.baseline[h]))
            audit = """import json, os, sys
from pathlib import Path
job_ids, run_ids, folder = json.load(sys.stdin)
found = []
for p in Path('/proc').glob('[0-9]*'):
    try:
        if p.stat().st_uid != os.getuid() or int(p.name) == os.getpid(): continue
        env = (p/'environ').read_bytes().split(b'\\0')
        args = (p/'cmdline').read_bytes().split(b'\\0')
        if any(os.fsencode('GPU_TURBO_JOB='+j) in env for j in job_ids) or any(
            os.fsencode(r) in args for r in run_ids) or os.readlink(str(p/'cwd')) == folder: found.append(p.name)
    except (PermissionError, FileNotFoundError, ProcessLookupError): continue
print(json.dumps(found))"""
            payload = [[j["id"] for j in jobs], [r for j in jobs for r in j["run_ids"]], self.remote[h]]
            remaining = json.loads(ssh(h, "python3 -c " + shlex.quote(audit), json.dumps(payload).encode()))
            self.assertEqual(remaining, [])
            print("E10", h, "remaining test processes", remaining, "GPU MiB", used(h), flush=True)
        self.cli("fleet", "doctor", *HOSTS)
        print("FINAL STATUS\n" + self.cli("status", text=True), flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)

