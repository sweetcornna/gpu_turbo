from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from gpu_turbo import cli
from gpu_turbo.controller import api, local
from gpu_turbo.controller.client import Client
from gpu_turbo.controller.transport import RPCError, Transport, Unreachable, content_hash
from gpu_turbo.node.common import VERSION, atomic, policy, policy_hash
from gpu_turbo.node.rpc import normalize
from tests.kernel.simulator import Simulator


class Hosts:
    def __init__(self, config):
        self.sims = {h: Simulator([24576] * (2 if h == "b" else 1), ncores=48, policy=policy(Path("/node/.local/state/gpu-turbo"),
                     local.overrides(config, h))) for h in config["hosts"]}
        self.versions = dict.fromkeys(self.sims, VERSION)
        self.hashes = dict.fromkeys(self.sims, content_hash())
        self.calls, self.replays = [], {}
        self.drop, self.finish, self.protocol = False, None, 1
        self.move_at_submit = None
        self.events = {h: [] for h in self.sims}

    def emit(self, h, jid, kind, **data):
        job = self.sims[h].jobs.get(jid, {})
        event = dict(host=h, id=len(self.events[h]) + 1, job=jid, session=job.get("session", "s"),
                     project=job.get("project", "p"), ts=time.time(), kind=kind, data=data, group=job.get("group"))
        self.events[h].append(event)
        return event

    def remote(self, h, op, *args, data=None):
        self.calls.append((h, op))
        if op == "meta":
            return dict(home="/node", version=self.versions[h], content_hash=self.hashes[h] if self.versions[h] == VERSION else "other")
        if op == "upload":
            self.versions[h], self.hashes[h] = args[:2]
        return True

    def ensure(self, h):
        self.calls.append((h, "ensure"))

    def rpc(self, h, req):
        op, args = req["op"], req["args"]
        self.calls.append((h, op))
        sim = self.sims[h]
        if req["v"] != self.protocol or (op == "status" and
                tuple(map(int, self.versions[h].split("."))) < tuple(map(int, VERSION.split(".")))):
            raise RPCError(dict(code="version_mismatch", message="versions"))
        if "policy_hash" in req["client"] and req["client"]["policy_hash"] != policy_hash(sim.policy):
            raise RPCError(dict(code="policy_mismatch", message="policy"))
        if op == "hello":
            return dict(v=1, version=self.versions[h], policy_hash=policy_hash(sim.policy), daemon_alive=True)
        if op == "set_policy":
            sim.policy = args["policy"]
            return dict(policy_hash=policy_hash(sim.policy))
        if op == "shutdown":
            return dict(shutdown=True)
        if op == "status":
            return dict(sim.snapshot(), jobs=deepcopy(list(sim.jobs.values())), policy=sim.policy,
                        profiles=sim.profiles, last_grant_at=sim.last, ts=sim.now, host=h)
        if op == "watch":
            ready = []
            for i, c in enumerate(args["checks"]):
                if "id" in c:
                    if c["id"] not in sim.jobs or sim.jobs[c["id"]]["state"] in c["states"]:
                        ready.append(i)
                elif any(e["id"] > c["cursor"] and e["session"] == c["session"] for e in self.events[h]):
                    ready.append(i)
            return dict(ready=ready)
        if op == "events" or op == "wait" and "cursor" in args:
            return dict(events=[e for e in self.events[h] if e["id"] > args["cursor"] and
                                all(e[k] == args[k] for k in ("session", "project") if k in args)][:args.get("limit", 100)])
        if op == "list":
            return dict(jobs=[j for j in sim.jobs.values() if all(j[k] == args[k] for k in ("project", "group") if k in args)])
        if op == "info":
            if args["id"] not in sim.jobs:
                raise RPCError(dict(code="invalid_request", message="unknown job " + args["id"]))
            return dict(job=sim.jobs[args["id"]], runs=[dict(run_id="r", exit_code=17)], leases=[])
        if op == "logs":
            return dict(data_b64="", offset=0)
        if op == "wait":
            return dict(job=sim.jobs[args["id"]], timed_out=True)
        if op == "submit":
            key = h, req["req_id"]
            if key not in self.replays:
                accepted = []
                for spec in args["jobs"]:
                    if self.move_at_submit and self.move_at_submit[0] in spec["after"]:
                        jid, to, successor = self.move_at_submit
                        sim.jobs[jid].update(state="moved", to=to, successor=successor)
                        accepted.append(dict(id=spec["id"], status="rejected", reason="dependency " + jid + " is moved",
                                             successor=successor, to=to))
                        self.move_at_submit = None
                        continue
                    j = normalize(spec, sim.policy, sim.now)
                    j["res"]["cpus"] = j["res"]["cpus"] or 8
                    if self.finish:
                        j["state"] = self.finish
                    sim.submit(j)
                    self.emit(h, j["id"], "job.queued")
                    if self.finish:
                        self.emit(h, j["id"], "job.finished", state=self.finish)
                    accepted.append(dict(id=j["id"], status="accepted"))
                self.replays[key] = dict(jobs=accepted)
                if self.drop:
                    self.drop = False
                    raise Unreachable("response lost")
            return self.replays[key]
        raise AssertionError(op)


class ControllerFixture(unittest.TestCase):
    transport = Hosts

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.old = Path.cwd()
        os.chdir(self.dir)
        self.addCleanup(os.chdir, self.old)
        env = patch.dict(os.environ, GPU_TURBO_CTL_HOME=tmp.name, GPU_TURBO_SESSION="s")
        env.start()
        self.addCleanup(env.stop)
        self.profile({"a": {"cwd": "/a"}, "b": {"cwd": "/b"}})
        cfg = dict(version=1, hosts=dict(a=dict(ssh=["a"], tags=[]), b=dict(ssh=["b"], tags=["fp8"])), defaults={})
        atomic(local.paths()[0], cfg)
        self.t = self.transport(cfg)
        self.client = Client(cfg, self.t)
        for entry in (cli, api):
            p = patch.object(entry, "Client", return_value=self.client)
            p.start()
            self.addCleanup(p.stop)
        self.client.pump()

    def profile(self, hosts):
        (self.dir / ".gpu-turbo.json").write_text(json.dumps(dict(project="p", hosts=hosts)))

    def call(self, *args, code=0, as_json=True):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            n = cli.main((["--json"] if as_json else []) + list(args))
        self.assertEqual(n, code, out.getvalue())
        return json.loads(out.getvalue()) if as_json else out.getvalue()

    def pump(self):
        cache = local.cache()
        cache["ts"] = 0
        local.save_cache(cache)
        self.client.pump()

class Controller(ControllerFixture):
    def test_c1_lost_response(self):
        self.t.drop = True
        error = self.call("submit", "--", "true", code=125)
        self.assertIn("已记入 outbox，不要重新提交", error["error"])
        j, = self.call("ps")["jobs"]
        self.assertEqual(j["state"], "undelivered")
        self.assertEqual(self.client.pending()[0][1]["host"], j["host"])
        self.pump()
        self.assertEqual(self.client.pending(), [])
        self.assertEqual([(h, list(s.jobs)) for h, s in self.t.sims.items() if s.jobs], [(j["host"], [j["id"]])])
        self.assertEqual([h for h, op in self.t.calls if op == "submit"], [j["host"]] * 2)
        self.assertEqual(len(self.t.replays), 1)

    def test_c2_distribution(self):
        rows = self.call("submit", "--exclusive", "--array", "1-6", "--", "true")["jobs"]
        by = {j["id"]: j["host"] for j in rows}
        for sim in self.t.sims.values():
            sim.step(int(time.time()) + 1)
        running = [j for sim in self.t.sims.values() for j in sim.started]
        self.assertEqual(Counter(by[j] for j in running), {"a": 1, "b": 2})
        self.assertEqual(Counter(by[j] for j in by if j not in running), {"a": 1, "b": 2})
        tagged = self.call("submit", "--tag", "fp8", "--", "true")["jobs"]
        self.assertEqual(tagged[0]["host"], "b")
        (self.dir / ".gpu-turbo.json").unlink()
        self.assertIn("--host", self.call("submit", "--", "true", code=2)["error"])

    def test_c3_version_and_policy(self):
        self.t.versions["a"] = "0.0.9"
        self.client.metadata.clear()
        self.client.status("a")
        ops = [op for h, op in self.t.calls if h == "a"]
        self.assertEqual(ops.count("upload"), 1)
        self.assertLess(ops.index("shutdown"), ops.index("ensure"))
        self.t.versions["a"] = "9.0.0"
        self.client.metadata.clear()
        self.client.status("a")
        self.t.sims["a"].policy = dict(self.t.sims["a"].policy, cpu_reserve=11)
        self.t.calls.clear()
        self.client.status("a")
        self.assertEqual([op for _, op in self.t.calls], ["status", "set_policy", "status"])
        self.t.protocol = 2
        with self.assertRaisesRegex(local.Failure, "请升级 gtb"):
            self.client.status("a")
        self.assertNotIn(("a", "upload"), self.t.calls)

    def test_equal_version_refresh_and_newer_protocol(self):
        self.t.hashes["a"] = "different content"
        self.client.status("a")
        # Same version, different content: never redeployed implicitly (DESIGN 8.3).
        self.assertEqual(self.t.hashes["a"], "different content")
        self.assertTrue(self.client.deploy("a", False)["uploaded"])
        self.assertEqual(self.t.hashes["a"], content_hash())
        old = self.client.request("a", "status", {})
        old["client"]["content_hash"] = "hash from queued request"
        self.assertEqual(self.client.invoke("a", old)["host"], "a")
        self.t.versions["a"] = "0.12.0"
        self.client.metadata.clear()
        self.assertFalse(self.client.deploy("a", False)["uploaded"])
        self.t.protocol = 2
        with self.assertRaisesRegex(local.Failure, "请升级 gtb"):
            self.client.deploy("a", False)

    def test_c4_capacity_and_ack(self):
        self.profile({"a": {"cwd": "/a"}})
        r = self.call("submit", "-H", "b", "--cwd", "/b", "--vram", "19G", "--array", "1-3", "--", "true")
        self.t.sims["b"].step(int(time.time()) + 1)
        self.pump()
        cap = api.capacity("p")
        self.assertTrue(cap["queued"][0]["blocked_reason"])
        self.assertEqual(cap["unprofiled_hosts"], ["b"])
        self.assertIn(("a", 0), {(c["host"], c["gpu"]) for c in cap["slots"]})
        self.assertEqual(cap["signature"], api.capacity("p")["signature"])
        api.pending_events("s")
        with local.session("s") as s:
            s.update(idle_reported_at=0, idle_sig_reported=None)
        self.assertEqual(api.wait_actionable("s", "p", 0)[0]["kind"], "capacity.idle")
        self.assertEqual(api.wait_actionable("s", "p", 0), [])
        self.call("idle", "--ack")
        with local.session("s") as s:
            s.update(idle_reported_at=0, idle_sig_reported=None)
        self.assertEqual(api.wait_actionable("s", "p", 0), [])
        self.assertTrue(self.call("submit", "--", "true")["idle"]["slots"])
        with local.session("s", save=False) as s:
            self.assertFalse(s["idle_acked"])

    def test_c5_codes(self):
        self.t.finish = "failed"
        self.call("run", "-H", "a", "--", "exit 17", code=17)
        jid = next(iter(self.t.sims["a"].jobs))
        for state, code in (("failed", 17), ("cancelled", 120), ("lost", 121), ("timeout", 122), ("oom", 123)):
            self.t.sims["a"].jobs[jid]["state"] = state
            self.call("wait", jid, "--for", "finished", code=code)
        self.t.sims["a"].jobs[jid]["state"] = "queued"
        self.call("wait", jid, "--timeout", "0s", code=124)
        self.call("submit", "--vram", "80G", "--", "true", code=126)

    def test_c6_local_api(self):
        jid = self.call("reserve", "-H", "a")["jobs"][0]["id"]
        self.call("events")
        self.t.sims["a"].jobs[jid].update(state="granted", gpus=[0], granted_at=10, claim_ttl_s=30)
        event = self.t.emit("a", jid, "job.granted", claim_by=40)
        self.pump()
        before = len(self.t.calls)
        start = time.monotonic()
        self.assertIn(jid, api.session_brief("s", "p"))
        self.assertEqual(api.session_brief("s", "other"), "")
        self.assertEqual(api.pending_events("s"), [event])
        self.assertEqual(api.pending_events("s"), [])
        self.assertEqual(api.capacity("p")["project"], "p")
        self.assertEqual(api.unclaimed_grants("s"), [dict(id=jid, host="a", gpus=[0], claim_by=40)])
        self.assertTrue(api.has_active_jobs("s"))
        self.assertTrue(api.register_waiter("s", "wait"))
        self.assertTrue(api.has_live_waiter("s"))
        self.assertFalse(api.register_waiter("s", "stop-hook"))
        with patch.object(self.client, "pump", side_effect=AssertionError("duplicate waiter ran pump")):
            self.assertIn("waiter", self.call("wait")["message"])
        proc = subprocess.Popen(["true"])
        proc.wait()
        with local.session("s") as s:
            s["waiter"]["pid"] = proc.pid
        self.assertTrue(api.register_waiter("s", "stop-hook"))
        api.clear_waiter("s")
        self.assertFalse(api.has_live_waiter("s"))
        api.mark_stop_nudged("s", "grant", jid)
        with local.session("s", save=False) as s:
            self.assertGreater(s["stop_nudged_at"], 0)
            self.assertEqual(s["stop_nudged"]["grant"], jid)
        self.assertTrue(api.render([event]).startswith("gtb: 1 events"))
        self.assertIn("GRANTED " + jid, api.render([event]))
        self.assertEqual(before, len(self.t.calls))
        self.assertLess(time.monotonic() - start, 1)

    def test_c6_stale_cache(self):
        cached = local.cache()
        cached["ts"] = time.time() - 61
        local.save_cache(cached)
        with patch.object(api.subprocess, "Popen") as spawn:
            start = time.monotonic()
            self.assertEqual(api.capacity("p")["project"], "p")
            api.has_active_jobs("s")
            self.assertLess(time.monotonic() - start, 1)
            spawn.assert_called_once()
            self.assertTrue(spawn.call_args.kwargs["start_new_session"])

    def test_c7_output(self):
        self.assertTrue(self.call("status")["idle"]["slots"])
        self.assertTrue(self.call("status", as_json=False).splitlines()[-1].startswith("IDLE for project p"))

    def test_c8_array_file_dependency(self):
        self.call("submit", "-H", "a", "--array", "1-2", "--name", "n{i}", "--", "echo {i}")
        jobs = list(self.t.sims["a"].jobs.values())
        self.assertEqual([(j["name"], j["command"]) for j in jobs], [("n1", "echo 1"), ("n2", "echo 2")])
        path = self.dir / "jobs.jsonl"
        path.write_text('{"command":"true","host":"b"}\n{"command":"false","host":"a"}\n')
        self.call("submit", "-f", str(path))
        parent = next(iter(self.t.sims["b"].jobs))
        pinned = self.call("submit", "--after", parent, "--", "child")["jobs"][0]
        self.assertEqual(pinned["host"], "b")
        self.t.sims["b"].jobs[parent].update(state="moved", to="a", successor=jobs[0]["id"])
        moved = self.call("submit", "--after", parent, "--", "child")["jobs"][0]
        self.assertEqual(moved["host"], "a")
        self.assertEqual(self.t.sims["a"].jobs[moved["id"]]["after"], [jobs[0]["id"]])

        self.t.sims["b"].jobs[parent]["state"] = "running"
        self.t.move_at_submit = parent, "a", jobs[1]["id"]
        redirected = self.call("submit", "--after", parent, "--", "racing child")["jobs"][0]
        self.assertEqual(redirected["host"], "a")
        self.assertEqual(self.t.sims["a"].jobs[redirected["id"]]["after"], [jobs[1]["id"]])

    def test_stop_hook_blocks_once_with_real_api(self):
        jid = self.call("reserve", "-H", "a")["jobs"][0]["id"]
        granted = time.time()
        self.t.sims["a"].jobs[jid].update(state="granted", gpus=[0], granted_at=granted, claim_ttl_s=30)
        self.pump()
        self.assertEqual(api.unclaimed_grants("s")[0]["claim_by"], granted + 30)
        gtb = Path(__file__).resolve().parents[2] / "plugins/gpu-turbo/bin/gtb"
        def stop():
            return subprocess.run([str(gtb), "hook", "--host", "claude", "Stop"], check=True,
                                  input=json.dumps(dict(session_id="s", cwd=str(self.dir))),
                                  capture_output=True, text=True).stdout
        first = json.loads(stop())
        self.assertEqual(first["decision"], "block")
        self.assertIn(jid, first["reason"])
        self.assertEqual(stop(), "")
        self.assertEqual(api.session_state("s")["stop_nudged"]["grant"], jid)

    def test_wait_takes_over_hook_without_consuming_events(self):
        self.assertTrue(api.register_waiter("s", "stop-hook"))
        self.addCleanup(api.clear_waiter, "s")
        script = ("from gpu_turbo.controller import api; "
                  "assert api.register_waiter('s', 'wait'); print('ready',flush=True); input(); api.clear_waiter('s')")
        pkg = str(Path(cli.__file__).resolve().parents[1])
        with subprocess.Popen([sys.executable, "-c", script], env=dict(os.environ, PYTHONPATH=pkg),
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as waiter:
            try:
                self.assertEqual(waiter.stdout.readline().strip(), "ready")
                event = dict(host="a", id=1, ts=1, project="p", session="s", job="a", kind="job.finished", data={})
                local.publish_events("a", [event])
                with patch.object(api, "fresh_events", return_value={"a": [event]}):
                    self.assertEqual(api.wait_actionable("s", "p", 0), [])
                api.clear_waiter("s")
                self.assertEqual(api.session_state("s")["waiter"]["pid"], waiter.pid)
                self.assertEqual(api.pending_events("s"), [event])
            finally:
                waiter.communicate("\n")

    def test_slot_size_project_and_aliases(self):
        cfg = local.fleet()
        cfg["hosts"]["b"]["ssh"].append("backup")
        atomic(local.paths()[0], cfg)
        self.assertEqual(api.fleet_aliases(), ["a", "b", "backup"])
        self.assertEqual(api.project_of(self.dir / "sub"), "p")
        cache = local.cache()
        card = cache["hosts"]["a"]["gpus"][0]
        card["free_mib"] = 640 + cache["hosts"]["a"]["policy"]["vram_margin_mib"]
        job = self.t.sims["b"]
        jid = self.call("submit", "-H", "b", "--", ":")["jobs"][0]["id"]
        cache["hosts"]["b"]["jobs"] = [dict(job.jobs[jid], blocked_reason=None)]
        local.save_cache(cache)
        cap = api.capacity("p")
        self.assertEqual(cap["queued"][0]["blocked_reason"], "")
        self.assertNotIn("a", [c["host"] for c in cap["slots"]])
        cfg["defaults"]["slot_min_mib"] = 640
        atomic(local.paths()[0], cfg)
        self.assertIn("a", [c["host"] for c in api.capacity("p")["slots"]])

    def test_busy_preserves_outbox_for_same_request(self):
        transport = Transport(self.client.config)
        entry = self.client.enqueue("a", "cancel", id="a")
        reply = dict(ok=False, error=dict(code="busy", message="database is locked"))
        with patch.object(self.client, "transport", transport), patch.object(
                transport, "json", side_effect=[reply, dict(ok=True, result=dict(ids=["a"]))]) as wire:
            with self.assertRaises(Unreachable):
                self.client.deliver(entry)
            queued, = self.client.pending()
            self.assertEqual(queued, entry)
            self.client.deliver(queued)
            self.assertEqual(wire.call_args_list[0], wire.call_args_list[1])
        self.assertFalse(self.client.pending())
