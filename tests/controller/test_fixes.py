import os
import signal
import time
from unittest.mock import patch

from gpu_turbo.controller import api, local
from gpu_turbo.controller.transport import RPCError, Unreachable
from tests.controller.test_controller import ControllerFixture


class ControllerFixes(ControllerFixture):
    def test_placement_rejects_oversized_group_request_but_queues_temporary_shortage(self):
        status = self.client.status
        def constrained(h):
            snap = status(h)
            snap["mem"].update(cgroup_limit_mib=4096, cgroup_free_mib=0, free_mib=0)
            return snap
        with patch.object(self.client, "status", side_effect=constrained):
            self.call("submit", "--mem", "5G", "--", "true", code=126)
            row, = self.call("submit", "--mem", "4G", "--", "true")["jobs"]
        self.assertEqual(row["state"], "queued")

    def test_capacity_respects_ram_pause_and_unreachable_hosts(self):
        local.project_hosts("p", ["a"])
        snap = self.client.status("a")
        snap["mem"].update(free_mib=0, pause_reason="recent system OOM")
        paused = api.capacity("p", "s", {"a": snap})
        self.assertEqual((paused["slots"], paused["cpu"]), ([], []))
        with patch.object(self.t, "rpc", side_effect=Unreachable("offline")):
            self.client.snapshots(["a"])
        self.assertIsNone(api.stop_idle("s", "p"))
        self.assertIn("a", local.cache()["hosts"])  # Keep the last job locations.
        self.client.snapshots(["a"])
        self.assertTrue(api.stop_idle("s", "p"))

    def test_capacity_uses_only_freshest_successful_observation(self):
        local.project_hosts("p", ["a"])
        cache = local.cache()
        cache["received"] = {h: time.time() - 180 for h in self.client.hosts}
        local.save_cache(cache)
        self.assertFalse(api.capacity("p")["slots"])
        self.assertFalse(api.wait_actionable("s", "p", 0))
        with patch.object(self.t, "rpc", side_effect=Unreachable("offline")):
            self.assertFalse(self.client.footer_hosts("p", api.session_state("s"), True))
        now = time.time()
        snap = cache["hosts"]["a"]
        local.update_snapshots({"a": dict(snap, ts=2)}, now)
        local.update_snapshots({"a": dict(snap, ts=1)}, now - 1)
        self.assertEqual(local.cache()["hosts"]["a"]["ts"], 2)

    @patch("gpu_turbo.cli.follow", return_value=({}, 0))
    def test_blank_commands_never_create_reservations(self, follow):
        for op in ("submit", "run"):
            for cmd in ("", "   "):
                with self.subTest(op=op, cmd=cmd):
                    self.assertIn("command", self.call(op, "--", cmd, code=2)["error"])
        follow.assert_not_called()
        self.assertFalse(any(s.jobs for s in self.t.sims.values()))
        self.assertFalse(self.client.pending())

    def test_submit_replaces_cached_empty_slots(self):
        self.call("capacity")
        result = self.call("submit", "--exclusive", "--array", "1-3", "--", "true", as_json=False)
        self.assertNotIn("IDLE for project", result)
        self.assertTrue(api.has_active_jobs("s"))
        self.assertEqual(api.capacity("p")["slots"], [])
        self.assertEqual(len(api.session_state("s")["jobs"]), 3)

    def test_wait_hook_and_events_keep_every_batch(self):
        self.call("idle", "--ack")
        self.t.emit("a", "j-one", "job.finished", state="failed")
        self.assertIn("FAILED j-one", self.call("wait", "--timeout", "0", as_json=False))
        self.t.emit("b", "j-two", "job.cancelled")
        self.pump()
        self.assertEqual([e["job"] for e in api.pending_events("s")], ["j-two"])
        self.t.emit("a", "j-three", "lease.expired")
        first = self.call("events", as_json=False)
        for jid in ("j-one", "j-three"):
            self.assertIn(jid, first)
        self.assertNotIn("j-two", first)  # the hook already delivered it
        again = self.call("events", as_json=False)
        self.assertTrue(again.startswith("no unread events"))
        self.assertIn("(already shown)", again)
        self.assertIn("j-three", again)
        self.assertNotIn("j-one", again)

    def test_notify_codex_waits_without_default_deadline(self):
        with patch.object(api, "wait_actionable", return_value=[]) as wait:
            self.call("wait", "--notify", "codex", code=124)
            wait.assert_called_once_with("s", "p", None)
            self.call("wait", "--notify", "codex", "--timeout", "8", code=124)
            self.assertEqual(wait.call_args[0][-1], 8)
        with patch.object(api, "register_waiter", return_value=False):
            first = self.call("wait", as_json=False).splitlines()[0]
            self.assertEqual(first, "gtb: waiter already running — nothing to do")

    def test_partial_submit_busy_then_durable_rejection(self):
        rpc = self.t.rpc
        failed = {"submit"}
        def bad_host(h, req):
            if h == "b" and req["op"] in failed:
                raise RPCError(dict(code="busy", message="database is locked"))
            return rpc(h, req)
        with patch.object(self.t, "rpc", side_effect=bad_host):
            out = self.call("submit", "--array", "1-3", "--exclusive", "--", "true", code=125)
            self.assertEqual([j["host"] for j in out["jobs"]], ["a"])
            self.assertIn("已记入 outbox", out["error"])
            entry, = self.client.pending()
            failed.update(("status", "events", "wait"))
            self.assertIn("unreachable", self.call("status")["hosts"]["b"])
            self.call("idle", "--ack")
            self.t.emit("a", "j-good", "job.finished", state="succeeded")
            self.assertIn("j-good", self.call("wait", "--timeout", "0", as_json=False))
            self.pump()
            self.assertEqual(self.client.pending(), [entry])
        rejected = dict(jobs=[dict(id=j["id"], status="rejected", reason="invalid variant")
                              for j in entry[1]["request"]["args"]["jobs"]])
        with patch.object(self.t, "rpc", side_effect=lambda h, r: rejected if r["op"] == "submit" else rpc(h, r)):
            self.pump()
        self.assertEqual(self.client.pending(), [])
        rows = [j for j in self.call("ps", "--history")["jobs"] if j["state"] == "rejected"]
        self.assertEqual(len(rows), 2)
        self.assertIn("invalid variant", self.call("events", as_json=False))

    def test_group_and_job_dependencies_across_hosts(self):
        result = self.call("submit", "--exclusive", "--array", "1-3", "--", "true")
        group, jobs = result["group"], result["jobs"]
        first, second = [self.call("submit", "--after", arg, "--", "summary")["jobs"][0]["id"]
                         for arg in (group, ",".join(j["id"] for j in jobs))]
        self.pump()
        self.assertEqual({j["id"] for j in self.call("ps")["jobs"] if j["state"] == "held"}, {first, second})
        for j in jobs:
            self.t.sims[j["host"]].jobs[j["id"]]["state"] = "succeeded"
        self.pump()
        self.assertFalse(self.client.pending())
        for jid in (first, second):
            self.assertEqual(self.client.info(jid)[1]["job"]["after"], [])
        child = self.call("submit", "--after", group, "--", "never")["jobs"][0]["id"]
        j = jobs[0]
        self.t.sims[j["host"]].jobs[j["id"]]["state"] = "failed"
        self.pump()
        self.assertIn("dep_failed", self.call("events", as_json=False))
        self.assertEqual(self.client.info(child)[1]["job"]["state"], "cancelled")

    def test_placement_prefers_host_that_can_start_now(self):
        self.t.sims["b"].external[0] = [24000, 24000]
        j, = self.call("submit", "--exclusive", "--", "true")["jobs"]
        self.assertEqual(j["host"], "a")

    def test_locked_pump_and_event_page_replay(self):
        self.t.emit("a", "j-done", "job.finished")
        with local.lock(local.paths()[1] / "pump.lock"):
            self.pump()
        self.assertEqual(local.cached_events("s"), {})
        self.pump()
        local.publish_events("a", self.t.events["a"])
        self.assertEqual(api.pending_events("s"), self.t.events["a"])
        local.publish_events("a", self.t.events["a"])
        self.assertEqual(local.cached_events("s")["a"], [])

    def test_signatures_cooldown_and_session_hosts(self):
        self.profile({"a": {"cwd": "/a"}})
        a = self.call("capacity")
        self.t.sims["b"].external[0] = [24000, 0]
        b = self.call("capacity")
        self.assertEqual(a["signature"], b["signature"])
        self.assertIn("配好环境后登记进 .gpu-turbo.json", self.call("status", as_json=False))
        with local.session("s") as state:
            state.update(idle_sig_reported="previous slots", idle_reported_at=time.time() - 1790)
        self.assertEqual(api.wait_actionable("s", "p", 0), [])
        self.assertIsNone(api.stop_idle("s", "p"))
        with local.session("s") as state:
            state["idle_reported_at"] -= 20
        self.assertEqual([c["host"] for c in api.stop_idle("s", "p")["slots"]], ["a"])
        notice, = api.wait_actionable("s", "p", 0)
        self.assertEqual({s["host"] for s in notice["data"]["slots"]}, {"a"})
        self.profile({})
        self.call("submit", "-H", "b", "--cwd", "/tmp", "--gpus", "0", "--", "true")
        cap = self.call("capacity")
        self.assertEqual({s["host"] for s in cap["slots"] if s["profiled"]}, {"b"})
        self.assertFalse(any(c["profiled"] for c in api.capacity("p", "another")["slots"]))

    def test_waiter_heartbeat_permission_and_sigterm(self):
        with local.session("s") as state:
            state["waiter"] = dict(pid=os.getpid(), heartbeat=time.time() - 91, kind="wait")
        self.assertFalse(api.has_live_waiter("s"))
        with local.session("s") as state:
            state["waiter"]["heartbeat"] = time.time()
        with patch.object(os, "kill", side_effect=PermissionError):
            self.assertFalse(api.has_live_waiter("s"))
        with local.session("s") as state:
            state["waiter"] = None
        def stop(*args):
            os.kill(os.getpid(), signal.SIGTERM)
        with patch.object(api, "wait_actionable", side_effect=stop), self.assertRaises(SystemExit):
            self.call("wait")
        self.assertIsNone(api.session_state("s")["waiter"])

    def test_session_long_poll_only_on_active_hosts(self):
        self.call("submit", "-H", "a", "--", "true")
        self.call("idle", "--ack")
        seen = []
        rpc = self.t.rpc
        def end_job(h, req):
            if req["op"] == "watch":
                seen.append((h, req["args"]["timeout_s"]))
                self.t.emit(h, "j-done", "job.finished", state="failed")
            return rpc(h, req)
        with patch.object(self.t, "rpc", side_effect=end_job):
            self.assertIn("j-done failed", self.call("wait", "--timeout", "2", as_json=False))
        self.assertEqual([h for h, _ in seen], ["a"])
        self.assertTrue(0 < seen[0][1] <= 2)

    def test_vram_modes_cli_array_and_jsonl(self):
        def allocation(row):
            res = self.client.info(row["id"])[1]["job"]["res"]
            return res["vram_mib"], res["fixed_vram"]
        default, = self.call("submit", "--vram", "6G", "--", "true")["jobs"]
        self.assertEqual(allocation(default), (6144, False))
        rows = self.call("submit", "--array", "1-2", "--fixed-vram", "6G", "--", "true")["jobs"]
        self.assertEqual([allocation(row) for row in rows], [(6144, True)] * 2)
        path = self.dir / "vram.jsonl"
        path.write_text('{"command":"true","fixed_vram":"3G"}\n{"command":"true","vram":"3G"}\n')
        rows = self.call("submit", "-f", str(path))["jobs"]
        self.assertEqual([allocation(row) for row in rows], [(3072, True), (3072, False)])
        path.write_text('{"command":"true","fixed_vram":"3G","vram":"6G"}\n')
        self.assertIn("choose one", self.call("submit", "-f", str(path), code=2)["error"])
        self.assertIn("positive", self.call("submit", "--fixed-vram", "0", "--", "true", code=2)["error"])
        self.assertIn("GPUs", self.call("submit", "--gpus", "0", "--fixed-vram", "1G", "--", "true", code=2)["error"])

    def test_cpu_modes_cli_array_and_jsonl(self):
        def allocation(row):
            res = self.client.info(row["id"])[1]["job"]["res"]
            return res["cpus"], res["fixed_cpus"]
        default, = self.call("submit", "--cpus", "4", "--", "true")["jobs"]
        self.assertEqual(allocation(default), (4, False))
        rows = self.call("submit", "--gpus", "0", "--array", "1-2", "--fixed-cpus", "4", "--", "true")["jobs"]
        self.assertEqual([allocation(row) for row in rows], [(4, True)] * 2)
        path = self.dir / "cpu.jsonl"
        path.write_text('{"command":"true","fixed_cpus":"3"}\n{"command":"true","cpus":3}\n')
        rows = self.call("submit", "-f", str(path))["jobs"]
        self.assertEqual([allocation(row) for row in rows], [(3, True), (3, False)])
        path.write_text('{"command":"true","fixed_cpus":2,"cpus":1}\n')
        self.assertIn("choose one", self.call("submit", "-f", str(path), code=2)["error"])
        self.assertIn("positive", self.call("submit", "--fixed-cpus", "0", "--", "true", code=2)["error"])

    def test_memory_modes_cli_array_and_jsonl(self):
        def allocation(row):
            res = self.client.info(row["id"])[1]["job"]["res"]
            return res["mem_mib"], res["fixed_mem"]
        default, = self.call("submit", "--", "true")["jobs"]
        self.assertEqual(allocation(default), (0, False))
        ordinary, = self.call("submit", "--mem", "3.5GiB", "--fixed-cpus", "1", "--", "true")["jobs"]
        self.assertEqual(allocation(ordinary), (3584, False))
        rows = self.call("submit", "--gpus", "0", "--array", "1-2", "--fixed-mem", "4G", "--", "true")["jobs"]
        self.assertEqual([allocation(row) for row in rows], [(4096, True)] * 2)
        path = self.dir / "mem.jsonl"
        path.write_text('{"command":"true","fixed_mem":"3G"}\n{"command":"true","mem":"3072M"}\n')
        rows = self.call("submit", "-f", str(path))["jobs"]
        self.assertEqual([allocation(row) for row in rows], [(3072, True), (3072, False)])
        path.write_text('{"command":"true","mem":"0","fixed_mem":"1G"}\n')
        self.assertIn("choose one", self.call("submit", "-f", str(path), code=2)["error"])
        self.assertIn("positive", self.call("submit", "--fixed-mem", "0", "--", "true", code=2)["error"])
        self.assertIn("--mem", self.call("submit", "--mem", "0", "--fixed-mem", "2G", "--", "x", code=2)["error"])

    def test_no_mps_opts_a_job_out(self):
        mps = lambda row: self.client.info(row["id"])[1]["job"]["res"]["mps"]
        default, = self.call("submit", "--", "true")["jobs"]
        out, = self.call("submit", "--no-mps", "--", "true")["jobs"]
        self.assertEqual((mps(default), mps(out)), (True, False))
        path = self.dir / "mps.jsonl"
        path.write_text('{"command":"true","no_mps":"true"}\n{"command":"true","no_mps":"false"}\n')
        yes, no = self.call("submit", "-f", str(path))["jobs"]
        self.assertEqual((mps(yes), mps(no)), (False, True))
        path.write_text('{"command":"true","no_mps":"maybe"}\n')
        self.assertIn("invalid no_mps", self.call("submit", "-f", str(path), code=2)["error"])

    def test_jsonl_profile_ids_identity_and_project_filter(self):
        path = self.dir / "jobs.jsonl"
        path.write_text('{"command":"python a1.py","retries_oom":"3","exclusive":"true","env":"K=V","cpus":"8"}\n')
        row, = self.call("submit", "-f", str(path))["jobs"]
        job = self.client.info(row["id"])[1]["job"]
        self.assertEqual(job["variants"][row["host"]]["env"], {"K": "V"})
        self.assertEqual((job["res"]["cpus"], job["res"]["exclusive"], job["retries_oom"]), (8, True, 3))
        for identifier in [job["id"], job["group"]] + job["run_ids"]:
            self.assertRegex(identifier, r"^[jgr]-[0-9a-hjkmnp-tv-z]{10}$")
        path.write_text('\n{"command":"x","cpus":"many"}\n')
        self.assertIn(str(path) + ":2:", self.call("submit", "-f", str(path), code=2)["error"])
        self.call("submit", "python", "b.py", "--json", as_json=False)
        row = next(j for sim in self.t.sims.values() for j in sim.jobs.values() if "b.py" in j["command"])
        self.assertEqual(row["command"], "python b.py --json")
        self.assertNotEqual(row["profile"], job["profile"])
        same, = self.call("submit", "--", "python a24.py")["jobs"]
        self.assertEqual(self.client.info(same["id"])[1]["job"]["profile"], job["profile"])
        self.call("submit", "--project", "foreign", "--", "x")
        self.assertEqual({j["project"] for j in self.call("ps")["jobs"]}, {"p"})
        self.assertEqual({j["project"] for j in self.call("ps", "--all")["jobs"]}, {"foreign", "p"})
        with patch.dict(os.environ, dict(CODEX_THREAD_ID="inner", CLAUDE_CODE_SESSION_ID="outer",
                                         ANTIGRAVITY_CONVERSATION_ID="middle", GPU_TURBO_SESSION="")):
            self.assertEqual(local.identity("/w"), ("codex", "inner"))
        grant = dict(job="j", kind="job.granted", host="a", data=dict(claim_by=17))
        self.assertIn("claim_by=" + time.strftime("%H:%M:%S", time.localtime(17)), api.render([grant]))
