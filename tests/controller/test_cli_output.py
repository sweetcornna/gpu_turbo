from threading import Event
import time
from unittest.mock import patch

from gpu_turbo import cli
from gpu_turbo.controller import api, local
from tests.controller.test_controller import ControllerFixture
from tests.controller.test_migration import Nodes


class OutputTests(ControllerFixture):
    def test_footer_commands_and_host_scope(self):
        enabled = "submit run reserve status capacity wait events ps cancel release".split()
        disabled = "logs info report sync pump idle fleet exec".split()
        args = {"run": ["--", "true"], "submit": ["--", "true"], "exec": ["j", "--", "true"],
                "release": ["j"], "cancel": ["j"], "info": ["j"], "logs": ["j"], "idle": ["--ack"], "fleet": ["doctor"]}
        self.profile({"a": {"cwd": "/a"}})
        self.call("capacity")
        self.t.calls.clear()
        def result(a, *args):
            return ({"events": []} if a.op == "wait" else {"message": "ok"}), 0
        with patch.object(cli, "dispatch", side_effect=result):
            for op in enabled + disabled:
                if op in ("capacity", "status"):
                    continue
                with self.subTest(op=op):
                    body = self.call(op, *args.get(op, []), as_json=False)
                    self.assertEqual("IDLE for project" in body, op in enabled)
                    self.assertNotIn("未建档机器", body)
        self.assertEqual(self.t.calls, [])
        self.assertIn("未建档机器", self.call("status", as_json=False))
        self.assertIn("未建档机器", self.call("capacity", as_json=False))
        jid = self.call("submit", "-H", "a", "--gpus", "0", "--", "true")["jobs"][0]["id"]
        cache = local.cache()
        # Expire the host snapshots only. An overdue fleet pump would start
        # a separate CLI process outside the simulated transport.
        cache["ts"] = time.time()
        cache["received"] = {"a": 0, "b": 0}
        local.save_cache(cache)
        self.t.calls.clear()
        self.call("logs", jid)
        self.call("info", jid)
        self.call("wait", jid, "--timeout", "0", code=124)
        self.call("events")
        self.assertEqual({h for h, op in self.t.calls}, {"a"})
        self.assertNotIn("status", [op for _, op in self.t.calls])
        self.t.calls.clear()
        self.call("ps")
        self.call("ps")
        self.assertEqual([h for h, op in self.t.calls if op == "status"], ["a"])
        local.save_cache(cache)
        release, completed = Event(), Event()
        rpc = self.t.rpc
        def slow(h, req):
            if req["op"] == "status":
                release.wait(6)
                result = rpc(h, req)
                completed.set()
                return result
            return rpc(h, req)
        try:
            with patch.object(self.t, "rpc", side_effect=slow):
                start = time.monotonic()
                # A timed-out refresh must not advertise the expired idle snapshot.
                self.assertNotIn("IDLE for project", self.call("ps", as_json=False))
                self.assertLess(time.monotonic() - start, 3.5)
        finally:
            release.set()
            self.assertTrue(completed.wait(1))
        self.t.calls.clear()
        self.call("idle", "--ack")
        self.assertEqual(self.t.calls, [])

    def test_event_format_filter_and_hint(self):
        self.call("submit", "-H", "a", "--", "true")
        self.call("idle", "--ack")
        for kind in ("job.granted", "job.started", "job.moved"):
            self.t.emit("a", "j-work", kind)
        self.call("wait", "--timeout", "0", code=124)
        self.assertEqual(api.session_state("s")["cursors"]["a"], len(self.t.events["a"]))
        data = dict(state="succeeded", name="train", gpus=[6], runtime_s=2461, reserved_mib=[5120],
                    peak_mib=[2048], exit_code=0)
        event = self.t.emit("a", "j-work", "job.finished", **data)
        self.t.emit("a", "j-bad", "job.finished", state="failed", exit_code=7)
        msg = self.call("wait", "--timeout", "0", as_json=False)
        self.assertTrue(msg.startswith("gtb: 2 events"))
        self.assertIn("FINISHED j-work (train) status=succeeded exit=0 host=a gpu=6 runtime=41m reserved=5.0G peak=2.0G", msg)
        self.assertIn("hint: next time pass --vram 3G", msg)
        self.assertIn("FAILED j-bad status=failed exit=7 host=a\n  next: gtb logs j-bad --tail 100", msg)
        self.assertNotIn("STARTED", msg)
        self.assertIn("STARTED j-work", self.call("events", "--all", as_json=False))
        event["data"].update(reserved_mib=[5119], declared_vram_mib=5119)
        self.assertNotIn("hint:", api.render([event]))
        event["data"]["declared_vram_mib"] = None
        self.assertIn("--vram 3G", api.render([event]))

    def test_array_submission_and_waiter(self):
        body = self.call("submit", "--array", "1-9", "--name", "sweep-{i}", "--", "true", as_json=False)
        rows = [line.split() for line in body.splitlines() if line.startswith("j-")]
        self.assertEqual([r[3] for r in rows], ["sweep-1", "sweep-2", "sweep-3", "sweep-9"])
        self.assertEqual({r[2] for r in rows}, {"queued"})
        self.assertRegex(body.splitlines()[0], r"g-\w+  9 jobs  a=\d+  b=\d+")
        hint = ("next: run gtb wait in this turn, then read gtb events" if local.identity(self.dir)[0] == "codex"
                else "next: keep one waiter running in the background: gtb wait")
        self.assertIn(hint, body)
        api.register_waiter("s", "wait")
        self.addCleanup(api.clear_waiter, "s")
        self.assertNotIn("next:", self.call("submit", "--", "true", as_json=False))

    def test_hook_delivery_marks_only_its_batch_shown(self):
        self.call("submit", "-H", "a", "--", "true")
        self.call("idle", "--ack")
        self.t.emit("a", "j-wait", "job.finished", state="succeeded")
        self.call("wait", "--timeout", "0")
        self.t.emit("a", "j-hook", "job.idle")
        self.pump()
        self.assertEqual([e["job"] for e in api.pending_events("s")], ["j-hook"])
        self.assertEqual([e["job"] for e in self.call("events")["events"]], ["j-wait"])
        self.assertEqual(api.pending_events("s"), [])


class JobTableTests(ControllerFixture):
    transport = Nodes

    def test_ps_scope_history_and_allocation(self):
        self.t.start_on.add("a")
        j = self.call("submit", "-H", "a", "--cpus", "1", "--vram", "6G", "--name", "train", "--", "true")["jobs"][0]
        other = self.call("submit", "-H", "b", "--cpus", "1", "--project", "other", "--", "true")["jobs"][0]
        ended = []
        for _ in range(2):
            self.t.now += 10
            q = self.call("submit", "-H", "b", "--cpus", "1", "--", "x")["jobs"][0]
            self.call("cancel", q["id"])
            ended.append(q["id"])
        text = self.call("ps", as_json=False)
        self.assertEqual(text.splitlines()[0].split(), "ID NAME HOST STATE GPUS VRAM AGE NOTE".split())
        self.assertIn("6.0G (peak 0.0G)", text)
        self.assertEqual([row["id"] for row in self.call("ps")["jobs"]], [j["id"]])
        self.assertEqual({row["id"] for row in self.call("ps", "--all")["jobs"]}, {j["id"], other["id"]})
        self.assertEqual([row["id"] for row in self.call("ps", "--history", "1")["jobs"]], [j["id"], ended[-1]])
        self.assertEqual([row["id"] for row in self.call("ps", "--history")["jobs"]][1:], ended[::-1])
