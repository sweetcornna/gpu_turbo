from contextlib import closing, redirect_stderr
import io
import json
import os
import threading
import time
from unittest.mock import patch

from gpu_turbo import cli
from gpu_turbo.controller import api, local, migration
from gpu_turbo.controller.client import Client
from gpu_turbo.controller.transport import RPCError
from gpu_turbo.node.common import atomic
from tests.controller.test_controller import ControllerFixture
from tests.controller.test_migration import Nodes


class FollowAndWait(ControllerFixture):
    def test_foreground_terminals_only_in_all_events(self):
        self.t.finish = "succeeded"
        rpc = self.t.rpc
        wakes = []

        def during_follow(host, req):
            if req["op"] == "logs":
                with local.session("s") as state:
                    state["idle_acked"] = True
                wakes.extend(api.wait_actionable("s", "p", 0))
            return rpc(host, req)

        with patch.object(self.t, "rpc", side_effect=during_follow):
            run = self.call("run", "-H", "a", "--gpus", "0", "--", "ls")
        self.assertEqual(wakes, [])
        row, = self.call("submit", "-H", "a", "--", "true")["jobs"]
        self.call("wait", row["id"])
        self.call("idle", "--ack")
        self.call("wait", "--timeout", "0", code=124)
        self.assertFalse(any(api.terminal_event(e) for batch in api.session_state("s")["unread"] for e in batch))
        self.assertFalse(self.call("events")["events"])
        history = self.call("events", "--all")["events"]
        self.assertEqual({e["job"] for e in history if api.terminal_event(e)}, {run["id"], row["id"]})

    def test_started_then_finished_across_pump_tick(self):
        row, = self.call("submit", "-H", "a", "--", "true")["jobs"]
        self.call("idle", "--ack")
        jid = row["id"]
        clock = time.monotonic
        offset = [0]
        first_scan = threading.Event()
        second_tick = threading.Event()
        listening = threading.Event()
        rpc = self.t.rpc
        pump = self.client.pump
        polls = []

        def maintain(data, max_age):
            if first_scan.is_set():
                self.t.emit("a", jid, "job.finished", state="succeeded")
                second_tick.set()
                self.assertTrue(listening.wait(2), "no open long poll during maintenance")
            pump()

        def receive(host, request):
            if request["op"] == "events":
                first_scan.set()
            if request["op"] == "watch":
                polls.append(request["args"]["checks"][0]["cursor"])
                if len(polls) == 1:
                    self.t.emit(host, jid, "job.started")
                elif len(polls) == 2:
                    # The completed, empty long poll reaches the client just after its maintenance tick.
                    self.assertTrue(first_scan.wait(2))
                    offset[0] = 30
                    self.assertTrue(second_tick.wait(2))
                    return dict(ready=[])
                else:
                    listening.set()
            return rpc(host, request)

        with patch.object(api.time, "monotonic", side_effect=lambda: clock() + offset[0]), \
                patch.object(api, "background_pump", side_effect=maintain), \
                patch.object(self.t, "rpc", side_effect=receive):
            batch = api.wait_actionable("s", "p", 34)
        self.assertEqual([e["kind"] for e in batch], ["job.finished"])
        self.assertLess(time.time() - batch[0]["ts"], 2)
        self.assertEqual(polls[1:3], [2, 2])

    def test_logs_follows_held_job_through_pump(self):
        parent, = self.call("submit", "-H", "a", "--", "true")["jobs"]
        child, = self.call("submit", "-H", "b", "--after", parent["id"], "--", "true")["jobs"]
        self.t.sims["a"].jobs[parent["id"]]["state"] = "succeeded"
        self.t.finish = "succeeded"
        local.save_cache(dict(local.cache(), ts=0))
        with patch.object(api.subprocess, "Popen", side_effect=lambda *a, **kw: self.client.pump()) as launch, \
                patch.object(cli.time, "sleep", side_effect=[None]):
            self.assertEqual(self.call("logs", child["id"], "-f")["state"], "succeeded")
        launch.assert_called_once()

    def test_removed_host_and_internal_error(self):
        cfg = local.fleet()
        del cfg["hosts"]["b"]
        atomic(local.paths()[0], cfg)
        client = Client(cfg, self.t)
        self.t.calls.clear()
        with patch.object(api, "Client", return_value=client):
            self.call("idle", "--ack")
            self.assertEqual(self.call("wait", "--timeout", "0", code=124, as_json=False).strip(),
                             "gtb: no events (timed out) — restart: gtb wait")
        self.assertNotIn("b", [h for h, _ in self.t.calls])
        local.update_snapshots({}, time.time())
        saved = local.read_json(local.paths()[1] / "cache/fleet.json")
        for key in ("hosts", "received", "event_heads"):
            self.assertNotIn("b", saved[key])
        errors = io.StringIO()
        with patch.object(cli, "dispatch", side_effect=KeyError("missing")), redirect_stderr(errors):
            self.assertEqual(cli.main(["wait"]), 70)
        log = local.paths()[1] / "controller.log"
        line, = errors.getvalue().splitlines()
        self.assertIn("gtb: internal error: KeyError: 'missing'", line)
        self.assertIn("next: gtb fleet doctor", line)
        self.assertIn(str(log), line)
        self.assertIn("Traceback", log.read_text())

    def test_session_location_wakes_with_finished_and_idle(self):
        self.profile({"a": {"cwd": "/a"}})
        j, = self.call("submit", "-H", "a", "--exclusive", "--", "true")["jobs"]
        local.save_cache(dict(local.cache(), hosts={}, ts=time.time()))
        self.assertTrue(api.has_active_jobs("s"))
        rpc = self.t.rpc
        def finish(h, req):
            if req["op"] == "watch":
                self.assertEqual(h, "a")
                self.t.sims[h].jobs.pop(j["id"])
                self.t.emit(h, j["id"], "job.finished", state="succeeded")
            return rpc(h, req)
        with patch.object(self.t, "rpc", side_effect=finish):
            batch = self.call("wait", "--timeout", "2")["events"]
        self.assertEqual([e["kind"] for e in batch], ["job.finished", "capacity.idle"])
        self.assertEqual(self.call("events")["events"], batch)
        self.assertFalse(api.has_active_jobs("s"))


class DatabaseCloseout(ControllerFixture):
    transport = Nodes

    def test_tail_reads_only_the_suffix_and_resumes_at_absolute_offset(self):
        row, = self.call("submit", "-H", "a", "--", "true")["jobs"]
        self.t.tick("a")
        log = self.dir / "large.log"
        with closing(self.t.db("a")) as db:
            db.execute("UPDATE runs SET log=?", (str(log),))
            rid, = db.execute("SELECT run_id FROM runs").fetchone()
        log.write_bytes(b"prefix\n" * 50000 + "one\n末行\n".encode())
        self.t.calls.clear()
        self.assertEqual(self.call("logs", row["id"], "--tail", "2")["log"], "one\n末行\n")
        self.assertEqual(self.t.calls.count(("a", "logs")), 1)
        self.assertEqual(self.call("logs", row["id"], "--tail", "0")["log"], "")
        read = self.client.read
        def older_node(h, op, **args):
            args.pop("tail", None)
            return read(h, op, **args)
        with patch.object(self.client, "read", side_effect=older_node):
            self.assertEqual(self.call("logs", row["id"], "--tail", "2")["log"], "one\n末行\n")
        # A CRLF straddling the 64 KiB block boundary counts as one newline.
        log.write_bytes(b"start\rskip\r\n" + b"x" * 65535)
        result = self.client.read("a", "logs", run_id=rid, tail=2, limit=6)
        self.assertEqual(result["text"], "skip\r\n")
        self.assertEqual(result["offset"], 12)
        self.assertEqual(self.call("logs", row["id"], "--tail", "2")["log"], "skip\r\n" + "x" * 65535)
        end = self.client.read("a", "logs", run_id=rid, tail=0)["offset"]
        self.assertEqual(end, log.stat().st_size)
        with log.open("ab") as f:
            f.write(b"\nnext")
        self.assertEqual(self.client.read("a", "logs", run_id=rid, offset=end)["text"], "\nnext")

    def test_only_requesting_session_skips_cancel_and_release(self):
        own, other = self.call("submit", "-H", "a", "--array", "1-2", "--", "true")["jobs"]
        self.call("cancel", own["id"])
        lease, = self.call("reserve", "-H", "b")["jobs"]
        self.t.tick("b")
        self.call("events")
        self.call("release", lease["id"])
        self.call("idle", "--ack")
        self.call("wait", "--timeout", "0", code=124)
        with patch.dict(os.environ, GPU_TURBO_SESSION="other"):
            self.call("cancel", other["id"])
        batch = self.call("wait", "--timeout", "0")["events"]
        self.assertEqual([(e["kind"], e["job"]) for e in batch], [("job.cancelled", other["id"])])
        self.assertNotIn("next: gtb logs", api.render(batch))
        self.assertEqual(self.call("events")["events"], batch)
        history = self.call("events", "--all")["events"]
        self.assertEqual({e["job"] for e in history if api.terminal_event(e)}, {own["id"], other["id"], lease["id"]})

    def test_unreachable_second_hop(self):
        folder = self.dir / "three"
        folder.mkdir()
        os.chdir(folder)
        cfg = dict(local.fleet(), hosts={h: dict(ssh=[h]) for h in "abc"})
        atomic(local.paths()[0], cfg)
        nodes = Nodes(cfg)
        client = Client(cfg, nodes)
        spec = dict(id="first", kind="reserve", project="p", res=dict(exclusive=True), owner=dict(session="s"),
                    variants={h: dict(cwd="/") for h in "abc"})
        client.write("a", "submit", jobs=[spec])
        with local.session("s") as session:
            session["jobs"] = ["first"]
        nodes.now += 61
        moved = client.write("a", "migrate_out", id="first", to="b", successor="second")["job"]
        migration.finish(client, "a", moved)
        nodes.now += 61
        client.write("b", "migrate_out", id="second", to="c", successor="third")
        nodes.offline.add("c")
        local.save_cache(dict(local.cache(), ts=0))
        client.pump()
        self.assertEqual(api.session_state("s")["jobs"], ["second"])
        self.assertEqual(client.info("first")[1]["job"]["state"], "migrating")

    def test_migration_rejection_then_acceptance(self):
        self.t.sims["a"].external[0] = [24000]
        j, = self.call("submit", "-H", "a,b", "--exclusive", "--", "true")["jobs"]
        # Start the hop explicitly so the destination's rejection can be controlled.
        source, dest = j["host"], "a" if j["host"] == "b" else "b"
        self.t.now += 61
        moved = self.client.write(source, "migrate_out", id=j["id"], to=dest, successor="next")["job"]
        spec = migration.successor_spec(moved, "next")
        rpc = self.t.rpc

        rejected = {}
        def reject(h, req):
            if req["op"] == "submit" and h == dest:
                rejected[req["req_id"]] = dict(jobs=[dict(id="next", status="rejected", reason="temporary target policy")])
                return rejected[req["req_id"]]
            return rpc(h, req)

        with patch.object(self.t, "rpc", side_effect=reject):
            self.pump()
            self.assertFalse(any(e["data"].get("state") == "rejected" for e in self.call("events")["events"]))
            self.assertEqual(self.client.info(j["id"])[1]["job"]["state"], "migrating")
        local.outcomes(spec, dest, "rejected", "old controller")
        stale = json.loads((self.dir / "cache/outcomes.json").read_text())["next"]["event"]
        with local.session("s") as session:
            session["unread"].append([stale])
            session["last_batch"] = [stale]
        self.assertNotIn(stale, self.call("events", "--all")["events"])

        def recovered(h, req):
            return rejected[req["req_id"]] if req.get("req_id") in rejected else rpc(h, req)
        with patch.object(self.t, "rpc", side_effect=recovered):
            self.pump()
        self.assertNotIn("next", json.loads((self.dir / "cache/outcomes.json").read_text()))
        duplicate = self.client.enqueue(dest, "submit", jobs=[spec])
        self.assertEqual(self.client.info("next")[0], dest)
        row, = self.call("ps")["jobs"]
        self.assertEqual(self.client.deliver(duplicate)["jobs"][0]["status"], "duplicate")
        self.assertEqual((row["id"], row["state"]), ("next", "queued"))
        self.call("cancel", "next")
        self.assertEqual(self.client.read(dest, "info", id="next")["job"]["state"], "cancelled")

    def test_version_mismatch_replays_same_submit(self):
        spec = dict(id="after-upgrade", kind="reserve", owner=dict(session="s"), project="p",
                    res=dict(exclusive=True), variants={"a": dict(cwd="/")})
        entry = self.client.enqueue("a", "submit", jobs=[spec])
        error = RPCError(dict(code="version_mismatch", message="upgrade gtb"))
        with patch.object(self.t, "rpc", side_effect=error):
            with self.assertRaisesRegex(RPCError, "outbox"):
                self.client.deliver(entry)
        self.assertEqual(self.client.pending(), [entry])
        self.assertNotIn(spec["id"], local.outcomes())
        self.pump()
        self.assertEqual(self.client.info(spec["id"])[1]["job"]["state"], "queued")

    def test_replay_rejection_goes_to_original_session(self):
        job, = self.call("reserve", "-H", "a")["jobs"]
        self.client.enqueue("a", "exec", id=job["id"], run_id="attempt", command="false")
        rpc = self.t.rpc
        def transport(h, req):
            try:
                return rpc(h, req)
            except ValueError as exc:
                raise RPCError(dict(code="invalid_request", message=str(exc))) from exc
        with patch.dict(os.environ, GPU_TURBO_SESSION="other"), patch.object(self.t, "rpc", side_effect=transport):
            self.pump()
            self.assertFalse(self.call("events")["events"])
        line = self.call("events", as_json=False)
        self.assertIn("REJECTED " + job["id"], line)
        self.assertIn("operation=exec", line)
        self.assertIn("not claimable", line)
        self.assertFalse(self.client.pending())

    def test_cancel_and_release_refresh_session_brief(self):
        j, = self.call("reserve", "-H", "a")["jobs"]
        cache = local.cache()
        cache["received"]["a"] = time.time() - 70
        local.save_cache(cache)
        self.assertIn("70s old", api.session_brief("s", "p"))
        requested_at = time.time()
        stale = self.client.status("a")
        self.call("cancel", j["id"])
        local.update_snapshots({"a": stale}, requested_at)
        self.assertEqual(api.session_brief("s", "p"), "")
        granted, = self.call("reserve", "-H", "a")["jobs"]
        self.t.tick("a")
        self.call("status", "a")
        self.assertIn(granted["id"], api.session_brief("s", "p"))
        self.call("release", granted["id"])
        self.assertEqual(api.session_brief("s", "p"), "")
