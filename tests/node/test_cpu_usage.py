import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from gpu_turbo.node import probe


HZ = os.sysconf("SC_CLK_TCK")


class MemoryHealthTests(unittest.TestCase):
    def test_cgroup_includes_ancestors_and_respects_the_tightest_live_room(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            node, cg = root / "42", root / "cgroup"
            parent = cg / "users"
            leaf = parent / "team"
            node.mkdir()
            leaf.mkdir(parents=True)
            with patch.object(probe, "PROC", root), patch.object(probe, "CGROUP", cg):
                self.assertEqual(probe.cgroup_memory(42), {})
                membership = node / "cgroup"
                membership.write_text("0::/users/team\n")
                (leaf / "memory.max").write_text("max\n")
                self.assertEqual(probe.cgroup_memory(42), {})
                for path, field, cap, current in [(leaf, "high", 375, 180), (parent, "max", 450, 440)]:
                    (path / ("memory." + field)).write_text(str(cap * 2**30))
                    (path / "memory.current").write_text(str(current * 2**30 + 1))
                # Missing component counters fall back to the full current charge.
                self.assertEqual(probe.cgroup_memory(42), dict(cgroup_limit_mib=375*1024, cgroup_free_mib=10239,
                                                               cgroup_growth_mib=10239))
                (parent / "memory.stat").write_text("shmem 2097152\nfile 23456789\nanon 322122547200\n")
                self.assertEqual(probe.cgroup_memory(42)["cgroup_growth_mib"], 150*1024 - 2)
                (parent / "memory.stat").write_text("anon unknown\n")
                (parent / "memory.current").unlink()
                (leaf / "memory.current").write_text("unknown")
                self.assertEqual(probe.cgroup_memory(42), dict(cgroup_limit_mib=375*1024))
                membership.write_text("2:memory:/users/team\n0::/../cgroup/users/team\n")
                self.assertEqual(probe.cgroup_memory(42), {})
                (cg / "memory.max").write_text("0")
                membership.write_text("0::/\n")
                self.assertEqual(probe.cgroup_memory(42), dict(cgroup_limit_mib=0))

    def test_missing_sample_does_not_drop_the_oom_baseline(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(probe, "PROC", Path(tmp)):
            gap, recovered = {}, {}
            probe.memory_health(gap, {"oom_kills": 7}, 10)
            (Path(tmp) / "vmstat").write_text("oom_kill 8\n")
            probe.memory_health(recovered, gap, 12)
            self.assertEqual(recovered.get("oom_until"), 72)

    def test_optional_counters_and_repeated_oom_extend_hold(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(probe, "PROC", Path(tmp)):
            current = {}
            probe.memory_health(current, {}, 1)
            self.assertEqual(current, {})
            vm = Path(tmp) / "vmstat"
            vm.write_text("oom_kill 29\n")
            psi = Path(tmp) / "pressure/memory"
            psi.parent.mkdir()
            psi.write_text("some avg10=27.2 avg60=15\nfull avg10=6.5 avg60=5\n")
            probe.memory_health(current, {}, 10)
            self.assertEqual(current, dict(oom_kills=29, psi_full_avg10=6.5))
            psi.write_text("full avg10=bad\n")
            for clock, kills, until in [(11, 30, 71), (20, 30, 71), (60, 31, 120),
                                        (119, 31, 120), (120, 31, None), (121, 0, None)]:
                vm.write_text("oom_kill %d\n" % kills)
                old, current = current, {}
                probe.memory_health(current, old, clock)
                self.assertEqual(current.get("oom_until"), until)
                self.assertNotIn("psi_full_avg10", current)


def proc(seconds, waited=0, start="11", nonce="run"):
    return dict(start=start, nonce=nonce, ticks=seconds * HZ, child_ticks=waited * HZ, rss=4)


class CpuUsageTests(unittest.TestCase):
    def setUp(self):
        self.previous = {}

    def sample(self, procs, supervisors=None, elapsed=1):
        now = self.previous.get("clock", 0) + elapsed
        usage, totals = probe.run_usage(procs, supervisors or {}, self.previous, now, 16)
        # The real previous sample goes through SQLite as JSON.
        self.previous = json.loads(json.dumps(dict(procs=procs, cpu_totals=totals, clock=now)))
        return {n: u.get("observed_cpus") for n, u in usage.items()}

    def test_wait_lags_exit_without_recharging_old_cpu(self):
        self.sample({"1": proc(10), "2": proc(800, 50)})
        self.assertEqual(self.sample({"1": proc(11)}), {"run": 1})
        self.assertEqual(self.sample({"1": proc(12, 853)}), {"run": 4})
        self.assertEqual(self.sample({"1": proc(12, 853)}), {"run": 0})

    def test_legacy_snapshot_rebases_and_counts_only_direct_delta(self):
        old = proc(10)
        del old["child_ticks"]
        self.previous = dict(procs={"1": old}, clock=1)
        self.assertEqual(self.sample({"1": proc(12, 900)}), {"run": 2})
        self.assertEqual(self.sample({"1": proc(13, 905)}, elapsed=2), {"run": 3})

    def test_only_matching_live_markers_allow_cpu_measurement(self):
        for item in [proc(1), proc(2, start="12"), proc(3, nonce="retry", start="12"),
                     proc(2, nonce="retry", start="12")]:
            self.assertEqual(self.sample({"1": item}), {item["nonce"]: None})
        self.assertEqual(self.sample({"2": proc(3, nonce="retry", start="12")}), {"retry": None})
        self.assertEqual(self.sample({"2": proc(4, nonce="retry", start="12")}, elapsed=0), {"retry": None})
        self.assertEqual(self.sample({"9": dict(gpu_nonce="run")}, {"run": ([2, "3"], 400)}), {})

    def test_unphysical_jump_rebases_once_and_runs_are_independent(self):
        self.sample({"1": proc(3), "2": proc(4, nonce="b")})
        self.assertEqual(self.sample({"1": proc(4, 200), "2": proc(4, 5, nonce="b")}),
                         {"run": 1, "b": 5})
        self.assertEqual(self.sample({"1": proc(4, 202)}), {"run": 2})

    def test_adopted_child_cpu_moves_to_supervisor_without_its_own_usage(self):
        def reaper(waited, start="15"):
            fields = ["0"] * 22
            fields[11:15] = ["6000", "12000", str(waited * HZ - 10), "10"]
            fields[19] = start
            with patch.object(probe, "stat_fields", return_value=fields):
                return probe.supervisor_counters({"run": 42})

        direct = {"1": proc(1)}
        self.assertEqual(self.sample(dict(direct, **{"2": proc(7, 1)}), reaper(20)), {"run": None})
        self.assertEqual(self.sample(direct, reaper(31)), {"run": 3})
        self.assertEqual(self.sample(direct, reaper(35)), {"run": 4})
        self.assertEqual(self.sample(direct, reaper(40, start="16")), {"run": 0})
        with patch.object(probe, "stat_fields", side_effect=ProcessLookupError):
            self.assertEqual(probe.supervisor_counters({"run": 42}), {})
        self.assertEqual(self.sample(direct), {"run": 0})
