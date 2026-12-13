import json
import os
import unittest
from unittest.mock import patch

from gpu_turbo.node import probe


HZ = os.sysconf("SC_CLK_TCK")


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
