import unittest

from gpu_turbo.kernel import account_host, schedule
from .simulator import POLICY, job


G = 1024
CPU = dict(ncores=128, busy=1, busy_ema=1)


def run(jobs, total=100 * G, available=90 * G, now=100, policy=POLICY, **mem):
    state = dict(jobs=jobs, profiles={}, last_grant_at={})
    raw = dict(total_mib=total, available_mib=available, **mem)
    snap = account_host(CPU, raw, jobs, policy, now)
    return snap["mem"], schedule(state, dict(snap, gpus=[]), policy, now)


def batch(name, size, **kw):
    return job(name, gpus=(0, 0), mem_mib=size, **kw)


def active(name, size, rss, start=1, **kw):
    return batch(name, size, state="running", started_at=start,
                 observed_cpus=0, observed_rss_mib=rss, **kw)


class MemoryGuard(unittest.TestCase):
    def test_cgroup_reserves_future_growth_alongside_other_processes(self):
        # A 60G job uses 10G, other processes use 15G and file cache uses 5G.
        # Both 20G of static headroom and 50G of immediate room look ample,
        # but only 5G can be granted if the job later needs all 60G.
        live = active("grow", 60*G, 10*G)
        mem, decision = run([live, batch("too-large", 6*G), batch("fits", 5*G)],
                            cgroup_limit_mib=80*G, cgroup_free_mib=50*G, cgroup_growth_mib=55*G)
        self.assertEqual(mem["free_mib"], 5*G)
        self.assertEqual([g["job"] for g in decision["grants"]], ["fits"])
        self.assertIn("cgroup", decision["queue"]["too-large"]["blocked_reason"])

    def test_cgroup_bounds_full_commitments_and_immediate_room(self):
        policy = dict(POLICY, mem_limit_mib=350*G, mem_reserve_mib=8*G)
        jobs = [active("late-growth", 375*G, 100*G), batch("next", 1)]
        host = dict(total=515601, available=350*G, policy=policy)
        mem, plan = run(jobs, **host)
        self.assertEqual(mem["free_mib"], 180)
        self.assertTrue(plan["grants"])
        mem, plan = run(jobs, cgroup_limit_mib=375*G, cgroup_free_mib=140*G, **host)
        self.assertEqual((mem["commit_limit_mib"], mem["free_mib"]), (375*G, 0))
        self.assertFalse(plan["grants"])
        self.assertIn("cgroup", plan["queue"]["next"]["blocked_reason"])
        mem, plan = run([batch("one", 8*G), batch("two", 8*G)],
                        cgroup_limit_mib=375*G, cgroup_free_mib=12*G, **host)
        self.assertEqual(mem["free_mib"], 12*G)
        self.assertEqual(len(plan["grants"]), 1)
        self.assertFalse(run([batch("zero", 0)], cgroup_limit_mib=375*G, cgroup_free_mib=-1, **host)[1]["grants"])

    def test_delayed_growth_cannot_oversell_physical_ram(self):
        jobs = [active("first", 44*G, G), active("second", 44*G, G)]
        mem, result = run(jobs + [batch("small", 2*G), batch("more", 1, enqueued_at=1)],
                          available=98*G)
        self.assertEqual(mem["committed_mib"], 88*G)
        self.assertEqual(mem["commit_limit_mib"], 90*G)
        self.assertEqual(mem["free_mib"], 2*G)
        self.assertEqual([g["job"] for g in result["grants"]], ["small"])
        self.assertIn("RAM", result["queue"]["more"]["blocked_reason"])

    def test_external_memory_and_bounded_lending(self):
        jobs = [active("first", 50*G, 10*G)]
        m, decision = run(jobs + [batch("fits", 10*G)], available=55*G)
        self.assertEqual(m["elastic_unused_mib"], 5*G)
        self.assertEqual(m["reserved_unused_mib"], 35*G)
        self.assertEqual(m["managed_mib"], 45*G)
        self.assertEqual(m["free_mib"], 10*G)
        self.assertEqual(len(decision["grants"]), 1)
        jobs[0]["res"]["fixed_mem"] = True
        m, decision = run(jobs + [batch("fits", 10*G)], available=55*G)
        self.assertEqual(m["free_mib"], 5*G)
        self.assertFalse(decision["grants"])

    def test_large_starts_are_staggered_without_stalling_small_jobs(self):
        big = batch("big", 42*G)
        other = batch("other", 42*G, enqueued_at=1)
        small = batch("small", G, enqueued_at=2)
        m, d = run([big, other, small], total=386582, available=330*G)
        self.assertEqual([g["job"] for g in d["grants"]], ["big", "small"])
        self.assertIn("RAM", d["queue"]["other"]["blocked_reason"])
        live = active("big", 42*G, 100, start=75)
        self.assertFalse(run([live, other], total=386582, available=330*G)[1]["grants"])
        self.assertTrue(run([live, other], total=386582, available=330*G, now=105)[1]["grants"])
        starting = dict(live, state="starting", started_at=None, granted_at=98)
        self.assertFalse(run([starting, other], total=386582, available=330*G)[1]["grants"])

    def test_overruns_and_unmeasured_jobs_count_and_oversold_legacy_drains(self):
        live = [active("one", 40*G, G), active("two", 20*G, 50*G), active("zero", 0, 2*G)]
        missing = active("three", 3*G, None)
        m, d = run(live + [missing, batch("next", 0)], available=47*G)
        self.assertEqual(m["committed_mib"], 95*G)
        self.assertLess(m["free_mib"], 0)
        self.assertFalse(d["grants"])
        self.assertTrue(run(live[1:] + [batch("next", G)], available=47*G)[1]["grants"])

    def test_pressure_and_recent_oom_pause_even_unpriced_jobs(self):
        for kwargs in [dict(available=10*G), dict(available=14*G, psi_full_avg10=8),
                       dict(oom_until=101)]:
            m,d = run([batch("free", 0)], **kwargs)
            self.assertLessEqual(m["free_mib"], 0)
            self.assertFalse(d["grants"])
            self.assertIn("RAM", d["queue"]["free"]["blocked_reason"])
        self.assertTrue(run([batch("free", 0)], oom_until=100)[1]["grants"])

    def test_manual_reserve_and_soft_limit_both_survive(self):
        p = dict(POLICY, mem_reserve_mib=16*G, mem_limit_mib=48*G)
        live = active("one", 45*G, 40*G)
        m, d = run([live, batch("three", 9*G)], available=60*G, policy=p)
        self.assertEqual(m["limit_free_mib"], 8*G)
        self.assertEqual(m["free_mib"], 8*G)
        self.assertFalse(d["grants"])
        m, d = run([live, batch("one-more", G)], available=21*G, policy=p)
        self.assertLessEqual(m["free_mib"], 0)
        self.assertFalse(d["grants"])
