from itertools import combinations
import random
import unittest

from gpu_turbo.kernel import request_mib
from .simulator import DRIVER_RESERVED_MIB, Simulator, job


def scenario(seed):
    rng = random.Random(seed)
    count = rng.randint(1, 5)
    allowed = sorted(rng.sample(range(count), rng.randint(1, count)))
    total = rng.choice([16384, 24576, 32768])
    foreign = {t: [rng.choice([0, 256, total // 3, total // 2]) for _ in range(count)] for t in [0, 3, 6]}
    foreign[9] = [0] * count
    policy = dict(gpus_allowed=allowed, reserve_empty=rng.randint(0, len(allowed)),
                  reserve_patience_s=rng.randint(1, 6), starvation_after_s=rng.randint(1, 4),
                  squeeze_foreign=rng.choice([False, True]), vram_margin_mib=rng.choice([256, 512]),
                  foreign_headroom_mib=rng.choice([256, 2048]), settle_min_s=1, settle_window_s=2)
    sim = Simulator([total] * count, policy, ncores=rng.randint(4, 12), external=foreign)
    for i in range(rng.randint(10, 22)):
        kind = rng.choice(["cpu", "exclusive", "range", "elastic", "light", "normal"])
        n = rng.randint(1, len(allowed))
        gpus = (0, 0) if kind == "cpu" else (1, n) if kind == "range" else (1, 1)
        if kind == "exclusive" and rng.randrange(2):
            gpus = (n, n)
        request = rng.choice([1500, total // 4, total // 2])
        spec = job("j%02d" % i, None if kind in ["elastic", "exclusive"] else request, gpus,
                   project="p%d" % rng.randrange(3), enqueued_at=rng.randrange(9),
                   profile="model%d" % rng.randrange(4), exclusive=kind == "exclusive", light=kind == "light",
                   cpus=rng.randint(1, 2), mem_mib=rng.choice([0, 1024, 16384]), priority=rng.choice([50, 80]))
        oom = 2 if kind in ["light", "normal"] and rng.randrange(4) == 0 else None
        sim.submit(spec, duration=rng.randint(3, 9), curve=(0, 300, rng.choice([400, 1200, 1500])), oom_at=oom)
    return sim


class ScenarioTests(unittest.TestCase):
    def test_a14_seeded_safety_and_progress(self):
        seen = set()
        for seed in range(200):
            with self.subTest(seed=seed):
                sim = scenario(seed)
                # 外部撤走、所有任务到达且过耐心期后，串行跑完所有尝试就是保守的完成时间。
                last_arrival = max(j["enqueued_at"] for j in sim.jobs.values())
                work = sum(p["duration"] + (p["oom_at"] or 0) for p in sim.programs.values())
                deadline = max(max(sim.external), last_arrival + sim.policy["reserve_patience_s"]) + work + 1
                for now in range(deadline + 1):
                    sim.step(now, lambda s, r: self.audit(s, r, seen))
                    if all(j["state"] in ("succeeded", "oom") for j in sim.jobs.values()):
                        break
                else:
                    self.fail("unfinished: " + str({k: j["state"] for k, j in sim.jobs.items()
                                                    if j["state"] not in ("succeeded", "oom")}))
        self.assertTrue({"drain", "extra", "reserve", "exclusive", "retry"} <= seen)

    def audit(self, sim, decisions, seen):
        policy = sim.policy
        external = sim.external[max(t for t in sim.external if t <= sim.now)]
        free, taken, exclusive, empty_free = {}, {}, set(), {}
        for card in sim.hardware:
            i = card["index"]
            leases = [l for l in sim.leases if l["gpu_index"] == i]
            debt = sum(max(0, l["reserved_mib"] - sim.usage(l["job"])) for l in leases)
            margin = policy["vram_margin_mib"]
            if external[i] > policy["clean_threshold_mib"]:
                margin += policy["foreign_headroom_mib"]
            free[i] = card["free_mib"] - debt - margin
            taken[i] = len(leases)
            empty_free[i] = sim.totals[i] - DRIVER_RESERVED_MIB - external[i] - margin
            if any(l["exclusive"] for l in leases):
                exclusive.add(i)
        # 小场景可以穷举整组卡：先验算原组能否保留，再比较各组要排走的预留总量。
        drains = {}
        for owner in set(sim.drains.values()):
            spec = sim.jobs[owner]
            if spec["state"] != "queued":
                continue
            res = spec["res"]
            need = res["vram_mib"]
            history = sim.profiles.get(spec["profile"], {}).get("peaks")
            if need is None and history and not res["exclusive"]:
                need = (max(history) * 115 + 99) // 100 + 512
            may_share_ext = (need is not None and not res["exclusive"] and not spec["retry_gpu_uuid"]
                             and policy["squeeze_foreign"])
            choices = []
            for group in combinations(policy["gpus_allowed"], res["gpus"][0]):
                if not may_share_ext and any(external[i] > policy["clean_threshold_mib"] for i in group):
                    continue
                if any(empty_free[i] < (need if need is not None else
                       0 if res["exclusive"] else sim.totals[i] / 2) for i in group):
                    continue
                kept = all(sim.drains.get("GPU-%d" % i) == owner for i in group)
                cost = sum(l["reserved_mib"] for l in sim.leases if l["gpu_index"] in group)
                choices.append((not kept, cost, group))
            if choices:
                drains = dict.fromkeys(min(choices)[2], owner)
        if drains:
            seen.add("drain")
        for extra in [False, True]:
            for grant in decisions["grants"]:
                jid = grant["job"]
                spec = sim.jobs[jid]
                n, m = spec["res"]["gpus"]
                leases = grant["leases"]
                self.assertTrue(n <= len(leases) <= m)
                self.assertEqual(len(leases), len({l["gpu_uuid"] for l in leases}))
                if spec.get("retry_gpu_uuid"):
                    seen.add("retry")
                for lease in (leases[n:] if extra else leases[:n]):
                    i = lease["gpu_index"]
                    clean = [k for k in policy["gpus_allowed"] if not taken[k] and free[k] >= 0
                             and external[k] <= policy["clean_threshold_mib"] and drains.get(k, jid) == jid]
                    self.assertIn(i, policy["gpus_allowed"])
                    self.assertEqual(drains.get(i, jid), jid)
                    self.assertNotIn(i, exclusive)
                    if lease["exclusive"]:
                        self.assertIn(i, clean)
                        exclusive.add(i)
                        seen.add("exclusive")
                    if extra:
                        self.assertIn(i, clean)
                        self.assertGreater(len(clean), policy["reserve_empty"])
                        seen.add("extra")
                    elif i in clean and len(clean) <= policy["reserve_empty"]:
                        self.assertGreaterEqual(sim.now - spec["arrived_at"], policy["reserve_patience_s"])
                        seen.add("reserve")
                    reserved = lease["reserved_mib"]
                    self.assertGreaterEqual(free[i], reserved)
                    if spec["res"]["vram_mib"] is not None:
                        self.assertGreaterEqual(reserved, spec["res"]["vram_mib"])
                    if lease["exclusive"] or request_mib(spec, sim.profiles) is None:
                        self.assertEqual(reserved, free[i])
                    free[i] -= reserved
                    taken[i] += 1
                if not extra and jid in drains.values():
                    drains.clear()
        self.assertLessEqual(len(set(decisions["drains"].values())), 1)
