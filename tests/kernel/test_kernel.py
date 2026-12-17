import json
from pathlib import Path
import time
import unittest

from gpu_turbo.kernel import (account_gpus, account_host, candidates, claim_expired, classify,
                              cpu_sample, dependency_action, exit_state, extra_cards, mark_capped, parse_gpus,
                              oom_outcome, parse_meminfo, parse_stat, record_peak, run_actions, schedule)
from .simulator import POLICY, Simulator, job


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


class KernelTests(unittest.TestCase):
    def test_soft_gpu_cpus_and_starvation(self):
        sim = Simulator([24576] * 2)
        snap = sim.snapshot()
        snap["cpu"]["free"] = 5.919015063200991
        jobs = [job("hard", cpus=8), job("first", cpus=None, enqueued_at=1),
                job("second", cpus=8, default_cpus=True, enqueued_at=2)]
        state = dict(jobs=jobs, profiles={}, last_grant_at={})
        result = schedule(state, snap, sim.policy, 3)
        self.assertEqual([(g["job"], g["cpus"]) for g in result["grants"]], [("first", 5), ("second", 1)])
        self.assertEqual(result["queue"]["hard"]["blocked_reason"], "need 8.0 CPUs; 5.9 free")
        jobs[0]["starving"] = True
        result = schedule(state, snap, sim.policy, 3)
        self.assertEqual(result["grants"], [])
        self.assertIn("CPUs", result["queue"]["first"]["blocked_reason"])

    def test_a1_five_hosts(self):
        expected = json.loads((FIXTURES / "expected_classes.json").read_text())
        for host, rows in expected["hosts"].items():
            def read(name):
                return (FIXTURES / host / name).read_text()
            policy = dict(POLICY)
            if host == "l40":
                policy.update(clean_threshold_mib=1536, gpus_allowed=[0, 1, 2])
            raw = parse_gpus(read("apps1.csv"), read("gpu.csv"), read("apps2.csv"), read("pmon.txt"))
            cards = account_gpus(raw, [], {}, {}, policy)
            self.assertEqual([g["index"] for g in cards], [r["index"] for r in rows])
            for card, row in zip(cards, rows):
                with self.subTest(host=host, gpu=row["index"]):
                    self.assertEqual({key: card[key] for key in row}, row)
            line, count = read("cpu.txt").splitlines()
            mem, cpu = parse_meminfo(read("meminfo.txt")), parse_stat(line, int(count))
            self.assertGreater(mem["total_mib"], mem["available_mib"])
            self.assertEqual(cpu["ncores"], int(count))
            self.assertGreater(cpu["ticks"], cpu["idle"])

    def test_conflicting_devices_and_impossible_readings_close_only_affected_cards(self):
        first = "0, GPU-a, A, 16384, 0, 16192, 0"
        other = "2, GPU-c, C, 16384, 0, 16192, 0"
        for bad in [first + "\n" + first.replace("0, GPU-a", "1, GPU-a"),
                    first + "\n" + first.replace("GPU-a", "GPU-b"),
                    first.replace("16192", "99999"), first.replace("16384", "0"),
                    first.replace(", 0, 16192", ", 512, 16192"), first[:-1] + "101"]:
            raw = parse_gpus("", bad + "\n" + other, "", "")
            cards = account_gpus(raw, [], {}, {}, POLICY)
            self.assertEqual([c["index"] for c in cards if c["healthy"]], [2])
            self.assertEqual([c["index"] for c in candidates(job("ok"), cards, {}, POLICY, 0)], [2])
        recovered, = parse_gpus("", first, "", "")
        self.assertTrue(recovered["healthy"])

    def test_zero_vram_uses_estimation_instead_of_free_leases(self):
        sim = Simulator()
        for i in range(16):
            sim.submit(job(str(i), vram=0, profile="shared"))
        first, = sim.step(0)["grants"]
        self.assertGreater(first["leases"][0]["reserved_mib"], 0)
        sim = Simulator()
        sim.profiles["known"] = {"peaks": [1000]}
        sim.submit(job("known", vram=0, profile="known"))
        self.assertEqual(sim.step(0)["grants"][0]["leases"][0]["reserved_mib"], 1662)

    def test_a2_damaged_rows_and_attribution(self):
        rows = ["0, GPU-a, X, 24000, 1120, 22400, 10", "1, GPU-b, X, 24000, 0, 23800, 0"]
        apps1 = "GPU-a, 7, 1000\nGPU-a, 8, 100\nGPU-a, 9, 50"
        apps2 = "GPU-a, 7, 1300\nGPU-a, 8, 90"
        lease = dict(job="mine", project="p", gpu_uuid="GPU-a", gpu_index=0, exclusive=False, reserved_mib=2000, observed_mib=200)
        baseline = parse_gpus(apps1, "\n".join(rows), apps2, "")
        for bad, apps in [(rows[1].replace("23800", "[N/A]"), apps1),
                          (rows[1].replace("0, 23800", "[Not Supported], 23800"), apps1),
                          ("\n�掉卡\n", apps1), (rows[1], apps1 + "\nGPU-b, 42, �")]:
            raw = parse_gpus(apps, rows[0] + "\n\n" + bad, apps2, "0 7 C -", previous=baseline)
            a, b = account_gpus(raw, [lease], {"7": {"nonce": "active"}, "8": {"nonce": "stale"}},
                                {"active": "mine"}, POLICY)
            self.assertEqual((a["class"], a["external_mib"], a["leases"][0]["observed_mib"]),
                             ("own", 120, 1000))
            self.assertIsNone(a["leases"][0]["util"])
            self.assertEqual([(x["pid"], x["used_mib"]) for x in a["external"]], [(8, 90), (9, 0)])
            self.assertEqual(b["class"], "closed")
        failed = account_gpus(parse_gpus(None, None, None, None, baseline), [lease], {}, {}, POLICY)
        self.assertEqual([g["class"] for g in failed], ["closed", "closed"])
        self.assertEqual(failed[0]["leases"], [lease])
        snap = dict(gpus=failed, cpu=dict(ncores=4, free=2), mem=dict(free_mib=4000))
        result = schedule(dict(profiles={}, last_grant_at={}, jobs=[job("gpu"), job("cpu", gpus=(0, 0))]), snap, POLICY, 0)
        self.assertEqual([g["job"] for g in result["grants"]], ["cpu"])
        self.assertIn("gpu", result["queue"])

    def test_a3_one_grant_and_replay(self):
        sim = Simulator()
        specs = [job("first", 20480), job("second", 20480)]
        status = dict(sim.snapshot(), jobs=specs, policy=sim.policy, profiles={}, last_grant_at={})
        wire = json.dumps(status)
        result = schedule(status, status, status["policy"], 0)
        self.assertEqual([g["job"] for g in result["grants"]], ["first"])
        self.assertIn("20480 MiB", result["queue"]["second"]["blocked_reason"])
        self.assertEqual(json.dumps(status), wire)
        replay = json.loads(wire)
        self.assertEqual(json.loads(json.dumps(result)), schedule(replay, replay, replay["policy"], 0))

    def test_queue_explains_each_unavailable_gpu(self):
        sim = Simulator([24576, 24576, 24576, 4096, 24576],
                        dict(gpus_allowed=[0, 1, 3, 4], reserve_empty=2),
                        external={0: [0, 24000, 0, 0, 0]})
        sim.submit(job("tenant", exclusive=True))
        sim.step(0)
        sim.submit(job("waiting", 5120, gpus=(3, 3)))
        reason = sim.step(1)["queue"]["waiting"]["blocked_reason"]
        for message in ("GPU0 exclusive job tenant", "GPU1 external use", "GPU2 disabled by policy",
                        "GPU3 3392 MiB free", "GPU4 reserved until"):
            self.assertIn(message, reason)
        self.assertNotIn("closed", reason)
        self.assertNotRegex(reason, r"-\d+ MiB")

    def test_a4_reserve_and_allowed(self):
        for priority in [50, 80]:
            sim = Simulator([24576] * 4, dict(reserve_empty=1, reserve_patience_s=5, gpus_allowed=[0, 1, 2]),
                            external={0: [0, 4096, 0, 0]})
            sim.submit(job("initial", 16000), duration=10)
            sim.step(0)
            sim.submit(job("own", 6000, priority=priority, enqueued_at=1), duration=10)
            sim.submit(job("shared", 14000, priority=priority, enqueued_at=1), duration=10)
            sim.submit(job("waiting", 18000, priority=priority, enqueued_at=1))
            result = sim.step(1)
            self.assertEqual([(g["job"], g["leases"][0]["gpu_index"]) for g in result["grants"]],
                             [("own", 0), ("shared", 1)])
            self.assertIn("waiting", sim.step(5)["queue"])
            self.assertEqual(sim.step(6)["grants"][0]["leases"][0]["gpu_index"], 2)

    def test_card_cap_limits_cards_holding_leases(self):
        sim = Simulator([24576] * 4, dict(gpu_cap=2, gpu_cap_prefer=[]))
        for i in range(6):
            sim.submit(job(str(i), 4096), duration=10)
        sim.submit(job("wide", 4096, gpus=(3, 3)), duration=10)
        result = sim.step(0)
        used = {l["gpu_index"] for g in result["grants"] for l in g["leases"]}
        self.assertEqual(used, {0, 1})
        self.assertEqual(len(result["grants"]), 6)
        reason = result["queue"]["wide"]["blocked_reason"]
        self.assertIn("GPU2 2-card cap reached", reason)
        self.assertIn("GPU3 2-card cap reached", reason)
        # A range request takes only the cards the cap still allows.
        sim = Simulator([24576] * 4, dict(gpu_cap=3, gpu_cap_prefer=[]))
        sim.submit(job("range", 4096, gpus=(1, 4)), duration=10)
        self.assertEqual(len(sim.step(0)["grants"][0]["leases"]), 3)

    def test_card_cap_opens_only_clean_cards(self):
        sim = Simulator([24576] * 3, dict(gpu_cap=2, gpu_cap_prefer=[]), external={0: [0, 8192, 0]})
        for name in ("a", "b"):
            sim.submit(job(name, 4096, light=True), duration=10)
        result = sim.step(0)
        # Light jobs would normally squeeze onto GPU1 beside the external process.
        self.assertEqual(sorted(l["gpu_index"] for g in result["grants"] for l in g["leases"]), [0, 0])
        cards = sim.snapshot()["gpus"]
        self.assertEqual([g["index"] for g in candidates(job("next", 4096, light=True), cards, {}, sim.policy, 1)],
                         [0, 2])
        sim.submit(job("pair", 4096, gpus=(3, 3)), duration=10)
        self.assertIn("GPU1 external use 8192 MiB; under the card cap only clean cards open",
                      sim.step(1)["queue"]["pair"]["blocked_reason"])
        uncapped = Simulator([24576] * 3, external={0: [0, 8192, 0]})
        cards = uncapped.snapshot()["gpus"]
        self.assertIn(1, [g["index"] for g in candidates(job("x", 4096, light=True), cards, {}, uncapped.policy, 0)])

    def test_card_cap_drains_cards_beyond_it_in_preference_order(self):
        sim = Simulator([24576] * 4)
        for i in range(3):
            sim.submit(job("big" + str(i), 20000), duration=50)
        self.assertEqual(sorted(l["gpu_index"] for g in sim.step(0)["grants"] for l in g["leases"]), [0, 1, 2])
        sim.policy.update(gpu_cap=2, gpu_cap_prefer=[2, 3])
        cards = sim.snapshot()["gpus"]
        # Keep GPU2 (preferred), then the lowest index; GPU1 drains and GPU3 stays closed to gtb.
        self.assertEqual(sorted(g["index"] for g in candidates(job("small"), cards, {}, sim.policy, 1)), [0, 2])
        sim.submit(job("small", 1024, enqueued_at=1), duration=5)
        result = sim.step(1)
        self.assertIn(result["grants"][0]["leases"][0]["gpu_index"], (0, 2))
        sim.submit(job("whole", None, exclusive=True, enqueued_at=2))
        reason = sim.step(2)["queue"]["whole"]["blocked_reason"]
        self.assertIn("GPU1 over the 2-card cap, draining", reason)
        self.assertIn("GPU3 2-card cap reached", reason)

    def extra_sim(self, external=None, floor=2, keep=(1, 2), n=6):
        extra = dict(keep_empty=list(keep), empty_s=600, cpu_max=0.85)
        sim = Simulator([24576] * n, dict(gpu_cap=floor, gpu_cap_prefer=[], gpu_cap_extra=extra),
                        ncores=64, external=external)
        for i in range(12):
            # 20 GiB jobs: one per card.
            sim.submit(job("s%02d" % i, 20000, fixed_vram=True, enqueued_at=i / 100), duration=3000)
        return sim

    def held(self, sim):
        return sorted({l["gpu_index"] for l in sim.leases})

    def run_sim(self, sim, start, stop, step=20):
        for now in range(start, stop, step):
            sim.step(now)

    def test_extra_cards_open_in_steps_and_leave_empty_cards(self):
        sim = self.extra_sim()
        self.run_sim(sim, 0, 600)
        self.assertEqual(self.held(sim), [0, 1])  # no card has been empty for 10 min yet
        result = sim.step(600)
        self.assertEqual(self.held(sim), [0, 1, 2])  # one at a time
        reason = result["queue"]["s05"]["blocked_reason"]
        self.assertIn("GPU3 3-card cap reached", reason)
        sim.step(620)
        self.assertEqual(self.held(sim), [0, 1, 2])
        self.run_sim(sim, 640, 1200)
        # The 4th card leaves two of six empty; the cap ends there.
        self.assertEqual(self.held(sim), [0, 1, 2, 3])
        self.assertEqual(sim.policy["gpu_cap_state"]["max"], 4)

    def test_extra_cards_need_enough_empty_cards_and_cpu(self):
        sim = self.extra_sim(n=4)
        self.run_sim(sim, 0, 1200)
        self.assertEqual(self.held(sim), [0, 1, 2])  # a 4th would need three cards empty
        self.assertIn("no extra card: needs 3 cards empty for 10 min, 1 now",
                      sim.step(1200)["queue"]["s05"]["blocked_reason"])
        sim = self.extra_sim(n=3)
        self.run_sim(sim, 0, 1200)
        self.assertEqual(self.held(sim), [0, 1])
        sim = self.extra_sim()
        real = sim.snapshot

        def busy(share):
            def snapshot():
                snap = real()
                snap["cpu"]["busy_ema"] = share * 64
                return snap
            return snapshot
        sim.snapshot = busy(0.9)
        self.run_sim(sim, 0, 1200)
        self.assertEqual(self.held(sim), [0, 1])
        self.assertIn("no extra card: host CPU 90% busy, must be under 85%",
                      sim.step(1200)["queue"]["s05"]["blocked_reason"])
        sim.snapshot = busy(0.5)
        sim.step(1220)
        self.assertEqual(self.held(sim), [0, 1, 2])

    def test_extra_cards_take_jobs_of_any_length(self):
        sim = self.extra_sim()
        for jid in sim.jobs:
            sim.jobs[jid]["time_limit_s"] = None
        sim.jobs["s02"]["kind"] = "reserve"
        self.run_sim(sim, 0, 1300)
        self.assertEqual(self.held(sim), [0, 1, 2, 3])
        self.assertEqual(sorted(sim.started), ["s00", "s01", "s02", "s03"])

    def test_extra_cards_drain_spares_cards_with_long_running_jobs(self):
        sim = self.extra_sim()
        cards = sim.snapshot()["gpus"]
        started = {0: [100, 5000], 1: [4000], 2: [3000, 3500, 5900], 3: [2000]}
        cards = [dict(c, leases=[dict(granted_at=t) for t in started.get(c["index"], ())],
                      external_mib=0 if c["index"] in started else 4096) for c in cards]
        state = dict(ts=5980, leased=4, short_since=5900)
        state = extra_cards(cards, sim.policy, state, dict(ncores=64, busy_ema=0), 6000)
        # GPU0 also runs a new job, but its first one has been running the longest.
        self.assertEqual(state["draining"], ["GPU-1"])  # one is enough: a 3rd card needs one empty card

    def test_extra_cards_drain_when_others_need_cards(self):
        external = {0: [0] * 6, 1300: [0, 0, 0, 0, 0, 4096], 1320: [0] * 6, 1500: [0, 0, 0, 0, 0, 4096]}
        sim = self.extra_sim(external=external)
        self.run_sim(sim, 0, 1500)
        self.assertEqual(self.held(sim), [0, 1, 2, 3])
        self.assertEqual(sim.policy["gpu_cap_state"]["draining"], [])  # a 20 s blip drains nothing
        self.run_sim(sim, 1500, 1560)
        self.assertEqual(sim.policy["gpu_cap_state"]["draining"], [])
        sim.step(1560)
        # GPU3 opened last, at 660 s, for a 3000 s job.
        self.assertEqual(sim.policy["gpu_cap_state"]["draining"], ["GPU-3"])
        sim.external[1600] = [0] * 6  # the shortage ends, the drain goes on
        self.run_sim(sim, 1580, 3000)
        self.assertEqual(sim.policy["gpu_cap_state"]["draining"], ["GPU-3"])
        self.run_sim(sim, 3000, 3100)  # GPU0 and GPU1 finish, which brings gtb back to the base cap
        self.assertEqual(sim.policy["gpu_cap_state"]["draining"], [])
        self.assertLessEqual(len(self.held(sim)), 3)

    def test_extra_cards_drain_stops_at_the_base_cap(self):
        taken = [0, 0, 0, 0, 4096, 4096]
        sim = self.extra_sim(external={0: [0] * 6, 1200: taken})
        for i in range(2, 12):
            sim.programs["s%02d" % i]["duration"] = 6000

        def settled():
            state = sim.policy["gpu_cap_state"]
            return len(self.held(sim)), len(state["draining"]), state["cap"]
        self.run_sim(sim, 0, 1300)
        self.assertEqual(settled(), (4, 1, 3))  # giving back one leaves the one empty card a 3rd card needs
        self.run_sim(sim, 1300, 3040)
        # GPU0 and GPU1 finished at 3000 s, which ended the drain of GPU3 at the base cap. Both must stay
        # empty for 10 min before one is taken again.
        self.assertEqual(settled(), (2, 0, 2))
        self.run_sim(sim, 3040, 3700)
        self.assertEqual(settled(), (3, 0, 3))
        sim.external[3700] = [0, 4096, 0, 0, 4096, 4096]  # others take the last empty card
        self.run_sim(sim, 3700, 3800)
        self.assertEqual(settled(), (3, 1, 2))
        for now in range(3800, 60000, 20):
            sim.step(now)
            if sim.jobs["s11"]["state"] == "queued":
                self.assertGreaterEqual(settled()[0] - settled()[1], 2)
        self.assertEqual([j["state"] for j in sim.jobs.values()], ["succeeded"] * 12)

    def test_extra_cards_count_unreadable_cards_as_taken_and_lose_stale_state(self):
        sim = self.extra_sim()
        cards = sim.snapshot()["gpus"]
        cpu = dict(ncores=64, busy_ema=0)
        state = extra_cards(cards, sim.policy, {}, cpu, 0)
        self.assertEqual(len(state["ready"]), 0)
        state = extra_cards(cards, sim.policy, dict(state, ts=590), cpu, 600)
        self.assertEqual(len(state["ready"]), 6)
        blind = [dict(c, healthy=False, external_mib=None) for c in cards]
        self.assertEqual(extra_cards(blind, sim.policy, state, cpu, 602)["ready"], [])
        self.assertEqual(extra_cards(cards, sim.policy, state, cpu, 900)["ready"], [])

    def test_lowering_below_the_held_cards_drains_down_to_the_highest_cap(self):
        sim = Simulator([24576] * 4)
        for i in range(3):
            sim.submit(job("big" + str(i), 20000), duration=5000)
        sim.step(0)
        sim.policy.update(gpu_cap=1, gpu_cap_prefer=[2, 3], gpu_cap_extra=dict(
            keep_empty=[1], empty_s=600, cpu_max=0.85))
        self.run_sim(sim, 1, 70)
        # All three started together, so the preferred GPU2 is kept, and with it the lower index.
        self.assertEqual(sim.policy["gpu_cap_state"]["draining"], ["GPU-1"])
        sim.submit(job("next", 1024, enqueued_at=70), duration=5000)
        result = sim.step(81)
        self.assertIn(result["grants"][0]["leases"][0]["gpu_index"], (0, 2))

    def share_sim(self, external, cap=2, n=4, extra=None, vram=4000, total=24576, jobs=12, **share):
        policy = dict(gpu_cap=cap, gpu_cap_prefer=[], clean_threshold_mib=256,
                      gpu_cap_share=dict(dict(ours=0.2, others=0.6, steady_s=600), **share))
        if extra is not None:
            policy["gpu_cap_extra"] = dict(keep_empty=list(extra), empty_s=600, cpu_max=1)
        sim = Simulator([total] * n, policy, ncores=64, external=external)
        for i in range(jobs):
            sim.submit(job("s%02d" % i, vram, fixed_vram=True, enqueued_at=i / 100, arrived_at=0), duration=9000)
        return sim

    def per_card(self, sim):
        return {i: sum(l["gpu_index"] == i for l in sim.leases) for i in self.held(sim)}

    def test_share_opens_used_cards_only_below_the_base_cap(self):
        # 4000 MiB jobs: 20% of a 24 GiB card holds one of them beside others.
        sim = self.share_sim({0: [2000, 3000, 2000, 2000]})
        result = sim.step(0)
        self.assertEqual(result["grants"], [])
        self.assertIn("GPU0 memory of others changed within 10 min", result["queue"]["s00"]["blocked_reason"])
        self.run_sim(sim, 20, 600)
        self.assertEqual(self.held(sim), [])
        result = sim.step(600)
        self.assertEqual(self.per_card(sim), {0: 1, 1: 1})
        reason = result["queue"]["s05"]["blocked_reason"]
        self.assertIn("GPU0 beside others gtb holds up to 4915 MiB, 915 left", reason)
        self.assertIn("GPU2 2-card cap reached", reason)
        # The same share of a larger card takes more of the same jobs.
        sim = self.share_sim({0: [2000] * 4}, total=49140)
        self.run_sim(sim, 0, 620)
        self.assertEqual(self.per_card(sim), {0: 2, 1: 2})

    def test_share_prefers_clean_cards_then_the_least_busy_used_card(self):
        sim = self.share_sim({0: [2000, 0, 2000, 2000]})
        self.run_sim(sim, 0, 620)
        self.assertEqual(self.held(sim), [0, 1])  # GPU1 at once, GPU0 only when no clean card was left
        self.assertEqual(sim.started[:5], ["s00", "s01", "s02", "s03", "s04"])
        self.assertEqual(self.per_card(sim), {0: 1, 1: 5})
        sim = self.share_sim({0: [2000, 0, 2000, 2000]})
        self.run_sim(sim, 0, 600)
        cards = sim.snapshot()["gpus"]
        for card, util in zip(cards, (90, 90, 40, 70)):
            card["util"] = util
        sim.policy["gpu_share_state"]["ts"] = 600
        order = [c["index"] for c in candidates(job("new", 1000), cards, {}, sim.policy, 600)]
        self.assertEqual(order, [2, 1])  # one more card, the least busy, then what gtb already holds
        order = [c["index"] for c in candidates(job("new", 1000, light=True), cards, {}, sim.policy, 600)]
        self.assertEqual(order, [1, 2])

    def test_share_waits_for_steady_use_and_leaves_crowded_cards(self):
        grows = {0: [2000, 15000, 2000, 0], 300: [2000, 15000, 4000, 0], 660: [2000, 15000, 4000, 0]}
        sim = self.share_sim(grows, cap=4)
        sim.policy["gpus_allowed"] = [0, 1, 2]
        self.run_sim(sim, 0, 620)
        self.assertEqual(self.held(sim), [0])
        reason = sim.step(620)["queue"]["s05"]["blocked_reason"]
        self.assertIn("GPU1 others hold 61% of the card, over 60%", reason)
        self.assertIn("GPU2 memory of others changed within 10 min", reason)
        self.run_sim(sim, 640, 920)
        self.assertEqual(self.held(sim), [0, 2])
        # On a card gtb already holds, only its own share counts.
        cards = [dict(c, external_mib=16000) if c["index"] == 2 else c for c in sim.snapshot()["gpus"]]
        self.assertEqual(sorted(c["index"] for c in candidates(job("fits", 900), cards, {}, sim.policy, 920)), [0, 2])
        self.assertEqual(candidates(job("over", 1000), cards, {}, sim.policy, 920), [])
        # Only a long gap in the record starts the wait anew.
        for steps, held in (((0, 700), []), ((0, 290, 580, 620), [0, 1])):
            sim = self.share_sim({0: [2000] * 4})
            for now in steps:
                sim.step(now)
            self.assertEqual(self.held(sim), held)

    def test_share_also_limits_cards_that_others_enter_later(self):
        sim = self.share_sim({0: [0, 0, 0, 0], 100: [1000, 0, 0, 0]}, cap=1)
        sim.policy["gpus_allowed"] = [0]
        sim.step(0)
        self.assertEqual(self.per_card(sim), {0: 5})
        for name in ("s00", "s01"):
            sim.programs[name]["duration"] = 50
        self.run_sim(sim, 120, 900)
        self.assertEqual(self.per_card(sim), {0: 3})  # freed room stays free, running jobs stay
        for name in ("s02", "s03", "s04"):
            sim.programs[name]["duration"] = 50
        sim.step(900)
        self.assertEqual(self.per_card(sim), {0: 1})

    def test_share_keeps_unknown_whole_and_wide_jobs_on_clean_cards(self):
        sim = self.share_sim({0: [2000] * 4}, cap=3)
        sim.jobs.clear()
        for spec in (job("unknown", None), job("whole", 1000, exclusive=True), job("wide", 1000, gpus=(2, 2))):
            sim.submit(spec, duration=10)
        self.run_sim(sim, 0, 1300)
        self.assertEqual(sim.started, [])
        for name in ("unknown", "whole", "wide"):
            self.assertIn("GPU0 only one-card jobs with a known size run beside others",
                          sim.jobs[name]["blocked_reason"])
        self.assertFalse(sim.drains)

    def test_share_with_extra_cards_opens_only_clean_cards_above_the_base_cap(self):
        sim = self.share_sim({0: [2000, 2000, 2000, 0, 0, 0]}, cap=4, n=6, extra=(1, 1), jobs=30)
        sim.policy["reserve_empty"] = 2  # `keep_empty` replaces it
        sim.step(0)
        self.assertEqual(self.held(sim), [3, 4, 5])
        self.run_sim(sim, 20, 1400)
        self.assertEqual(self.held(sim), [0, 3, 4, 5])  # one used card up to the base cap, no more
        state = sim.policy["gpu_cap_state"]
        self.assertEqual((state["cap"], state["max"], state["shared"]), (4, 6, 1))
        # Without a card to leave empty the last clean one may be opened too.
        for keep, held in (((0,), [0, 1, 2, 3]), ((1,), [0, 1, 2])):
            sim = self.share_sim({0: [0] * 4}, cap=3, extra=keep, vram=20000)
            self.run_sim(sim, 0, 1400)
            self.assertEqual(self.held(sim), held)

    def test_share_gives_back_a_card_that_becomes_empty(self):
        sim = self.share_sim({0: [0] * 6}, cap=2, n=6, extra=(1, 1))
        cards = sim.snapshot()["gpus"]
        started = {0: 100, 1: 200, 2: 300, 3: 400}
        cards = [dict(c, leases=[dict(granted_at=started[c["index"]])] if c["index"] in started else [],
                      external_mib=4096 if c["index"] in (3, 4, 5) else 0) for c in cards]
        state = extra_cards(cards, sim.policy, dict(ts=5980, leased=4, short_since=5900),
                            dict(ncores=64, busy_ema=0), 6000)
        self.assertEqual(state["draining"], ["GPU-2"])  # GPU3 started later, but others use it too

    def test_share_shows_what_jobs_can_get_beside_others(self):
        sim = self.share_sim({0: [2000, 2000, 2000, 2000]})
        self.run_sim(sim, 0, 620)
        shown = {c["index"]: (c["class"], c["sched_free_mib"])
                 for c in mark_capped(sim.snapshot()["gpus"], sim.policy)}
        self.assertEqual(shown, {0: ("ext", 915), 1: ("ext", 915), 2: ("closed", shown[2][1]),
                                 3: ("closed", shown[3][1])})

    def test_a5_candidate_order(self):
        sim = Simulator([24576] * 6, dict(reserve_empty=1, reserve_patience_s=2))
        cards = sim.snapshot()["gpus"]
        for i, used, util in [(1, 2500, 15), (2, 1000, 15), (3, 1000, 10)]:
            lease = dict(reserved_mib=used, observed_mib=0, exclusive=False)
            cards[i] = classify(dict(cards[i], leases=[lease], util=util), sim.policy)
        cards[4] = classify(dict(cards[4], external_mib=2048, free_mib=20000), sim.policy)
        cases = [(job("normal"), [0, 3, 1, 2, 4, 5]), (job("light", light=True), [3, 1, 2, 4, 0, 5]),
                 (job("whole", exclusive=True), [0, 5]), (job("unknown", None), [0, 3, 1, 2, 4, 5]),
                 (job("retry", retry_gpu_uuid="GPU-3"), [0, 1, 2, 5])]
        for spec, order in cases:
            with self.subTest(job=spec["id"]):
                self.assertEqual([g["index"] for g in candidates(spec, cards, {}, sim.policy, 2)], order)
        self.assertEqual([g["index"] for g in candidates(job("pack"), cards, {}, sim.policy, 2, pack=True)],
                         [3, 1, 2, 4, 0, 5])

    def test_a6_starvation_and_drain(self):
        sim = Simulator(policy=dict(starvation_after_s=3))
        sim.submit(job("resident", 8000), duration=8)
        sim.step(0)
        sim.submit(job("big", None, exclusive=True, enqueued_at=1), duration=3)
        sim.submit(job("second-big", None, exclusive=True, enqueued_at=2), duration=3)
        for now in range(1, 9):
            sim.submit(job("short-" + str(now), project="new-" + str(now), enqueued_at=now,
                           priority=20 if now <= 4 else 80),
                       duration=2)
            result = sim.step(now)
            if now == 1:
                self.assertEqual(result["queue"]["big"]["skipped_since"], 1)
            if now == 3:
                self.assertFalse(result["queue"]["big"]["starving"])
            if 4 <= now < 8:
                self.assertEqual(result["drains"], {"GPU-0": "big"})
                self.assertTrue(result["queue"]["big"]["starving"])
                self.assertFalse(result["queue"]["second-big"]["starving"])
            if 4 < now < 8:
                self.assertFalse(result["grants"])
        self.assertEqual([g["job"] for g in result["grants"]], ["big"])

    def test_a6_sticky_drain_reselection(self):
        sim = Simulator([24576] * 3, external={0: [0, 0, 0], 3: [0, 3000, 0]})
        for i, size in enumerate([6000, 2000, 3000]):
            sim.submit(job(str(i), size), duration=6)
        sim.step(0)
        sim.submit(job("large", None, (2, 2), exclusive=True, starving=True, skipped_since=0))
        self.assertEqual(sim.step(1)["drains"], {"GPU-1": "large", "GPU-2": "large"})
        sim.drains = {"GPU-0": "large", "GPU-1": "large"}
        self.assertEqual(sim.step(1)["drains"], {"GPU-0": "large", "GPU-1": "large"})
        self.assertEqual(sim.step(3)["drains"], {"GPU-0": "large", "GPU-2": "large"})
        granted = sim.step(6)["grants"][0]
        self.assertEqual([l["gpu_index"] for l in granted["leases"]], [0, 2])

    def test_a7_array_and_project_rotation(self):
        sim = Simulator(policy=dict(starvation_after_s=1))
        for i in range(100):
            sim.submit(job("a-%02d" % i, 20000, project="A"), duration=1)
        sim.step(0)
        for now in range(1, 8):
            sim.submit(job("b-%02d" % now, 20000, project="B", enqueued_at=now), duration=1)
            result = sim.step(now)
            self.assertEqual(sim.jobs[result["grants"][0]["job"]]["project"], "B" if now % 2 else "A")
            self.assertTrue(all(q["skipped_since"] is None and not q["starving"]
                                for q in result["queue"].values()))

    def test_a7_equal_requests_can_pass_without_starvation(self):
        sim = Simulator(policy=dict(starvation_after_s=0), external={0: [4000]})
        sim.submit(job("a-retry", 2000, retry_gpu_uuid="GPU-0"))
        sim.submit(job("b-ordinary", 2000))
        result = sim.step(0)
        self.assertEqual([g["job"] for g in result["grants"]], ["b-ordinary"])
        self.assertIsNone(result["queue"]["a-retry"]["skipped_since"])
        self.assertFalse(result["drains"])

    def test_a8_shrink_then_profile(self):
        sim = Simulator(policy=dict(settle_min_s=2, settle_window_s=3))
        sim.submit(job("first", None, profile="train"), duration=6, curve=(4000,))
        granted = sim.step(0)["grants"][0]["leases"][0]
        self.assertEqual(granted["reserved_mib"], 24576 - 192 - 512)
        self.assertTrue(granted["elastic"])
        sim.submit(job("second", 8000, enqueued_at=1), duration=10)
        for now in [1, 2, 3]:
            self.assertIn("second", sim.step(now)["queue"])
        self.assertEqual(sim.step(4)["grants"][0]["leases"][0]["gpu_index"], 0)
        self.assertEqual(sim.leases[0]["reserved_mib"], 4512)
        sim.submit(job("next", None, profile="train", enqueued_at=6))
        grant = sim.step(6)["grants"][0]["leases"][0]
        self.assertEqual(sim.profiles["train"]["peaks"], [4000])
        self.assertEqual((grant["reserved_mib"], grant["elastic"]), (5112, True))

    def test_declared_elastic_overrun_readmits_a_two_gib_peer(self):
        sim = Simulator([24564])
        sim.submit(job("train", 19456), duration=1000, curve=(0, 20924, 17848))
        first, = sim.step(0)["grants"][0]["leases"]
        self.assertEqual((first["reserved_mib"], first["elastic"]), (19456, True))
        sim.submit(job("peer", 2048, enqueued_at=1))
        for now in (1, 300):
            self.assertIn("peer", sim.step(now)["queue"])
            self.assertEqual(sim.leases[0]["reserved_mib"], 24063)
        self.assertEqual([g["job"] for g in sim.step(301)["grants"]], ["peer"])
        self.assertEqual(sim.leases[0]["reserved_mib"], 21436)
        self.assertGreaterEqual(sim.before["gpus"][0]["sched_free_mib"], 2048)

    def test_repeated_settling_and_card_capacity(self):
        sim = Simulator(policy=dict(settle_min_s=1, settle_window_s=2))
        sim.submit(job("train", 15000), duration=50, curve=(0, 5000, 5000, 5000, 5500, 5500, 5500, 23000))
        sim.step(0)
        sim.step(1)
        sim.step(3)
        self.assertEqual(sim.leases[0]["reserved_mib"], 5512)
        sim.step(4)
        self.assertEqual(sim.leases[0]["reserved_mib"], 6325)
        sim.step(6)
        self.assertEqual(sim.leases[0]["reserved_mib"], 6012)
        sim.step(7)
        self.assertEqual(sim.leases[0]["reserved_mib"], sim.totals[0])
        sim.step(9)
        self.assertEqual(sim.leases[0]["reserved_mib"], 23512)

    def test_recent_history_and_current_attribution_guard_release(self):
        sim = Simulator(policy=dict(settle_min_s=1, settle_window_s=1))
        sim.profiles["training"] = dict(peaks=[10000, 7500])
        sim.submit(job("train", 21504, profile="training"), duration=100, curve=(0, 6000, 0, 5000))
        sim.step(0)
        sim.step(1)
        sim.step(2)
        self.assertEqual(sim.leases[0]["reserved_mib"], 21504)
        sim.step(3)
        self.assertEqual(sim.leases[0]["reserved_mib"], 10512)

    def test_fixed_and_protected_reservations(self):
        cases = [({}, {}, {"fixed_vram": True}), ({}, {}, {"kind": "reserve"}),
                 ({}, {}, {"exclusive": True}), ({"elastic": False}, {}, {}),
                 ({}, {"no_shrink": True}, {}), ({}, {}, {"retry_gpu_uuid": "GPU-1"})]
        for policy, profile, options in cases:
            with self.subTest(options=options, profile=profile, policy=policy):
                sim = Simulator(policy=dict(policy, settle_min_s=1, settle_window_s=1))
                sim.profiles["p/train"] = profile
                sim.submit(job("train", 21504, **options), duration=20, curve=(0, 8000, 8000, 22200))
                lease, = sim.step(0)["grants"][0]["leases"]
                self.assertFalse(lease["elastic"])
                sim.step(1)
                sim.step(2)
                self.assertEqual(sim.leases[0]["reserved_mib"], lease["reserved_mib"])
                sim.step(3)
                if options.get("fixed_vram"):
                    self.assertEqual(sim.leases[0]["reserved_mib"], 21504)
                    self.assertEqual(sim.leases[0]["observed_mib"], 22200)
                    self.assertEqual(sim.before["gpus"][0]["sched_free_mib"], 24576 - 192 - 512 - 22200)

    def test_a9_peak_oom_and_requeue(self):
        sim = Simulator(policy=dict(settle_min_s=1, settle_window_s=1))
        sim.submit(job("first", None), duration=7, curve=(1000, 1000, 1000, 18000, 1000))
        sim.submit(job("victim", 6000, enqueued_at=2), duration=4, curve=(100, 5900), oom_at=3)
        sim.step(0)
        sim.step(1)
        sim.step(2)
        sim.step(3)
        self.assertEqual(sim.before["gpus"][0]["class"], "closed")
        self.assertLess(sim.before["gpus"][0]["sched_free_mib"], 0)
        self.assertCountEqual(sim.notify_jobs, ["first", "victim"])
        sim.step(4)
        self.assertEqual(sim.notify_jobs, [])
        self.assertEqual(sim.leases[0]["reserved_mib"], 18512)
        result = sim.step(5)
        self.assertIn("victim", result["queue"])
        self.assertEqual((sim.leases[0]["reserved_mib"], sim.leases[0]["elastic"]), (24576, False))
        self.assertTrue(sim.profiles["p/first"]["no_shrink"])
        retry = sim.jobs["victim"]
        self.assertEqual((retry["res"]["vram_mib"], retry["enqueued_at"], retry["retry_gpu_uuid"]),
                         (7800, 2, "GPU-0"))
        grant = sim.step(7)["grants"][0]["leases"][0]
        self.assertEqual((grant["job"], grant["reserved_mib"], grant["elastic"]), ("victim", 7800, False))

    def test_a9_oom_alone(self):
        sim = Simulator()
        sim.submit(job("solo", None, exclusive=True), oom_at=1)
        sim.step(0)
        self.assertEqual(exit_state(1, "CUDA out of memory"), "oom")
        self.assertFalse(sim.step(1)["grants"])
        self.assertEqual(sim.jobs["solo"]["state"], "oom")

    def test_a10_cpu_and_memory(self):
        earlier = job("live", gpus=(0, 0), cpus=4, mem_mib=3000, state="running",
                      observed_cpus=1.5, observed_rss_mib=1000)
        cpu = cpu_sample(dict(ticks=0, idle=0), dict(ticks=80, idle=60, ncores=8), 2, 0.5)
        snap = account_host(cpu, dict(total_mib=16000, available_mib=10000), [earlier],
                            dict(POLICY, cpu_reserve=1, mem_reserve_mib=1000))
        # 10,000 available - 1,600 (10% floor) - 2,000 still reserved.
        self.assertEqual((snap["cpu"]["free"], snap["mem"]["free_mib"]), (2.5, 6400))
        jobs = [earlier, job("a", gpus=(0, 0), cpus=2, mem_mib=4000),
                job("b", gpus=(0, 0), cpus=1), job("c", gpus=(0, 0), cpus=0, mem_mib=4000)]
        result = schedule(dict(jobs=jobs, profiles={}, last_grant_at={}), dict(snap, gpus=[]), POLICY, 0)
        self.assertEqual(result["grants"], [dict(job="a", cpus=2, mem_mib=4000, leases=[])])
        self.assertIn("CPUs", result["queue"]["b"]["blocked_reason"])
        self.assertIn("RAM", result["queue"]["c"]["blocked_reason"])

    def test_elastic_cpus_admit_waiting_jobs_until_physical_capacity(self):
        policy = dict(POLICY, cpu_reserve=2)
        mem = dict(available_mib=160000)
        residents = [job("regular", cpus=48, state="running", started_at=1, observed_cpus=0.5),
                     job("other", cpus=52, state="running", started_at=1, observed_cpus=0.5),
                     job("fixed", fixed_cpus=True, cpus=4, state="running", started_at=1, observed_cpus=1)]
        residents[0]["res"].pop("fixed_cpus")  # Job from before the upgrade.
        waiting = [job("prep", gpus=(0, 0), cpus=8, mem_mib=65536),
                   job("next", gpus=(0, 0), cpus=8, enqueued_at=1)]
        state = dict(jobs=residents + waiting, profiles={}, last_grant_at={})
        cpu = dict(ncores=128, busy=110, busy_ema=65)
        snap = account_host(cpu, mem, state["jobs"], policy, sampled_at=40)
        self.assertEqual((snap["cpu"]["free"], snap["cpu"]["reserved_unused"], snap["cpu"]["elastic_unused"]),
                         (13, 3, 99))
        grants = schedule(state, dict(snap, gpus=[]), policy, 40)["grants"]
        self.assertEqual([(g["job"], g["cpus"]) for g in grants], [("prep", 8)])
        for busy, ema in [(125, 65), (10, 125)]:
            snap = account_host(dict(cpu, busy=busy, busy_ema=ema), mem, residents, policy, 40)
            self.assertFalse(schedule(state, dict(snap, gpus=[]), policy, 40)["grants"])

    def test_cpu_reservation_survives_startup_and_missing_measurements(self):
        cpu, mem = dict(ncores=16, busy=2, busy_ema=1), dict(available_mib=1000)
        spec = job("active", cpus=8, state="running", started_at=100, observed_cpus=0)
        def capacity(j, sample=130, host=cpu, policy=POLICY):
            return account_host(host, mem, [j], policy, sample)["cpu"]
        self.assertEqual(capacity(spec)["free"], 14)
        self.assertEqual(capacity(spec, 129)["free"], 6)
        for change in (dict(state="starting"), dict(state="orphaned"), dict(state="granted"),
                       dict(kind="reserve"), dict(started_at=None), dict(res=dict(spec["res"], fixed_cpus=True))):
            with self.subTest(change=change):
                self.assertEqual(capacity(dict(spec, **change))["reserved_unused"], 8)
        self.assertEqual(capacity(spec, policy=dict(POLICY, elastic=False))["reserved_unused"], 8)
        self.assertEqual(capacity(spec, host=dict(ncores=16, busy_ema=2))["reserved_unused"], 8)
        self.assertEqual(capacity(dict(spec, state="held"))["reserved_unused"], 0)
        del spec["observed_cpus"]
        self.assertEqual(capacity(spec)["reserved_unused"], 8)

    def test_cpu_sample_reports_latest_interval_separately(self):
        before = dict(ticks=100, idle=50)
        latest = cpu_sample(before, dict(ncores=8, ticks=180, idle=70), 2, 0.5)
        self.assertEqual(latest, dict(ncores=8, busy=6, busy_ema=4))
        self.assertNotIn("busy", cpu_sample(before, dict(before, ncores=8), 4, 0.5))

    def test_elastic_memory_frees_unused_request_under_both_host_and_soft_limit(self):
        cpu = dict(ncores=16, busy=3, busy_ema=2)
        # MemAvailable already excludes the resident 1 + 2 GiB. Only the
        # fixed job's unused 2 GiB must still be deducted.
        mem = dict(available_mib=12 * 1024)
        ordinary = job("legacy", state="running", started_at=100, observed_cpus=0,
                       mem_mib=8 * 1024, observed_rss_mib=1024, fixed_cpus=True, cpus=4)
        ordinary["res"].pop("fixed_mem")
        fixed = job("fixed", gpus=(0, 0), state="running", started_at=100, observed_cpus=0,
                    fixed_mem=True, mem_mib=4096, observed_rss_mib=2048, cpus=4)
        waiting = [job("first", gpus=(0, 0), mem_mib=6144),
                   job("second", gpus=(0, 0), mem_mib=3072, enqueued_at=1)]
        state = dict(jobs=[ordinary, fixed] + waiting, profiles={}, last_grant_at={})
        for limit, free in [(None, 8192), (11 * 1024, 6144)]:
            p = dict(POLICY, mem_reserve_mib=2048, mem_limit_mib=limit)
            before = account_host(cpu, mem, state["jobs"], p, 129.99)
            self.assertFalse(schedule(state, dict(before, gpus=[]), p, 129.99)["grants"])
            snap = account_host(cpu, mem, state["jobs"], p, 130)
            self.assertEqual(snap["cpu"]["free"], 9)
            m = snap["mem"]
            self.assertEqual((m["managed_mib"], m["reserved_unused_mib"], m["elastic_unused_mib"],
                              m["free_mib"]), (5120, 2048, 7168, free))
            if limit:
                self.assertEqual(m["limit_free_mib"], free)
            result = schedule(state, dict(snap, gpus=[]), p, 130)
            self.assertEqual([(g["job"], g["mem_mib"]) for g in result["grants"]], [("first", 6144)])
            self.assertIn("RAM", result["queue"]["second"]["blocked_reason"])
            self.assertEqual(ordinary["res"]["mem_mib"], 8192)

    def test_memory_retained_until_running_and_measured(self):
        cpu = dict(ncores=8, busy=1, busy_ema=1)
        mem = dict(available_mib=10000)
        live = job("active", state="running", started_at=10, observed_cpus=0,
                   mem_mib=8000, observed_rss_mib=1000)
        def capacity(j, at=40, policy=POLICY):
            return account_host(cpu, mem, [j], policy, at)["mem"]
        self.assertEqual(capacity(live)["free_mib"], 10000)
        for change in (dict(state="starting"), dict(state="orphaned"), dict(state="granted"),
                       dict(kind="reserve"), dict(started_at=None), dict(res=dict(live["res"], fixed_mem=True))):
            with self.subTest(change=change):
                self.assertEqual(capacity(dict(live, **change))["free_mib"], 3000)
        self.assertEqual(capacity(live, at=None)["managed_mib"], 8000)
        self.assertEqual(capacity(live, policy=dict(POLICY, elastic=False))["free_mib"], 3000)
        for inactive in ("held", "queued", "succeeded"):
            self.assertEqual(capacity(dict(live, state=inactive))["managed_mib"], 0)
        for rss in (0, None, -1, float("nan"), float("inf"), True):
            self.assertEqual(capacity(dict(live, observed_rss_mib=rss))["free_mib"], 2000)
        del live["observed_rss_mib"]
        self.assertEqual(capacity(live)["free_mib"], 2000)

    def test_memory_growth_blocks_new_grants_and_missing_sample_restores_request(self):
        p = dict(POLICY, mem_limit_mib=10000, mem_reserve_mib=1000)
        cpu = dict(ncores=8, busy=1, busy_ema=1)
        tenant = job("worker", state="running", started_at=0, observed_cpus=1, mem_mib=8000)
        other = job("next", gpus=(0, 0), mem_mib=3000)
        for rss, managed, allowed in [(1500, 1500, True), (7500, 7500, False), (11000, 11000, False),
                                      (None, 8000, False), (1200, 1200, True)]:
            live = dict(tenant) if rss is None else dict(tenant, observed_rss_mib=rss)
            state = dict(jobs=[live, other], profiles={}, last_grant_at={})
            snap = account_host(cpu, dict(available_mib=20000), state["jobs"], p, 50)
            self.assertEqual(snap["mem"]["managed_mib"], managed)
            self.assertEqual(snap["mem"]["free_mib"], 10000 - managed)
            self.assertEqual(bool(schedule(state, dict(snap, gpus=[]), p, 50)["grants"]), allowed)
        for request in (0, 512, 4096):
            live = dict(tenant, observed_rss_mib=5000, res=dict(tenant["res"], mem_mib=request))
            snap = account_host(cpu, dict(available_mib=1200), [live], p, 50)
            self.assertEqual((snap["mem"]["free_mib"], snap["mem"]["managed_mib"]), (200, 5000))

    def test_memory_soft_limit(self):
        live = job("live", gpus=(0, 0), cpus=0, mem_mib=3000, state="running", observed_rss_mib=1000)
        cpu, mem = dict(ncores=8, busy_ema=0), dict(total_mib=16000, available_mib=10000)
        self.assertNotIn("limit_mib", account_host(cpu, mem, [live], POLICY)["mem"])
        snap = account_host(cpu, mem, [live], dict(POLICY, mem_reserve_mib=1000, mem_limit_mib=6000))
        self.assertEqual({k: snap["mem"][k] for k in ("free_mib", "managed_mib", "limit_mib", "limit_free_mib")},
                         dict(free_mib=3000, managed_mib=3000, limit_mib=6000, limit_free_mib=3000))
        jobs = [live, job("a", gpus=(0, 0), cpus=0, mem_mib=2000), job("b", gpus=(0, 0), cpus=0, mem_mib=2000)]
        result = schedule(dict(jobs=jobs, profiles={}, last_grant_at={}), dict(snap, gpus=[]), POLICY, 0)
        self.assertEqual([g["job"] for g in result["grants"]], ["a"])
        self.assertIn("free under 5.9G soft limit", result["queue"]["b"]["blocked_reason"])
        big = job("live", gpus=(0, 0), cpus=0, mem_mib=6000, state="running", observed_rss_mib=1000)
        snap = account_host(cpu, mem, [big], dict(POLICY, mem_limit_mib=6000))
        jobs = [big, job("c", gpus=(0, 0), cpus=0, mem_mib=1)]
        result = schedule(dict(jobs=jobs, profiles={}, last_grant_at={}), dict(snap, gpus=[]), POLICY, 0)
        self.assertFalse(result["grants"])
        self.assertIn("RAM soft limit 5.9G reached", result["queue"]["c"]["blocked_reason"])

    def test_a11_card_counts(self):
        sim = Simulator([24576] * 2)
        sim.submit(job("flex", gpus=(1, 4)))
        self.assertEqual(len(sim.step(0)["grants"][0]["leases"]), 2)
        sim = Simulator()
        sim.submit(job("fixed", gpus=(2, 2)))
        result = sim.step(0)
        self.assertFalse(result["grants"])
        self.assertIn("2 GPU(s)", result["queue"]["fixed"]["blocked_reason"])

    def test_a11_minima_before_extras(self):
        for total, reserve in [(3, 0), (5, 1)]:
            external = [0] * total
            if reserve:
                external[-1] = 3000
            sim = Simulator([24576] * total, dict(reserve_empty=reserve, reserve_patience_s=0),
                            external={0: external})
            sim.submit(job("a-range", gpus=(1, 4)))
            sim.submit(job("b-single"))
            first, second = sim.step(0)["grants"]
            self.assertEqual([l["gpu_index"] for l in first["leases"]], [0, 2])
            self.assertEqual([l["gpu_index"] for l in second["leases"]], [1])

    def test_a12_dependencies(self):
        child = job("child", after=["a", "b"], state="held")
        for status in ["queued", "running", "orphaned"]:
            self.assertIsNone(dependency_action(child, {"a": "succeeded", "b": status}))
        for status in ["oom", "failed", "cancelled", "lost", "timeout", "expired", "released", "moved"]:
            self.assertEqual(dependency_action(child, {"a": "running", "b": status}),
                             {"state": "cancelled", "reason": "dep_failed"})
        self.assertEqual(dependency_action(child, {"a": "succeeded", "b": "succeeded"}), {"state": "queued"})

    def test_a13_claim_ttl(self):
        spec = job("reserve", kind="reserve", claim_ttl_s=10)
        self.assertFalse(claim_expired(spec, 5, None, False, 15))
        self.assertTrue(claim_expired(spec, 5, None, False, 16))
        self.assertFalse(claim_expired(spec, 5, 14, False, 23))
        self.assertTrue(claim_expired(spec, 5, 14, False, 25))
        self.assertFalse(claim_expired(spec, 5, 14, True, 100))

    def test_retry_ceiling_3090(self):
        def read(name):
            return (FIXTURES / "3090" / name).read_text()
        raw = parse_gpus(read("apps1.csv"), read("gpu.csv"), read("apps2.csv"), read("pmon.txt"))
        uuid = raw[6]["uuid"]
        leases = [dict(job=j, gpu_uuid=uuid, gpu_index=6, project="p", exclusive=False,
                       reserved_mib=size, observed_mib=0, peak_mib=0) for j, size in [("oom", 20000), ("peer", 2000)]]
        cards = account_gpus(raw, leases, {}, {}, POLICY)
        retry = oom_outcome(job("oom"), uuid, cards, {}, POLICY)["job"]
        self.assertEqual(retry["res"]["vram_mib"], 23612)
        snap = dict(gpus=account_gpus(raw, [], {}, {}, POLICY), cpu=dict(free=8, ncores=8), mem=dict(free_mib=0))
        result = schedule(dict(jobs=[retry], profiles={}, last_grant_at={}), snap, POLICY, 1)
        self.assertEqual(result["grants"][0]["leases"][0]["reserved_mib"], 23612)

    def test_probe_loss_preserves_lease_and_finishes_oom(self):
        lease = dict(job="oom", gpu_uuid="GPU-a", gpu_index=0, project="p", exclusive=False,
                     reserved_mib=2000, peak_mib=1200, observed_mib=800)
        peer = dict(lease, job="peer", profile="p/peer", shrunk=True, elastic=True)
        good = "1, GPU-b, X, 12000, 0, 11900, 0"
        for row in [None, "", "0, GPU-a, X, [N/A], [N/A], 0, 0",
                    "�, GPU-a, X, 24000, 0, 0, 0", "0, GPU-�, X, 24000, 0, 0, 0"]:
            with self.subTest(row=row):
                raw = parse_gpus("", None if row is None else row + "\n" + good, "", "")
                cards = account_gpus(raw, [lease, peer], {}, {}, POLICY)
                self.assertEqual([l for c in cards for l in c["leases"]], [lease, peer])
                self.assertEqual(next(c["class"] for c in cards if c["leases"]), "closed")
                outcome = oom_outcome(job("oom"), "GPU-a", cards, {}, POLICY)
                self.assertEqual(outcome["job"]["state"], "queued")
                recovered = parse_gpus("", "0, GPU-a, X, 24000, 0, 23900, 0", "", "")
                card, = account_gpus(recovered, outcome["leases"], {}, {}, POLICY)
                self.assertEqual((card["class"], card["leases"][0]["reserved_mib"]), ("closed", 24000))
                snap = dict(gpus=cards, cpu=dict(ncores=8, free=8), mem=dict(free_mib=0))
                result = schedule(dict(jobs=[job("cpu", gpus=(0, 0))], profiles={}, last_grant_at={}),
                                  snap, POLICY, 1)
                self.assertEqual([g["job"] for g in result["grants"]], ["cpu"])

    def test_starving_cpu_and_memory(self):
        for cpus, mem in [(8, 4), (4, 8)]:
            sim = Simulator(ncores=8, mem=8)
            sim.submit(job("resident", gpus=(0, 0), cpus=1, mem_mib=1), duration=2)
            sim.step(0)
            sim.submit(job("hungry", cpus=cpus, mem_mib=mem, starving=True, enqueued_at=1))
            sim.submit(job("small", gpus=(0, 0), cpus=1, mem_mib=1, enqueued_at=1))
            sim.submit(job("spare", gpus=(0, 0), cpus=max(0, 7 - cpus), mem_mib=max(0, 7 - mem), enqueued_at=1))
            self.assertEqual([g["job"] for g in sim.step(1)["grants"]], ["spare"])
            self.assertEqual(sim.step(2)["grants"][0]["job"], "hungry")

    def test_cpu_grant_does_not_bypass(self):
        sim = Simulator(policy=dict(starvation_after_s=0))
        sim.submit(job("resident", 20000), duration=4)
        sim.step(0)
        sim.submit(job("blocked", 20000, enqueued_at=1))
        sim.submit(job("cpu", gpus=(0, 0), enqueued_at=1))
        result = sim.step(1)
        self.assertEqual([g["job"] for g in result["grants"]], ["cpu"])
        self.assertIsNone(result["queue"]["blocked"]["skipped_since"])
        self.assertFalse(result["drains"])

    def test_pack_only_when_whole_job_blocked(self):
        for minimum, chosen in [(2, [1, 1]), (3, [0, 0])]:
            sim = Simulator([24576] * 3)
            sim.submit(job("resident", 4000), duration=6)
            sim.step(0)
            sim.submit(job("small1", 1000, priority=80))
            sim.submit(job("small2", 1000, priority=80))
            sim.submit(job("whole", None, (minimum, minimum), exclusive=True))
            grants = sim.step(1)["grants"]
            self.assertEqual([(g["job"], g["leases"][0]["gpu_index"]) for g in grants[:2]],
                             list(zip(["small1", "small2"], chosen)))

    def test_pack_2000_jobs(self):
        sim = Simulator([24576] * 10, ncores=64)
        for i in range(10):
            sim.submit(job("resident%d" % i, 11000), duration=5)
        sim.step(0)
        snap = sim.snapshot()
        jobs = [job("normal%d" % i, 20000, priority=80) for i in range(1000)]
        jobs.extend(job("whole%d" % i, None) for i in range(1000))
        start = time.perf_counter()
        result = schedule(dict(jobs=jobs, profiles={}, last_grant_at={}), snap, POLICY, 1)
        elapsed = time.perf_counter() - start
        self.assertEqual(len(result["grants"]), 10)
        self.assertLess(elapsed, 0.5)

    def test_starving_precedes_lower_share(self):
        sim = Simulator([24576] * 2)
        sim.submit(job("resident", project="busy"))
        sim.step(0)
        sim.submit(job("earlier", project="idle"))
        sim.submit(job("hungry", project="busy", starving=True, enqueued_at=1))
        self.assertEqual([g["job"] for g in sim.step(1)["grants"]], ["hungry", "earlier"])

    def test_project_share_precedes_last_grant(self):
        sim = Simulator()
        sim.submit(job("resident", 4000, project="busy"))
        sim.step(0)
        sim.last["idle"] = 1
        sim.submit(job("first", project="busy"))
        sim.submit(job("second", project="idle"))
        self.assertEqual([g["job"] for g in sim.step(2)["grants"]], ["second", "first"])

    def test_unprofiled_half_threshold(self):
        sim = Simulator([16000, 16000], policy=dict(vram_margin_mib=0, foreign_headroom_mib=0),
                        external={0: [7808, 7809]})
        self.assertEqual([g["index"] for g in candidates(job("u", None), sim.snapshot()["gpus"],
                                                         {}, sim.policy, 0)], [0])

    def test_zero_peak_and_multicard_profile(self):
        sim = Simulator(policy=dict(settle_min_s=1, settle_window_s=1))
        sim.submit(job("slow", None), duration=5, curve=(0,))
        initial = sim.step(0)["grants"][0]["leases"][0]["reserved_mib"]
        sim.step(3)
        self.assertEqual(sim.leases[0]["reserved_mib"], initial)
        self.assertEqual(record_peak({}, [dict(peak_mib=7000), dict(peak_mib=2000)])["peaks"], [7000])

    def test_exit_state_cuda_only(self):
        for tail in ["CUDA out of memory", "CUDA OOM", "CUDA error: out of memory", "torch.OutOfMemoryError", "CUDA_ERROR_OUT_OF_MEMORY",
                     "CUBLAS_STATUS_ALLOC_FAILED", "cudaErrorMemoryAllocation"]:
            self.assertEqual(exit_state(1, tail), "oom")
            self.assertEqual(exit_state(0, tail), "succeeded")
        for tail in ["OOM killer", "out of memory", "java.lang.OutOfMemoryError", "bad cwd",
                     "CUDA out of memory" + " " * 65536]:
            self.assertEqual(exit_state(1, tail), "failed")

    def test_run_actions(self):
        spec = job("run", idle_timeout_s=15, time_limit_s=30)
        run = dict(state="running", started_at=0, idle_since=None, idle_warned=False)
        for now, utils, expected in [(1, [0], []), (11, [2], ["job.idle"]), (16, [0], ["idle_timeout"]),
                                     (17, [None], []), (30, [3], ["timeout"])]:
            update = run_actions(spec, run, utils, now, idle_warn_s=10)
            self.assertEqual(update.pop("actions"), expected)
            run.update(update)
