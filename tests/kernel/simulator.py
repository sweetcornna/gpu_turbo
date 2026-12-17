from gpu_turbo.kernel import (account_gpus, account_host, extra_cards, oom_outcome,
                              reconcile_card, record_peak, schedule, watch_others)


DRIVER_RESERVED_MIB = 192
POLICY = dict(vram_margin_mib=512, foreign_headroom_mib=2048, clean_threshold_mib=256,
              squeeze_foreign=True, reserve_empty=0, reserve_patience_s=600,
              gpus_allowed=None, tags=[], starvation_after_s=600, elastic=True, settle_min_s=180, settle_window_s=300,
              cpu_reserve=0, mem_reserve_mib=0)


def job(jid, vram=1024, gpus=(1, 1), project="p", enqueued_at=0, **changes):
    res = dict(gpus=list(gpus), vram_mib=vram, cpus=1, fixed_cpus=False, mem_mib=0, fixed_mem=False,
               light=False, exclusive=False, fixed_vram=False)
    for key in list(changes):
        if key in res:
            res[key] = changes.pop(key)
    spec = dict(id=jid, name=jid, project=project, profile=project + "/" + jid,
                priority=50, enqueued_at=enqueued_at, arrived_at=enqueued_at, tags=[], starving=False,
                skipped_since=None, retry_gpu_uuid=None, state="queued", kind="batch", after=[],
                claim_ttl_s=600, retries_oom=2, time_limit_s=None, idle_timeout_s=None, res=res)
    return dict(spec, **changes)


class Simulator:
    def __init__(self, totals=(24576,), policy=None, ncores=16, mem=65536, external=None):
        self.totals = totals
        self.policy = dict(POLICY, **(policy or {}))
        self.ncores, self.mem = ncores, mem
        self.external = external or {0: [0] * len(totals)}
        self.now = 0
        self.jobs, self.programs, self.runs = {}, {}, {}
        self.leases, self.profiles, self.last, self.drains = [], {}, {}, {}
        self.overcommitted = {}
        self.started = []

    def submit(self, spec, duration=3, curve=(100,), oom_at=None):
        jid = spec["id"]
        self.jobs[jid] = spec
        self.programs[jid] = dict(duration=duration, curve=curve, oom_at=oom_at)

    def usage(self, jid):
        curve = self.programs[jid]["curve"]
        return curve[min(self.now - self.runs[jid], len(curve) - 1)]

    def snapshot(self):
        foreign = self.external[max(t for t in self.external if t <= self.now)]
        cards = []
        processes = {}
        active_nonces = {}
        for i, total in enumerate(self.totals):
            uuid = "GPU-" + str(i)
            apps = []
            if foreign[i]:
                apps.append(dict(pid=1, used_mib=foreign[i], util=60))
            for pid, lease in enumerate(self.leases, 2):
                if lease["gpu_uuid"] == uuid:
                    jid = lease["job"]
                    apps.append(dict(pid=pid, used_mib=self.usage(jid), util=25))
                    processes[str(pid)] = dict(nonce=jid)
                    active_nonces[jid] = jid
            used = sum(app["used_mib"] for app in apps)
            # 驱动保留区故意非零，能查出用 total - used 替代实报 free 的实现。
            free = max(0, total - DRIVER_RESERVED_MIB - used)
            cards.append(dict(index=i, uuid=uuid, name=uuid, total_mib=total, free_mib=free,
                              used_mib=used, util=25 if apps else 0, apps=apps, healthy=True,
                              drain_job=self.drains.get(uuid)))
        self.hardware = cards
        result = account_host(dict(ncores=self.ncores, busy_ema=0),
                              dict(available_mib=self.mem, total_mib=self.mem),
                              self.jobs.values(), self.policy)
        result["gpus"] = account_gpus(cards, self.leases, processes, active_nonces, self.policy)
        return result

    def finish(self, jid, oom):
        spec = self.jobs[jid]
        mine = [l for l in self.leases if l["job"] == jid]
        if oom:
            action = oom_outcome(spec, mine[0]["gpu_uuid"], self.snapshot()["gpus"],
                                 self.profiles, self.policy)
            self.jobs[jid] = action["job"]
            self.profiles.update(action["profiles"])
            updates = {(l["job"], l["gpu_uuid"]): l for l in action["leases"]}
            self.leases = [updates.get((l["job"], l["gpu_uuid"]), l) for l in self.leases]
        else:
            spec["state"] = "succeeded"
            if mine:
                key = spec["profile"]
                self.profiles[key] = record_peak(self.profiles.get(key, {}), mine)
        self.leases = [l for l in self.leases if l["job"] != jid]
        del self.runs[jid]

    def step(self, now, audit=None):
        self.now = now
        measured = self.snapshot()
        self.leases, self.notify_jobs = [], []
        for card in measured["gpus"]:
            uuid = card["uuid"]
            change = reconcile_card(card, self.runs, self.profiles, self.policy, now,
                                    self.overcommitted.get(uuid, False))
            self.leases.extend(change["card"]["leases"])
            self.overcommitted[uuid] = change["overcommitted"]
            self.notify_jobs.extend(change["notify_jobs"])
        for jid, start in list(self.runs.items()):
            age = now - start
            program = self.programs[jid]
            oom = program["oom_at"] is not None and age >= program["oom_at"]
            if oom or age >= program["duration"]:
                self.finish(jid, oom)
                program["oom_at"] = None
        self.before = self.snapshot()
        if self.policy.get("gpu_cap_extra"):
            self.policy["gpu_cap_state"] = extra_cards(self.before["gpus"], self.policy, self.policy.get(
                "gpu_cap_state", {}), self.before["cpu"], now)
        if self.policy.get("gpu_cap_share"):
            self.policy["gpu_share_state"] = watch_others(
                self.before["gpus"], self.policy, self.policy.get("gpu_share_state", {}), now)
        jobs = [j for j in self.jobs.values() if j["arrived_at"] <= now]
        state = dict(jobs=jobs, profiles=self.profiles, last_grant_at=self.last)
        result = schedule(state, self.before, self.policy, now)
        if audit:
            audit(self, result)
        self.last, self.drains = result["last_grant_at"], result["drains"]
        for jid, cap in result["retry_caps"].items():
            self.jobs[jid]["res"]["vram_mib"] = cap
            del self.jobs[jid]["pending_oom_cap"]
        for jid, status in result["queue"].items():
            self.jobs[jid].update(status)
        for grant in result["grants"]:
            jid = grant["job"]
            spec = self.jobs[jid]
            spec["state"], spec["starving"], spec["res"]["cpus"] = "running", False, grant["cpus"]
            self.leases.extend(grant["leases"])
            self.runs[jid] = now
            self.started.append(jid)
        return result
