from math import inf


def margin(card, policy):
    foreign = card["external_mib"] > policy["clean_threshold_mib"]
    return policy["vram_margin_mib"] + (policy["foreign_headroom_mib"] if foreign else 0)


def drained_mib(card, policy):
    return card["free_mib"] + card["used_mib"] - card["external_mib"] - margin(card, policy)


def retry_ceiling(cards, policy):
    return max((drained_mib(c, policy) for c in cards if c["allowed"] and c["healthy"]
                and c["external_mib"] <= policy["clean_threshold_mib"]), default=None)


def cgroup_room(mem):
    # Only future growth is missing from the group's anonymous + shared usage.
    unused = mem.get("reserved_unused_mib", 0) + mem.get("elastic_unused_mib", 0)
    return min(mem.get("cgroup_limit_mib", inf) - mem.get("committed_mib", 0),
               mem.get("cgroup_free_mib", inf), mem.get("cgroup_growth_mib", inf) - unused)


class MemoryBudget:
    """Remaining host RAM for one scheduling pass, independent of GPU placement."""

    def __init__(self, mem):
        self.mem = mem
        self.free = self.room = mem["free_mib"]
        self.limit_free = mem.get("limit_free_mib")
        self.large = mem.get("large_job_mib") or inf
        self.warming = mem.get("large_starting", False)

    def blocked_reason(self, size):
        if self.mem.get("pause_reason"):
            return "RAM grants paused: " + self.mem["pause_reason"]
        if self.limit_free is not None and (self.limit_free <= 0 or size > self.limit_free):
            limit = self.mem["limit_mib"] / 1024
            used = limit - self.limit_free / 1024
            if self.limit_free <= 0:
                return f"RAM soft limit {limit:.1f}G reached (jobs using {used:.1f}G)"
            return (f"need {size:.1f} MiB RAM; {self.limit_free:.1f} free under {limit:.1f}G soft limit "
                    f"(jobs using {used:.1f}G)")
        if size > self.free or ("committed_mib" in self.mem and self.room <= 0):
            reason = f"need {size:.1f} MiB RAM; {self.free:.1f} free"
            if cgroup_room(self.mem) <= self.mem["free_mib"]:
                reason += " (cgroup memory limit)"
            elif self.mem.get("committed_mib", 0) >= self.mem.get("commit_limit_mib", inf):
                reason += " (RAM commitments at capacity)"
            return reason
        if self.warming and size >= self.large:
            return "RAM: another large allocation is starting"
        return None

    def protect(self, size):
        # Protect a starving job's place without charging it as a real grant.
        self.free = max(0, self.free - size)
        if self.limit_free is not None:
            self.limit_free = max(0, self.limit_free - size)

    def grant(self, size):
        self.free -= size
        self.room -= size
        if self.limit_free is not None:
            self.limit_free -= size
        self.warming = self.warming or size >= self.large
