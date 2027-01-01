from collections import Counter
import json
import time

from gpu_turbo.kernel.lifecycle import FINISHED, claim_deadline, suggested_vram
from .api import idle_line


def age(seconds):
    seconds = max(0, int(seconds))
    if seconds < 60:
        return "%ds" % seconds
    if seconds < 3600:
        return "%dm" % (seconds // 60)
    return "%dh" % (seconds // 3600)


def gib(mib):
    return "%.1fG" % (mib / 1024)


def field(label, value):
    return " %s=%s" % (label, value) if value is not None and value != "" else ""


def stamp(ts):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts)) if ts is not None else None


def joined(values, fmt=str):
    return ",".join(map(fmt, values))


def unprofiled(idle):
    hosts = idle["unprofiled_hosts"]
    return "未建档机器 " + ", ".join(hosts) + "：配好环境后登记进 .gpu-turbo.json" if hosts else ""


def events_text(events):
    details, summary = [], []
    for e in events:
        kind, d = e["kind"], e["data"]
        if kind == "capacity.idle":
            summary.append("idle")
            details.extend(filter(None, (unprofiled(d), idle_line(d))))
            continue
        jid = e["job"]
        word = kind.split(".")[-1]
        if kind == "request.rejected":
            word = "request rejected"
        state = d.get("state", word)
        if kind in ("job.finished", "job.cancelled"):
            word = "finished" if state == "succeeded" else state
        summary.append("%s %s" % (jid or e["host"], state if kind == "job.finished" else word))
        line = word.upper() + (" " + jid if jid else "")
        if e.get("was"):
            line += " (was %s)" % e["was"]
        if d.get("name"):
            line += " (%s)" % d["name"]
        reserved, peaks, gpus = d.get("reserved_mib", []), d.get("peak_mib", []), d.get("gpus", [])
        is_grant = kind == "job.granted" and d.get("claim_by") is not None
        if kind in ("job.finished", "job.cancelled"):
            line += field("status", state) + field("exit", d.get("exit_code"))
        if kind == "request.rejected":
            line += field("operation", d["op"])
        line += field("host", e.get("host"))
        if is_grant:
            visible = "ASCEND_RT_VISIBLE_DEVICES" if d.get("accelerator") == "npu" else "CUDA_VISIBLE_DEVICES"
            line += field("gpus", len(gpus)) + field(visible, joined(gpus))
            line += field("vram", joined(reserved, lambda v: "%dMiB" % v))
        else:
            line += field("gpu", joined(gpus))
            if d.get("runtime_s") is not None:
                line += field("runtime", age(d["runtime_s"]))
            line += field("reserved", joined(reserved, gib)) + field("peak", joined(peaks, gib))
        for key in ("reason", "to", "successor", "gpu_uuid"):
            line += field(key, d.get(key))
        if d.get("claim_by") is not None:
            line += field("claim_by", time.strftime("%H:%M:%S", time.localtime(d["claim_by"])))
        details.append(line)
        if is_grant:
            details.append("  next: gtb exec %s -- <command>     (or: gtb release %s)" % (jid, jid))
        if word in ("failed", "oom", "lost", "timeout"):
            details.append("  next: gtb logs %s --tail 100" % jid)
        if kind in ("job.finished", "job.cancelled") and peaks and max(peaks) > 0:
            size = (suggested_vram(max(peaks)) + 1023) // 1024
            if ("declared_vram_mib" in d and d["declared_vram_mib"] is None or
                    reserved and max(reserved) >= (size + 2) * 1024):
                details.append("  hint: next time pass --vram %dG" % size)
    return "\n".join(["gtb: %d events (%s). Details below / gtb events" % (len(events), ", ".join(summary))] + details)


def blocked_reason(job):
    if job.get("blocked_reason"):
        return job["blocked_reason"]
    if job["state"] == "held":
        return "waiting for dependencies " + joined(job["after"])


def status(hosts):
    lines = []
    now = time.time()
    for h, s in hosts.items():
        if "unreachable" in s:
            lines.append(h + " unreachable: " + s["unreachable"])
            continue
        cpu = s["cpu"]
        detail = (" (%.1f unused cores kept in reserve)" % cpu["reserved_unused"]
                  if cpu.get("reserved_unused", 0) else "")
        mem = s["mem"]
        ram = "RAM %d MiB schedulable" % mem["free_mib"]
        if "elastic_unused_mib" in mem:
            ram += " (unused: %d MiB reserved, %d MiB released)" % (
                mem["reserved_unused_mib"], mem["elastic_unused_mib"])
        if "committed_mib" in mem:
            ram += "  commitments %.1f/%.1f GiB" % (mem["committed_mib"] / 1024, mem["commit_limit_mib"] / 1024)
        if "cgroup_limit_mib" in mem:
            ram += "  cgroup limit %.1f GiB" % (mem["cgroup_limit_mib"] / 1024)
        if mem.get("pause_reason"):
            ram += "  paused: " + mem["pause_reason"]
        lines.append("%s%s  CPU %.1f/%d schedulable%s  %s" % (
            h, "" if s["deployed"] else " [not deployed]", cpu["free"], cpu["ncores"], detail, ram))
        if "warning" in s:
            lines.append("  " + s["warning"])
        for g in s["gpus"]:
            lines.append("  GPU%d %-6s total=%s free=%s sched=%s external=%s MiB%s" % (
                g["index"], g["class"] if g["allowed"] else "closed (policy)", g["total_mib"],
                g["free_mib"], g["sched_free_mib"], g["external_mib"], "  mps" if g.get("mps") else ""))
            for l in g["leases"]:
                util = "%s%%" % l["util"] if l.get("util") is not None else "unknown"
                elapsed = field("runtime", age(now - l["started_at"])) if l.get("started_at") is not None else ""
                lines.append("    %s (%s) project=%s session=%s reserved=%s used=%s peak=%s util=%s since=%s%s" % (
                    l["job"], l["name"], l["project"], l["session"], gib(l["reserved_mib"]), gib(l["observed_mib"]),
                    gib(l["peak_mib"]), util, stamp(l["granted_at"]), elapsed) + ("  mps" if l.get("mps") else ""))
            lines.extend("    external %s:%s %sMiB" % (p["user"], p["pid"], p["used_mib"]) for p in g["external"])
        queued = [j for j in s["jobs"] if j["state"] in ("held", "queued")]
        if queued:
            lines.append("  QUEUE")
            for j in queued:
                lines.append("    %s (%s) wait=%s%s" % (j["id"], j["name"], age(now - j["queued_at"]),
                                                      field("blocked_reason", blocked_reason(j))))
    return "\n".join(lines)


def submissions(out):
    jobs = out["jobs"] + out.get("undelivered", [])
    def destination(j):
        return j.get("host") or j["state"]
    lines = []
    if out.get("group"):
        counts = Counter(destination(j) for j in jobs)
        lines.append("%s  %d jobs  %s" % (out["group"], len(jobs),
                     "  ".join("%s=%d" % pair for pair in sorted(counts.items()))))
    if out.get("compact_array"):
        jobs = jobs[:3] + jobs[-1:]
    lines.extend("  ".join((j["id"], destination(j), j["state"], j["name"])) for j in jobs)
    if out.get("error"):
        lines.append("gtb: " + out["error"])
    if out.get("needs_waiter"):
        if out.get("foreground_wait"):
            lines.append("next: run gtb wait in this turn, then read gtb events")
        else:
            lines.append("next: keep one waiter running in the background: gtb wait")
    return "\n".join(lines)


def allocation(j, leases):
    vram = joined([l["reserved_mib"] for l in leases], gib)
    if not vram and j["res"]["vram_mib"] is not None:
        vram = gib(j["res"]["vram_mib"])
    return vram, joined([l["peak_mib"] for l in leases], gib)


def jobs_table(out):
    rows = [["ID", "NAME", "HOST", "STATE", "GPUS", "VRAM", "AGE", "NOTE"]]
    for j in out["jobs"]:
        leases = j.get("allocation", [])
        reserved, peak = allocation(j, leases)
        if j["state"] == "running" and peak:
            reserved += " (peak " + peak + ")"
        notes = [j.get("reason") or blocked_reason(j), "was " + j["prev"] if j.get("prev") else None]
        cards = [l["gpu_index"] for l in leases] or j.get("gpus", [])
        rows.append([j["id"], j["name"], j.get("host") or "-", j["state"], joined(cards) or "-", reserved or "-",
                     age(j.get("ended_at", time.time()) - j["enqueued_at"]), " · ".join(filter(None, notes))])
    widths = [max(map(len, col)) for col in zip(*rows)]
    lines = ["  ".join(v.ljust(w) for v, w in zip(row, widths)).rstrip() for row in rows]
    return "\n".join(lines + [h + " unreachable" for h in out["unreachable"]])


def latest_leases(leases):
    return [l for l in leases if l["granted_at"] == leases[-1]["granted_at"]]


def job_info(out):
    j = out["job"]
    label = j["id"] + (" (was %s)" % out["was"] if out.get("was") else "")
    lines = [label + " (" + j["name"] + ")", "status=" + j["state"] + field("host", j.get("host")) +
             field("project", j["project"]) + field("blocked_reason", blocked_reason(j)) + field("reason", j.get("reason"))]
    current = latest_leases(out["leases"])
    reserved, peak = allocation(j, current)
    resources = field("gpu", joined([l["gpu_index"] for l in current] or j.get("gpus", [])))
    resources += field("reserved", reserved) + field("peak", peak)
    if resources:
        lines.append(resources.strip())
    for r in out["runs"]:
        lines.append("run " + r["run_id"] + field("status", r.get("state")) + field("start", stamp(r.get("started_at"))) +
                     field("end", stamp(r.get("ended_at"))) + field("exit", r["exit_code"]))
        if r.get("log"):
            lines.append("  log " + r["log"])
    lines += ["after: " + (joined(out["dependencies"]) or "-"), "dependents: " + (joined(out["dependents"]) or "-")]
    if len(out["chain"]) > 1:
        lines.append("migration: " + " -> ".join(out["chain"]))
    return "\n".join(lines)


def waited(items):
    events = []
    for item in items:
        j = item["job"]
        data = dict(name=j["name"], state=j["state"], reason=j.get("reason"), gpus=j.get("gpus", []))
        leases = latest_leases(item["leases"])
        kind = "job." + j["state"]
        if j["state"] == "granted":
            data.update(claim_by=claim_deadline(j))
        elif j["state"] in FINISHED:
            kind = "job.finished"
            data["declared_vram_mib"] = j.get("declared_vram_mib", j["res"]["vram_mib"])
            if item["runs"]:
                run = item["runs"][-1]
                data["exit_code"] = run["exit_code"]
                if run.get("started_at") is not None and run.get("ended_at") is not None:
                    data["runtime_s"] = run["ended_at"] - run["started_at"]
        if leases:
            data.update(gpus=[l["gpu_index"] for l in leases], reserved_mib=[l["reserved_mib"] for l in leases],
                        peak_mib=[l["peak_mib"] for l in leases])
            if any(str(l.get("gpu_uuid", "")).startswith("NPU-") for l in leases):
                data["accelerator"] = "npu"
        events.append(dict(job=j["id"], host=j.get("host"), kind=kind, data=data, was=j.get("was")))
    return events_text(events)


def text(op, out):
    if "message" in out:
        return out["message"]
    if op == "status":
        return status(out["hosts"])
    if op == "wait" and (out.get("timed_out") or out.get("events") == []):
        return "gtb: no events (timed out) — restart: gtb wait"
    if "events" in out:
        if out.get("already_shown"):
            return "no unread events" + ("\n(already shown)\n" + events_text(out["events"]) if out["events"] else "")
        return events_text(out["events"])
    if op == "ps":
        return jobs_table(out)
    if op in ("submit", "reserve") or op == "run" and "jobs" in out:
        return submissions(out)
    if "wait_text" in out:
        return out["wait_text"]
    if op == "wait" and "jobs" in out:
        return "\n".join("%s%s %s" % (j["id"], " (was %s)" % j["was"] if "was" in j else "", j["state"])
                         for j in out["jobs"])
    if op == "info":
        return job_info(out)
    if op == "capacity":
        lines = ["%s CPU %.1f schedulable, RAM %d MiB schedulable" % (h["host"], h["free_cpus"], h["free_mem_mib"])
                 for h in out["cpu"]]
        lines.extend("%s %s" % (j["id"], j["blocked_reason"]) for j in out["queued"])
        if unprofiled(out):
            lines.append(unprofiled(out))
        lines.append(idle_line(out) if any(c["profiled"] for c in out["slots"]) else "No GPU slots for " + out["project"])
        return "\n".join(lines)
    if op == "report":
        rows = ["%s  GPU hours %.4f  reserved %d / peak %d MiB" % (
            k, v["gpu_hours"], v["reserved_mib"], v["peak_mib"]) +
            ("  queue %.1fs" % v["queue_wait_s"] if "queue_wait_s" in v else "")
                for k, v in out["totals"].items()]
        rows.append("Idle GPU hours with empty queue: %.4f" % out["idle_while_queue_empty_gpu_hours"])
        rows.extend(h + " unreachable" for h in out["unreachable"])
        return "\n".join(rows)
    if op == "fleet" and "hosts" in out:
        rows = []
        for h, result in out["hosts"].items():
            fields = " ".join("%s=%s" % item for item in result.items()) if isinstance(result, dict) else str(result)
            rows.append(h + " " + fields)
        return "\n".join(rows)
    if op == "exec":
        return "%s %s" % (out["run_id"], out.get("state", out.get("status")))
    if "log" in out:
        prefix = "%s (was %s)\n" % (out["id"], out["was"]) if "was" in out else ""
        return prefix + out["log"]
    if op in ("cancel", "release"):
        was = out.get("was", {})
        ids = [j + (" (was %s)" % was[j] if j in was else "") for j in out["ids"]]
        return "%s requested for %s" % (op, ", ".join(ids))
    if op == "idle":
        return "Idle acknowledged. Slot reminders resume on your next submission."
    return json.dumps(out, ensure_ascii=False, indent=2)

