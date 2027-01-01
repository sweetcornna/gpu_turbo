import os
from pathlib import Path
import plistlib
import subprocess
import sys
import time

from gpu_turbo.kernel.lifecycle import UNSUCCESSFUL
from gpu_turbo.node.common import VERSION, atomic, check, policy, policy_hash, read_json
from . import local, migration, placement
from .local import Failure, lock, paths, uid
from .transport import RPCError, Transport, Unreachable, archive, content_hash, parallel, probe


REPLAYABLE = {"submit", "exec", "cancel", "release", "migrate_done"}


def version(value):
    return tuple(map(int, value.split(".")))


class Client:
    def __init__(self, config=None, transport=None):
        self.config = local.fleet() if config is None else config
        self.transport = transport or Transport(self.config)
        self.hosts = list(self.config["hosts"])
        self.metadata = {}
        self.outbox = paths()[1] / "outbox"

    def select(self, names):
        for h in names:
            check(h in self.hosts, "unknown host " + h)
        return names or self.hosts

    def meta(self, h):
        if h not in self.metadata:
            self.metadata[h] = self.transport.remote(h, "meta")
        return self.metadata[h]

    def policy(self, h):
        return policy(Path(self.meta(h)["home"]) / ".local/state/gpu-turbo", local.overrides(self.config, h))

    def request(self, h, op, args, write=False):
        req = dict(v=1, op=op, args=args, client=dict(version=VERSION, content_hash=content_hash()))
        if op not in ("set_policy", "shutdown", "hello"):
            req["client"]["policy_hash"] = policy_hash(self.policy(h))
        if write:
            req["req_id"] = uid("r")
        return req

    def invoke(self, h, req):
        req = dict(req, client=dict(req["client"], version=VERSION, content_hash=content_hash()))
        try:
            return self.transport.rpc(h, req)
        except RPCError as exc:
            if exc.kind == "version_mismatch":
                self.metadata.pop(h, None)
                installed = self.meta(h)["version"]
                if version(installed) >= version(VERSION):
                    raise RPCError(dict(code="version_mismatch", message="请升级 gtb")) from exc
                self.deploy(h, False, explicit=False)
            elif exc.kind == "policy_mismatch":
                self.push_policy(h)
                req = dict(req, client=dict(req["client"], policy_hash=policy_hash(self.policy(h))))
            else:
                raise
        return self.transport.rpc(h, req)

    def read(self, h, op, **args):
        return self.invoke(h, self.request(h, op, args))

    def enqueue(self, h, op, routing=None, req_id=None, outbox_key=None, **args):
        req = self.request(h, op, args, True)
        if req_id is not None:
            req["req_id"] = req_id
        return self.save_request(h, req, routing, outbox_key)

    def save_request(self, h, req, routing=None, outbox_key=None):
        path = self.outbox / ((outbox_key or req["req_id"]) + ".json")
        record = dict(host=h, request=req)
        if req["op"] in ("exec", "cancel", "release"):
            record["session"] = req["args"].get("requested_by") or local.identity(os.getcwd())[1]
        if routing is not None:
            record["routing"] = routing
        with lock(self.outbox / ".lock"):
            if outbox_key and path.exists():
                return path, read_json(path)
            atomic(path, record)
        return path, record

    def advance_held(self, path, record, snapshots, parents):
        spec, = record["request"]["args"]["jobs"]
        states, unavailable = [], []
        for jid in spec["after"]:
            try:
                if parents is None:
                    _, parent = self.info(jid)
                else:
                    key = jid
                    while key in parents and parents[key]["state"] in ("migrating", "moved"):
                        key = parents[key]["successor"]
                    if key not in parents:
                        states.append("unknown")
                        continue
                    parent = dict(job=parents[key])
            except Failure as exc:
                unavailable.append(str(exc))
                continue
            state = parent["job"]["state"]
            if state in UNSUCCESSFUL:
                local.outcomes(spec, None, "cancelled", "dep_failed")
                self.forget(path)
                return
            states.append(state)
        if unavailable:
            raise Failure(", ".join(unavailable))
        if not all(state == "succeeded" for state in states):
            return
        variants = {h: variant for h, variant in spec["variants"].items() if h in self.hosts}
        if not variants:
            raise Failure(spec["id"] + ": no configured destination for held job")
        job = dict(spec, after=[], variants=variants)
        try:
            host, = placement.plan(self, [job], snapshots)
        except Failure as exc:
            if exc.code != 126:
                raise
            local.outcomes(spec, None, "rejected", str(exc))
            self.forget(path)
            return
        req = self.request(host, "submit", dict(jobs=[job]), True)
        req["req_id"] = record["request"]["req_id"]
        record = dict(host=host, request=req)
        # Persist the chosen destination before the first RPC, even if its response is lost.
        with lock(self.outbox / ".lock"):
            atomic(path, record)
        return record

    def deliver(self, entry, snapshots=None, parents=None):
        path, record = entry
        if record.get("state") == "held":
            record = self.advance_held(path, record, snapshots, parents)
            if record is None:
                return
        if record["request"]["op"] not in REPLAYABLE:
            self.forget(path)
            return
        try:
            result = self.invoke(record["host"], record["request"])
        except (Unreachable, RPCError) as exc:
            if isinstance(exc, RPCError) and exc.kind not in ("busy", "daemon_not_running", "policy_mismatch", "version_mismatch"):
                if record["request"]["op"] == "submit":
                    for job in record["request"]["args"]["jobs"]:
                        if not job.get("prev"):
                            local.outcomes(job, record["host"], "rejected", str(exc))
                elif snapshots is not None and record["request"]["op"] in ("exec", "cancel", "release"):
                    req = record["request"]
                    jid = req["args"].get("id")
                    job = next((j for j in snapshots[record["host"]].get("jobs", []) if j["id"] == jid), {})
                    sid = record.get("session") or job.get("session") or local.identity(os.getcwd())[1]
                    event = dict(kind="request.rejected", host=record["host"], session=sid, job=jid,
                                 project=job.get("project"), group=job.get("group"), data=dict(op=req["op"], reason=str(exc)))
                    local.rejected_request(req["req_id"], event)
                self.forget(path)
                raise
            message = str(exc) + "；已记入 outbox，不要重新提交"
            if isinstance(exc, RPCError):
                raise RPCError(dict(code=exc.kind, message=message)) from exc
            raise Unreachable(message) from exc
        for j in result.pop("redirects", []):
            if j["state"] == "migrating":
                migration.finish(self, record["host"], j)
            current, = self.write(j["to"], "cancel", id=j["successor"],
                                  requested_by=record["request"]["args"].get("requested_by"))["ids"]
            local.replace_jobs(j["session"], {j["id"]}, current)
            local.finish_cached_jobs(record["host"], [j["id"]], "moved")
            if current not in result["ids"]:
                result["ids"].append(current)
        op = record["request"]["op"]
        if op in ("cancel", "release"):
            local.finish_cached_jobs(record["host"], result["ids"], "cancelled" if op == "cancel" else "released")
        forwards = []
        if record["request"]["op"] == "submit":
            specs = record["request"]["args"]["jobs"]
            if ({j["id"] for j in specs} != {j.get("id") for j in result.get("jobs", [])} or
                    any(j.get("status") not in ("accepted", "duplicate", "rejected") for j in result["jobs"])):
                raise Failure("incomplete submit response；已记入 outbox，不要重新提交")
            by_id = {j["id"]: j for j in specs}
            located, owners = [], {}
            for item in result["jobs"]:
                spec = by_id[item["id"]]
                if item["status"] == "rejected" and "successor" in item:
                    follow = self.redirect(record, spec, item, snapshots)
                    if follow is not None:
                        forwards.append((item, follow))
                    continue
                if item["status"] == "rejected":
                    if not spec.get("prev"):
                        local.outcomes(spec, record["host"], "rejected", item["reason"])
                else:
                    host = item.get("host", record["host"])
                    job = dict(spec, host=host)
                    located.append(job)
                    owners.setdefault(spec["owner"]["session"], []).append(job)
            for sid, jobs in owners.items():
                with local.session(sid) as session:
                    for spec in jobs:
                        hosts = session["submitted_hosts"].setdefault(spec["project"], [])
                        host = spec["host"]
                        session.setdefault("job_hosts", {})[spec["id"]] = host
                        if host not in hosts:
                            hosts.append(host)
                    session["submitted_at"] = time.time()
            local.clear_rejections([j["id"] for j in located])
            local.job_index(located)
            if snapshots is not None:
                for spec in located:
                    snap = snapshots[spec["host"]]
                    if snap.get("deployed") and not any(j["id"] == spec["id"] for j in snap["jobs"]):
                        snap["jobs"].append(placement.simulation(spec, snap, time.time()))
        self.forget(path)
        # Transfer ownership before sending to a new host. A crash leaves the follow-up in the outbox.
        for item, entry in forwards:
            reply, = self.deliver(entry, snapshots)["jobs"]
            item.update(reply)
        return result

    def redirect(self, record, spec, item, snapshots):
        routing = record["routing"]
        variants = routing["variants"][spec["id"]]
        after, locations = [], set()
        for dep in spec["after"]:
            key, host = dep, record["host"]
            if item["reason"] == "dependency " + dep + " is moved":
                key, host = item["successor"], item["to"]
            try:
                host, parent = self.dependency(key, host)
                key = parent["id"]
            except Unreachable:
                if item["reason"] == "dependency " + dep + " is migrating":
                    key = item["successor"]
                host = None
            after.append(key)
            locations.add(host)
        new = dict(spec, variants=variants, after=after)
        rid = uid("r", [record["request"]["req_id"], spec["id"], after])
        dest = next(iter(locations)) if len(locations) == 1 else None
        if dest in variants:
            snap = snapshots[dest] if snapshots is not None else parallel([dest], self.status)[dest]
            if placement.can_follow(new, snap):
                new["variants"] = {dest: variants[dest]}
                if routing["sync"] or spec["id"] in routing.get("sync_ids", []):
                    self.transport.sync(dest, routing["root"], variants[dest], routing["exclude"])
                entry = self.enqueue(dest, "submit", routing=routing, req_id=rid, jobs=[new])
                item.clear()
                item.update(host=dest)
                return entry
        self.hold(new, rid)
        item.clear()
        item.update(id=spec["id"], status="held", host=None)

    def dependency(self, jid, preferred=None):
        host, item = self.info(jid, preferred, dependency=True)
        job = item["job"]
        if job["state"] == "migrating" and host is not None:
            try:
                migration.finish(self, host, job)
                return self.dependency(job["successor"], job["to"])
            except Unreachable:
                local.job_index([dict(id=job["successor"], host=job["to"])])
                return None, dict(job, id=job["successor"])
        return host, job

    def forget(self, path):
        with lock(self.outbox / ".lock"):
            path.unlink(missing_ok=True)

    def write(self, h, op, **args):
        if op in REPLAYABLE:
            return self.deliver(self.enqueue(h, op, **args))
        return self.invoke(h, self.request(h, op, args, True))

    def pending(self):
        with lock(self.outbox / ".lock"):
            return [(p, read_json(p)) for p in sorted(self.outbox.glob("*.json"))]

    def hold(self, spec, rid=None):
        rid = rid or uid("r")
        record = dict(host=None, state="held", request=dict(req_id=rid, op="submit", args=dict(jobs=[spec])))
        local.job_index([spec])
        with lock(self.outbox / ".lock"):
            atomic(self.outbox / (rid + ".json"), record)

    def local_jobs(self):
        rows = {k: dict(v["job"], ended_at=v["event"]["ts"]) for k, v in local.outcomes().items()}
        for _, record in self.pending():
            if record["request"]["op"] == "submit":
                for j in record["request"]["args"]["jobs"]:
                    rows[j["id"]] = dict(j, host=record["host"], state=record.get("state", "undelivered"))
        return rows

    def cancel_pending(self, jid, sid):
        with lock(paths()[1] / "pump.lock"):
            for path, record in self.pending():
                req = record["request"]
                if req["op"] != "submit":
                    continue
                specs = req["args"]["jobs"]
                job = next((j for j in specs if j["id"] == jid), None)
                if job is None:
                    continue
                host = record["host"]
                if host is not None:
                    # A lost submit response may already have started this job.
                    cancel = self.save_request(host, dict(req, op="cancel", req_id=uid("r", ["withdraw", jid]),
                                                          args=dict(id=jid, pending_job=job, requested_by=sid)))
                    local.job_index([dict(job, host=host)])
                else:
                    local.outcomes(job, None, "cancelled", "cancelled", requested_by=sid)
                remaining = [j for j in specs if j["id"] != jid]
                with lock(self.outbox / ".lock"):
                    if remaining:
                        req.update(req_id=uid("r", [req["req_id"], jid]), args=dict(jobs=remaining))
                        atomic(path, record)
                    else:
                        path.unlink(missing_ok=True)
                if host is not None:
                    try:
                        self.deliver(cancel)
                    except Unreachable as exc:
                        print(str(exc), file=sys.stderr)
                return True
        return False

    def group(self, group):
        pages = parallel(self.hosts, lambda h: self.deployed(h, "list", group=group, all=True))
        errors = [r["unreachable"] for r in pages.values() if "unreachable" in r]
        if errors:
            raise Failure(", ".join(errors))
        jobs = {j["id"]: (h, j) for h, r in pages.items() for j in r.get("jobs", [])}
        for j in self.local_jobs().values():
            if j["group"] == group:
                jobs.setdefault(j["id"], (j["host"], j))
        successors = {j["successor"] for _, j in jobs.values() if j["state"] in ("migrating", "moved")}
        if not jobs:
            raise Failure("unknown group " + group)
        return [item for jid, item in jobs.items() if jid not in successors]

    def targets(self, ids):
        for target in ids:
            if target.startswith("g-"):
                members = local.group_members(target)
                if members is not None:
                    for jid in members:
                        yield jid, None
                else:
                    for host, job in self.group(target):
                        yield job["id"], host
            else:
                yield target, None

    def parents(self, targets, snapshots):
        resolved, pending = {}, self.local_jobs()
        active = {j["id"]: (h, j) for h, snap in snapshots.items() for j in snap.get("jobs", [])
                  if j["state"] not in ("migrating", "moved")}
        for jid, preferred in self.targets(targets):
            if jid in pending and pending[jid]["state"] != "rejected":
                host, job = None, pending[jid]
            elif jid in active:
                # The node checks the dependency again in the submit transaction.
                host, job = active[jid]
            else:
                host, job = self.dependency(jid, preferred)
            resolved[job["id"]] = host, job
        return resolved

    def push_policy(self, h):
        return self.write(h, "set_policy", policy=self.policy(h))

    def deploy(self, h, autostart=True, explicit=True):
        t = self.transport
        meta = t.remote(h, "meta")
        self.metadata[h] = meta
        current = meta["version"]
        uploaded = False
        if (current is None or version(current) < version(VERSION) or
                explicit and version(current) == version(VERSION)) and meta["content_hash"] != content_hash():
            mode = [] if explicit else ["automatic"]
            uploaded = t.remote(h, "upload", VERSION, content_hash(), *mode, data=archive())
            self.metadata.pop(h, None)
        try:
            hello = t.rpc(h, self.request(h, "hello", {}))
        except RPCError as exc:
            if exc.kind == "version_mismatch":
                raise Failure("请升级 gtb") from exc
            raise
        if hello["v"] != 1:
            raise Failure("请升级 gtb")
        changed = hello["policy_hash"] != policy_hash(self.policy(h))
        if changed:
            self.push_policy(h)
        if uploaded and meta["content_hash"]:
            self.stop(h)
        t.ensure(h)
        if autostart:
            t.remote(h, "cron", "on")
        return dict(version=self.meta(h)["version"], uploaded=uploaded, policy_changed=changed)

    def stop(self, h):
        self.write(h, "shutdown")
        self.transport.remote(h, "stopped")

    def uninstall(self, h, force):
        if self.read(h, "list")["jobs"] and not force:
            raise Failure(h + " has active jobs")
        self.transport.remote(h, "cron", "off")
        self.transport.remote(h, "uninstall")
        self.metadata.pop(h)
        return dict(uninstalled=True)

    def doctor(self, h):
        p = self.policy(h)
        checks = self.transport.remote(h, "doctor")
        checks["policy_hash"] = bool(checks["daemon"] and self.read(h, "hello")["policy_hash"] ==
                                     policy_hash(p))
        accel = p.get("accelerator", "auto")
        if accel == "npu":
            smi_ok = bool(checks.get("npu_smi"))
        elif accel == "nvidia":
            smi_ok = bool(checks.get("nvidia_smi"))
        else:
            smi_ok = bool(checks.get("nvidia_smi") or checks.get("npu_smi"))
        checks["ok"] = all(checks[k] for k in ("ssh", "flock", "daemon", "crontab", "policy_hash")) and smi_ok
        checks["ok"] &= checks["python"] >= [3, 8] and checks["version"] == VERSION
        is_npu = (accel == "npu") or (accel == "auto" and bool(checks.get("npu_smi")) and not bool(checks.get("nvidia_smi")))
        if p.get("mps") and not is_npu:
            checks["ok"] &= checks.get("mps_control", False)
        self.build_warning(h, checks, checks)
        return checks

    def build_warning(self, h, meta, result):
        if meta["version"] == VERSION and meta["content_hash"] != content_hash():
            result["warning"] = "版本相同，宿主机代码内容不同。只有在你刚修改了 gpu-turbo 自身代码时才需要 gtb fleet deploy " + h

    def status(self, h):
        if self.meta(h)["version"] is None:
            return probe(self.transport, h, self.policy(h))
        result = dict(self.read(h, "status"), deployed=True)
        self.build_warning(h, self.meta(h), result)
        return result

    def snapshots(self, hosts):
        requested_at = time.time()
        snapshots = parallel(hosts, self.status)
        local.update_snapshots(snapshots, requested_at)
        return snapshots

    def footer_hosts(self, project, state, refresh):
        cache = local.cache()
        snaps = cache["hosts"]
        recent = local.recent_hosts(cache)
        if not refresh or state["idle_acked"]:
            return recent
        used = set(state["submitted_hosts"].get(project, []))
        eligible = used | set(local.project_hosts(project))
        stale = [h for h in self.hosts if h in eligible and h not in recent and
                 snaps.get(h, {}).get("deployed", h in used)]
        if stale:
            def snapshot(h):
                # A footer reads an installed node. It never probes a bare host or starts an upgrade.
                return dict(self.transport.rpc(h, self.request(h, "status", {})), deployed=True)
            now = time.time()
            return local.update_snapshots(parallel(stale, snapshot, deadline=time.monotonic() + 3), now)
        return recent

    def deployed(self, h, op, **args):
        if self.meta(h)["version"] is not None:
            return self.read(h, op, **args)
        return dict(deployed=False)

    def event_pages(self, h, cursor, **filters):
        result = []
        while True:
            page = self.read(h, "events", cursor=cursor, limit=500, **filters)["events"]
            result.extend(page)
            if len(page) < 500:
                return result
            cursor = page[-1]["id"]

    def pump(self):
        with lock(paths()[1] / "pump.lock", blocking=False) as acquired:
            if not acquired:
                return
            cache = local.cache()
            if time.time() - cache["ts"] < 20:
                return
            entries = sorted(self.pending(), key=lambda entry: "pending_job" not in entry[1]["request"]["args"])
            requested_at = time.time()
            snaps = parallel(self.hosts, self.status)
            model = {h: dict(s, jobs=list(s.get("jobs", []))) for h, s in snaps.items()}
            parents = {}
            needs = {jid for _, r in entries if r.get("state") == "held"
                     for spec in r["request"]["args"]["jobs"] for jid in spec["after"]}
            if needs:
                parents = self.local_jobs()
                parents.update((j["id"], j) for s in snaps.values() for j in s.get("jobs", []))
                # Only fetch predecessors missing from the live snapshots.
                # A move can introduce another ID on a different node.
                seen = set()
                while needs:
                    seen.update(needs)
                    missing = needs - parents.keys()
                    if missing:
                        pages = parallel([h for h, s in snaps.items() if s.get("deployed")],
                                         lambda h: self.read(h, "list", all=True, ids=sorted(missing)))
                        parents.update((j["id"], j) for page in pages.values() for j in page.get("jobs", []))
                    needs = {parents[jid]["successor"] for jid in needs if jid in parents and
                             parents[jid]["state"] in ("migrating", "moved")} - seen
            for entry in entries:
                if entry[1]["host"] is not None and entry[1]["host"] not in self.hosts:
                    continue
                try:
                    response = self.deliver(entry, model, parents)
                except Failure as exc:
                    print(str(exc), file=sys.stderr)
                else:
                    for j in (response or {}).get("jobs", []):
                        if j["status"] == "rejected":
                            print(j["id"] + ": " + j["reason"], file=sys.stderr)
            migration.migrate(self, model)
            deployed = [h for h, s in snaps.items() if s.get("deployed")]
            pages = parallel(deployed, lambda h: self.event_pages(h, cache["event_heads"].get(h, 0)))
            heads, routes, moves = {}, [], []
            for h, events in pages.items():
                if not isinstance(events, list):
                    continue
                local.publish_events(h, events)
                for e in events:
                    if e["job"]:
                        routes.append(dict(id=e["job"], host=h))
                    if e["kind"] == "job.moved" and "successor" in e["data"]:
                        successor = e["data"]["successor"]
                        routes.extend([dict(id=e["job"], successor=successor),
                                       dict(id=successor, host=e["data"]["to"], prev=e["job"])])
                        moves.append(e)
                if events:
                    heads[h] = events[-1]["id"]
            index = local.job_index(routes + [j for s in snaps.values() for j in s.get("jobs", [])],
                                    ids=[e["job"] for e in moves])
            for event in moves:
                jid = event["job"]
                while index.get(jid, {}).get("successor") in index:
                    jid = index[jid]["successor"]
                if jid != event["job"]:
                    local.replace_jobs(event["session"], {event["job"]}, jid, index[jid]["host"])
            local.update_snapshots(snaps, requested_at, heads)

    def info(self, jid, preferred=None, dependency=False, dependents=False):
        local_job = self.local_jobs().get(jid)
        if local_job:
            check_host = local_job["state"] == "rejected" or local_job.get("prev")
            if not check_host or local_job["host"] not in self.hosts:
                return None, dict(job=local_job, runs=[], leases=[])
            preferred = preferred or local_job["host"]
        index = local.job_index(ids=[jid])
        original, chain = jid, []
        while index.get(jid, {}).get("successor") in index:
            chain.append(jid)
            jid = index[jid]["successor"]
            preferred = None
        h = preferred or index.get(jid, {}).get("host")
        if not h:
            h = next((h for h, snap in local.cache()["hosts"].items()
                      if any(j["id"] == jid for j in snap.get("jobs", []))), None)
        if not h:
            # Older controllers kept locations in session event pages, even after a job finished.
            sid = local.identity(os.getcwd())[1]
            h = local.read_session_location(sid, jid)
            if h:
                local.job_index([dict(id=jid, host=h)])
            elif len(self.hosts) == 1:
                h, = self.hosts
        if not h:
            raise Failure("unknown job " + jid + " in local cache; refresh with gtb pump or gtb ps --all --history")
        if h not in self.hosts:
            raise Failure("host %s for %s is no longer in fleet.json" % (h, jid))
        try:
            item = self.read(h, "info", id=jid, dependents=dependents)
        except RPCError as exc:
            if local_job and exc.kind == "invalid_request" and str(exc) == "unknown job " + jid:
                return None, dict(job=local_job, runs=[], leases=[])
            raise
        if local_job and local_job["state"] == "rejected":
            local.clear_rejections([jid])
        while item["job"]["state"] in ("migrating", "moved"):
            j = item["job"]
            if j["to"] not in self.hosts:
                if dependency:
                    local.job_index([dict(id=j["successor"], host=j["to"])])
                    return None, dict(job=dict(j, id=j["successor"]))
                if j["state"] == "migrating":
                    break
                raise Unreachable("unknown destination " + j["to"])
            try:
                next_item = self.read(j["to"], "info", id=j["successor"], dependents=dependents)
            except Unreachable:
                if dependency:
                    local.job_index([dict(id=j["successor"], host=j["to"])])
                    return None, dict(job=dict(j, id=j["successor"]))
                if j["state"] == "migrating":
                    break
                raise
            except RPCError as exc:
                if (j["state"] == "migrating" and exc.kind == "invalid_request"
                        and str(exc) == "unknown job " + j["successor"]):
                    break
                raise
            chain.append(j["id"])
            h, item = j["to"], next_item
        if chain:
            item["was"] = original
            local.replace_jobs(item["job"]["session"], set(chain), item["job"]["id"], h)
            item["chain"] = chain + [item["job"]["id"]]
        return h, item


def pump_agent(on):
    path = Path.home() / "Library/LaunchAgents/org.gpu-turbo.pump.plist"
    domain = "gui/%d" % os.getuid()
    label = domain + "/" + path.stem
    loaded = subprocess.run(["launchctl", "print", label], stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL).returncode == 0
    if on:
        path.parent.mkdir(parents=True, exist_ok=True)
        args = [str(Path(__file__).resolve().parents[3] / "bin/gtb"), "pump"]
        spec = dict(Label=path.stem, ProgramArguments=args, StartInterval=60)
        if "GPU_TURBO_CTL_HOME" in os.environ:
            spec["EnvironmentVariables"] = {"GPU_TURBO_CTL_HOME": str(paths()[1])}
        if not path.exists() or plistlib.loads(path.read_bytes()) != spec:
            if loaded:
                subprocess.run(["launchctl", "bootout", label], check=True)
                loaded = False
            path.write_bytes(plistlib.dumps(spec))
        if not loaded:
            subprocess.run(["launchctl", "bootstrap", domain, str(path)], check=True)
    else:
        if loaded:
            subprocess.run(["launchctl", "bootout", label], check=True)
        path.unlink(missing_ok=True)
    return dict(enabled=on)
