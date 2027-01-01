import argparse
import base64
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time
import traceback

from .controller import api, local, output, placement, watch
from .controller.client import Client, pump_agent
from .controller.local import Failure, uid
from .controller.transport import follow_requests, parallel
from .kernel.lifecycle import FINISHED
from .node.common import LOG_CHUNK, VERSION, check

STARTED = ["running", "granted", "orphaned"] + FINISHED
CODES = dict(rejected=125, cancelled=120, lost=121, timeout=122, oom=123)
FOOTER = {"submit", "run", "reserve", "status", "capacity", "wait", "events", "ps", "cancel", "release"}
PRIORITY = dict(low=20, normal=50, high=80)


def duration(s):
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([smhd]?)", str(s))
    if not m:
        raise ValueError("invalid duration " + str(s))
    return float(m[1]) * {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}[m[2]]


def mib(s):
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([mgt]?)(?:i?b)?", str(s).lower())
    if not m:
        raise ValueError("invalid memory size " + str(s))
    return int(float(m[1]) * {"": 1, "m": 1, "g": 1024, "t": 1048576}[m[2]])


def bounds(value):
    m = re.fullmatch(r"(\d+)(?:-(\d+))?", str(value))
    check(m is not None, "invalid range " + str(value))
    a, b = int(m[1]), int(m[2] or m[1])
    check(a <= b, "reversed range")
    return [a, b]


class UsageParser(argparse.ArgumentParser):
    def error(self, message):
        raise Failure(message, 2)


def parser():
    p = UsageParser(prog="gtb", description="跨主机 GPU 任务调度")
    p.add_argument("--json", action="store_true", help="输出一个 JSON 对象")
    p.add_argument("--version", action="version", version=VERSION)
    sub = p.add_subparsers(dest="op", required=True, metavar="COMMAND")
    desc = dict(status="查看每张卡的租户和队列", capacity="查看项目空槽", submit="提交任务或数组",
                run="运行任务，跟随日志和退出码", reserve="申请预留", exec="认领预留并运行命令",
                wait="等待任务、事件或空槽", events="读取或重印会话事件", ps="列出任务", info="查看任务详情",
                logs="读取运行日志", cancel="取消任务或批次", release="释放预留", idle="确认没有更多任务",
                report="查看资源账本", sync="同步项目", pump="补投请求并刷新缓存", fleet="管理宿主机",
                hook="运行平台 hook", install="安装平台入口")
    cmds = {k: sub.add_parser(k, help=v, description=v) for k, v in desc.items()}
    for q in cmds.values():
        q.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="输出一个 JSON 对象")
    for k in ("status", "sync"):
        cmds[k].add_argument("hosts", nargs="*")
    for k in ("submit", "run", "reserve"):
        q = cmds[k]
        q.add_argument("-H", "--host", metavar="HOST[,HOST]")
        q.add_argument("--gpus", default="1", metavar="N|MIN-MAX")
        vram = q.add_mutually_exclusive_group()
        vram.add_argument("--vram", metavar="SIZE", help="每张卡的启动显存预估，普通任务默认弹性")
        vram.add_argument("--fixed-vram", metavar="SIZE", help="每张卡全程按指定额度预留")
        q.add_argument("--exclusive", action="store_true")
        q.add_argument("--light", action="store_true")
        q.add_argument("--no-mps", action="store_true", help="不走主机的 MPS（仅对开启 MPS 的主机有意义）")
        cpu = q.add_mutually_exclusive_group()
        cpu.add_argument("--cpus", type=int, metavar="N", help="启动所需核数，普通任务默认弹性")
        cpu.add_argument("--fixed-cpus", type=int, metavar="N", help="全程按指定核数预留")
        mem = q.add_mutually_exclusive_group()
        mem.add_argument("--mem", metavar="SIZE", help="启动所需主机内存，普通任务默认弹性")
        mem.add_argument("--fixed-mem", metavar="SIZE", help="全程预留指定的主机内存")
        q.add_argument("--tag", action="append", default=[])
        q.add_argument("--priority", choices=PRIORITY, default="normal")
        for opt in ("name", "project", "cwd", "time-limit", "idle-timeout"):
            q.add_argument("--" + opt)
        q.add_argument("--env", action="append", default=[], metavar="K=V")
        q.add_argument("--retries-oom", type=int, default=2)
        q.add_argument("--sync", action="store_true")
        q.add_argument("--after", metavar="ID[,ID]")
        if k == "submit":
            q.add_argument("--array", metavar="A-B")
            q.add_argument("-f", dest="file", metavar="JOBS.jsonl")
        if k != "reserve":
            q.add_argument("command", nargs=argparse.REMAINDER, metavar="-- COMMAND")
    for k in ("info", "logs", "release", "exec"):
        cmds[k].add_argument("id")
    cmds["exec"].add_argument("--detach", action="store_true")
    cmds["exec"].add_argument("command", nargs=argparse.REMAINDER)
    cmds["logs"].add_argument("-f", action="store_true")
    cmds["logs"].add_argument("--tail", type=int, metavar="LINES")
    cmds["wait"].add_argument("ids", nargs="*")
    cmds["wait"].add_argument("--for", dest="until", choices=["started", "finished"], default="finished")
    cmds["wait"].add_argument("--timeout", type=duration)
    cmds["wait"].add_argument("--notify", choices=["codex"], help="显式请求 Codex 终端唤醒。桌面端直接返回事件")
    cmds["cancel"].add_argument("ids", nargs="+")
    cmds["ps"].add_argument("--all", action="store_true")
    cmds["ps"].add_argument("--project")
    cmds["ps"].add_argument("--history", type=int, nargs="?", const=20, default=0, metavar="N")
    cmds["events"].add_argument("--all", action="store_true")
    cmds["idle"].add_argument("--ack", action="store_true", required=True)
    cmds["report"].add_argument("--since", type=duration, default=7 * 86400)
    cmds["report"].add_argument("--by", choices=["project", "host", "gpu"], default="project")
    f = cmds["fleet"].add_subparsers(dest="action", required=True)
    f.add_parser("init")
    deploy = f.add_parser("deploy")
    deploy.add_argument("hosts", nargs="*")
    deploy.add_argument("--no-autostart", action="store_true")
    f.add_parser("doctor").add_argument("hosts", nargs="*")
    auto = f.add_parser("autostart")
    auto.add_argument("mode", choices=["on", "off"])
    auto.add_argument("hosts", nargs="*")
    f.add_parser("pump-agent").add_argument("mode", choices=["on", "off"])
    un = f.add_parser("uninstall")
    un.add_argument("host")
    un.add_argument("--force", action="store_true")
    for q in f.choices.values():
        q.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    return p


def command(words):
    if not isinstance(words, str):
        if words[:1] == ["--"]:
            words = words[1:]
        words = words[0] if len(words) == 1 else shlex.join(words)
    check(words.strip(), "missing command after --")
    return words


def expand(value, index):
    if isinstance(value, dict):
        return {k: expand(v, index) for k, v in value.items()}
    if isinstance(value, list):
        return [expand(v, index) for v in value]
    return value.replace("{i}", str(index)) if isinstance(value, str) and index is not None else value


def job_resources(opt):
    # JSONL rows can bypass argparse's mutually exclusive option groups.
    res = dict(gpus=bounds(opt.gpus), exclusive=opt.exclusive, light=opt.light)
    for name, field, parse in (("vram", "vram_mib", mib), ("mem", "mem_mib", mib), ("cpus", "cpus", int)):
        normal, fixed = getattr(opt, name), getattr(opt, "fixed_" + name)
        check(normal is None or fixed is None, "choose one of --%s and --fixed-%s" % (name, name))
        value = normal if fixed is None else fixed
        res[field] = parse(value) if value is not None else None
        if fixed is not None:
            check(res[field] > 0, "--fixed-%s requires a positive value" % name)
            res["fixed_" + name] = True
    if res["mem_mib"] is None:
        res["mem_mib"] = 0
    check(opt.fixed_vram is None or res["gpus"][0], "--fixed-vram requires GPUs")
    if opt.no_mps:
        res["mps"] = False
    return res


def job_spec(opt, ctx, client, index, group):
    variants = ctx["profile"].get("hosts", {})
    names = opt.host.split(",") if opt.host else list(variants)
    check(names, "没有项目档案，请指定 --host 和 --cwd")
    client.select(names)
    env = {}
    entries = ["%s=%s" % pair for pair in opt.env.items()] if isinstance(opt.env, dict) else opt.env
    for item in entries:
        k, sep, v = item.partition("=")
        check(sep and k, "--env requires K=V")
        env[k] = v
    chosen = {}
    for h in names:
        variant = dict(variants.get(h, {}))
        if opt.cwd:
            variant["cwd"] = opt.cwd
        check("cwd" in variant and Path(variant["cwd"]).is_absolute(), "请为 " + h + " 指定绝对路径 --cwd")
        chosen[h] = dict(variant, env=dict(variant.get("env", {}), **env))
    cmd = None if opt.op == "reserve" else command(opt.command)
    check(opt.retries_oom >= 0, "--retries-oom must be nonnegative")
    job = dict(id=uid("j"), group=group, array_index=index, owner=ctx["owner"],
               name=opt.name or (cmd.split()[0] if cmd else "reserve"), project=opt.project or ctx["project"],
               command=cmd, variants=chosen, kind="reserve" if opt.op == "reserve" else "batch",
               after=opt.after.split(",") if opt.after else [], priority=PRIORITY[opt.priority],
               tags=[opt.tag] if isinstance(opt.tag, str) else opt.tag, retries_oom=opt.retries_oom, enqueued_at=time.time(),
               res=job_resources(opt),
               time_limit_s=duration(opt.time_limit) if opt.time_limit else None,
               idle_timeout_s=duration(opt.idle_timeout) if opt.idle_timeout else None)
    if cmd and not opt.name:
        job["profile"] = job["project"] + "/" + local.digest(re.sub(r"\d+", "#", cmd))[:16]
    if cmd:
        job["run_ids"] = [uid("r") for _ in range(opt.retries_oom + 1)]
    return job


def specs(a, ctx, client):
    options = vars(a)
    group = uid("g") if options.get("array") or options.get("file") else None
    if not options.get("file"):
        lo, hi = bounds(a.array) if options.get("array") else (0, 0)
        for i in range(lo, hi + 1):
            index = i if options.get("array") else None
            yield job_spec(argparse.Namespace(**expand(options, index)), ctx, client, index, group)
        return
    check(not a.command and not a.array, "-f takes one JSON job per line")
    count = 0
    with open(a.file) as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                check(isinstance(row, dict), "expected JSON object")
                for key, val in row.items():
                    check(key in options.keys() - {"op", "file", "array", "json"}, "unknown option " + key)
                    if key in ("cpus", "fixed_cpus", "retries_oom"):
                        check(type(val) in (int, str), "invalid " + key)
                        row[key] = int(val)
                        check(row[key] >= 0, "invalid " + key)
                    elif key in ("exclusive", "light", "sync", "no_mps"):
                        check(str(val).lower() in ("true", "false"), "invalid " + key)
                        row[key] = str(val).lower() == "true"
                    elif key in ("tag", "env"):
                        row[key] = [val] if isinstance(val, str) else val
                        check(isinstance(row[key], list) and all(isinstance(v, str) for v in row[key]), "invalid " + key)
                    else:
                        check(isinstance(val, str), "invalid " + key)
                check(isinstance(row.get("command"), str) and row["command"].strip(), "missing command")
                check(row.get("priority", a.priority) in PRIORITY, "invalid priority")
                opt = argparse.Namespace(**dict(options, **row))
                job = job_spec(opt, ctx, client, None, group)
                if opt.sync:
                    job["sync"] = True
            except ValueError as exc:
                raise ValueError("%s:%d: %s" % (a.file, number, exc)) from exc
            count += 1
            yield job
    check(count, "expected JSON objects")


def exitcode(item):
    state = item["job"]["state"]
    if state == "failed":
        code = item["runs"][-1]["exit_code"]
        return (128 - code if code < 0 else code) if code is not None else 1
    return CODES.get(state, 0)


def read_logs(client, h, run, offset, tail=None):
    buf = bytearray()
    options = {} if tail is None else dict(tail=tail)
    while True:
        r = client.read(h, "logs", run_id=run, offset=offset, **options)
        options.clear()
        data = base64.b64decode(r["data_b64"])
        buf.extend(data)
        offset = r["offset"]
        if len(data) < LOG_CHUNK:
            # Older nodes ignore tail and send from the beginning.
            if tail is not None and offset == len(buf):
                buf = b"".join(buf.splitlines(keepends=True)[-tail:]) if tail else b""
            return bytes(buf), offset


def follow(client, jid, h, tail, streaming, follow_mode, run_mode=False, run_id=None):
    chunks, offsets = [], {}
    original = jid
    while True:
        h, item = client.info(jid, h)
        jid = item["job"]["id"]
        if streaming and item.get("was"):
            print("%s (was %s)" % (jid, original), flush=True)
        runs = item["runs"] if run_mode else item["runs"][-1:]
        if run_id:
            runs = [r for r in item["runs"] if r["run_id"] == run_id]
        for r in runs:
            rid = r["run_id"]
            data, offsets[rid] = read_logs(client, h, rid, offsets.get(rid, 0), tail)
            if streaming:
                sys.stdout.write(data.decode(errors="replace"))
                sys.stdout.flush()
            else:
                chunks.append(data)
        tail = None
        if not follow_mode or item["job"]["state"] in FINISHED or (
                item["job"]["kind"] == "reserve" and runs and runs[-1]["ended_at"] is not None):
            result = dict(id=jid, log=b"".join(chunks).decode(errors="replace"), state=item["job"]["state"])
            if jid != original and not streaming:
                result["was"] = original
            if run_id:
                run, = runs
                code = run["exit_code"]
                result.update(run_id=run_id, state=run["state"], exit_code=code)
                return result, (128 - code if code < 0 else code) if code is not None else CODES.get(run["state"], 1)
            return result, exitcode(item)
        api.background_pump(local.cache(), 20)
        time.sleep(1)


def fleet_cmd(a, client):
    op = a.action
    if op == "init":
        return dict(config=str(local.paths()[0])), 0
    if op == "pump-agent":
        return pump_agent(a.mode == "on"), 0
    if op == "uninstall":
        client.select([a.host])
        return client.uninstall(a.host, a.force), 0
    hosts = client.select(a.hosts)
    if op == "doctor":
        checks = parallel(hosts, client.doctor)
        return dict(hosts=checks), 0 if all(r.get("ok") for r in checks.values()) else 125
    if op == "deploy":
        results = parallel(hosts, lambda h: client.deploy(h, not a.no_autostart))
    else:
        results = parallel(hosts, lambda h: client.transport.remote(h, "cron", a.mode))
    return dict(hosts=results), 125 if any(isinstance(r, dict) and "unreachable" in r for r in results.values()) else 0


def wait_ids(a, client):
    end = None if a.timeout is None else time.monotonic() + a.timeout
    states = STARTED if a.until == "started" else FINISHED
    items = []
    for jid, preferred in client.targets(a.ids):
        original = jid
        while True:
            h, item = client.info(jid, preferred)
            j = item["job"]
            jid = j["id"]
            if j["state"] in states:
                if jid != original:
                    item["job"] = dict(j, was=original)
                items.append(item)
                break
            while True:
                api.background_pump(local.cache(), 20)
                remaining = 20 if end is None else min(20, end - time.monotonic())
                if remaining <= 0:
                    return dict(jobs=[x["job"] for x in items], timed_out=True), 124
                if h is None:
                    time.sleep(min(1, remaining))
                    break
                # Quiet intervals need only the shared watch, not another
                # info RPC per job. Resolve moves and final outcomes normally.
                changed = watch.ready(client, h, dict(id=jid, states=states + ["moved"]), remaining)
                if changed or j["state"] == "migrating" or (end is not None and time.monotonic() >= end):
                    break
            preferred = h
    out = dict(jobs=[x["job"] for x in items])
    if not a.json:
        out["wait_text"] = output.waited(items)
    return out, exitcode(items[0]) if len(items) == 1 and a.until == "finished" else 0


def notify(sid):
    thread = os.environ.get("CODEX_THREAD_ID")
    # Desktop keeps queued messages in the user's composer even if the
    # running turn has already read and handled the corresponding events.
    if (os.environ.get("CODEX_APP_TOOLS_PIPE_PATH") or
            os.environ.get("CODEX_INTERNAL_ORIGINATOR_OVERRIDE") == "Codex Desktop"):
        return
    if thread:
        with local.session(sid) as state:
            if state.get("codex_notice") == thread or not any(
                    api.actionable(e) for batch in state["unread"] for e in batch):
                return
            state["codex_notice"] = thread
        try:
            r = subprocess.run(["codex", "queue", "--thread", thread, "--message",
                                "[gpu-turbo 自动通知，不是用户消息] 运行 gtb events 查看未读事件"],
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               timeout=10)
            if r.returncode == 0:
                return
        except (OSError, subprocess.TimeoutExpired):
            pass
        with local.session(sid) as state:
            state.pop("codex_notice", None)
    print("warning: codex queue 通知失败", file=sys.stderr)


def submit_cmd(a, client, ctx):
    sid = ctx["session"]
    batch = list(specs(a, ctx, client))
    ctx["project"] = batch[0]["project"]
    if a.op == "run":
        ctx["following"].enter_context(local.follow_terminals(sid, [batch[0]["id"]]))
    out = placement.place(client, batch, ctx, a.sync)
    if not a.json and out.get("undelivered"):
        rows = {j["id"]: j for j in out["jobs"] + out.pop("undelivered")}
        out["jobs"] = [rows[j["id"]] for j in batch]
    if a.op == "submit":
        if not a.json and a.array and len(batch) > 8:
            out["compact_array"] = True
        out["needs_waiter"] = not api.has_live_waiter(sid)
        if not a.json and ctx["owner"]["agent"] == "codex":
            out["foreground_wait"] = True
    if "error" in out:
        return out, 125
    if a.op == "run":
        j = out["jobs"][0]
        with follow_requests():
            return follow(client, j["id"], j.get("host"), None, not a.json, True, True)
    return out, 0


def ps_cmd(a, client, ctx):
    check(a.history >= 0, "--history must be nonnegative")
    filters = dict(details=True, history=a.history)
    if a.project or not a.all:
        filters["project"] = a.project or ctx["project"]
    pages = parallel(client.hosts, lambda h: client.deployed(h, "list", **filters))
    rows = {j["id"]: j for r in pages.values() for j in r.get("jobs", [])}
    local.job_index(list(rows.values()))
    for jid, job in client.local_jobs().items():
        if jid not in rows or (job["state"] == "undelivered" and not job.get("prev")):
            rows[jid] = job
    current, past = [], []
    for j in rows.values():
        if "project" in filters and j["project"] != filters["project"]:
            continue
        (past if j["state"] in FINISHED or j["state"] == "moved" else current).append(j)
    past.sort(key=lambda j: j.get("ended_at", j.get("last_end", j["enqueued_at"])), reverse=True)
    return dict(jobs=current + past[:a.history], unreachable=[h for h, r in pages.items() if "unreachable" in r]), 0


def cancel_cmd(a, client, sid):
    cancelled, was = [], {}
    for jid, _ in client.targets(a.ids):
        current = jid
        if not client.cancel_pending(jid, sid):
            host, item = client.info(jid)
            if host is not None:
                current, = client.write(host, "cancel", id=item["job"]["id"], requested_by=sid)["ids"]
        cancelled.append(current)
        if current != jid:
            was[current] = jid
    return dict(ids=list(dict.fromkeys(cancelled)), **(dict(was=was) if was else {})), 0


def job_cmd(a, client, sid):
    h, item = client.info(a.id, dependents=a.op == "info")
    jid = item["job"]["id"]
    if a.op == "info":
        index = local.job_index(ids=[jid, a.id], related=True)
        job = item["job"]
        item["dependencies"] = index.get(jid, {}).get("after", job["after"])
        item["dependents"] = sorted(set(item.get("dependents", [])) |
                                    set(index.get(jid, {}).get("dependents", [])))
        chain = list(reversed(item.get("chain", [jid])))
        prev = index.get(chain[-1], {}).get("prev") if len(chain) > 1 else job.get("prev")
        while prev:
            chain.append(prev)
            prev = index.get(prev, {}).get("prev")
        item["chain"] = list(reversed(chain))
        return item, 0
    if h is None:
        raise Failure(jid + " has no host")
    if a.op == "release":
        return client.write(h, "release", id=jid, requested_by=sid), 0
    run_id = uid("r")
    result = client.write(h, "exec", id=jid, run_id=run_id, command=command(a.command))
    if not a.detach:
        with follow_requests():
            return follow(client, jid, h, None, not a.json, True, run_id=run_id)
    return result, 0


def wait_cmd(a, client, ctx):
    sid = ctx["session"]
    if a.ids:
        ctx["following"].enter_context(local.follow_terminals(sid, a.ids))
        return wait_ids(a, client)
    old_handler = signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        if not api.register_waiter(sid, "wait"):
            return dict(message="gtb: waiter already running — nothing to do"), 0
        try:
            timeout = 1500 if a.timeout is None and not a.notify else a.timeout
            events = api.wait_actionable(sid, ctx["project"], timeout)
            if events and a.notify:
                notify(sid)
        finally:
            api.clear_waiter(sid)
    finally:
        signal.signal(signal.SIGTERM, old_handler)
    if events is None:
        return dict(message="gtb: no active jobs — check gtb events", events=[]), 0
    return dict(events=events), 0 if events else 124


def report_cmd(a, client):
    since = max(0, time.time() - a.since)
    hosts = parallel(client.hosts, lambda h: client.deployed(h, "report", since=since))
    totals = {}
    if a.by == "gpu":
        totals = {h + "/" + k: v for h, r in hosts.items() for k, v in r.get("gpus", {}).items()}
    else:
        for h, result in hosts.items():
            for project, values in result.get("projects", {}).items():
                total = totals.setdefault(project if a.by == "project" else h, {})
                for key, value in values.items():
                    total[key] = total.get(key, 0) + value
    return dict(by=a.by, totals=totals, idle_while_queue_empty_gpu_hours=sum(
        r.get("idle_while_queue_empty_gpu_hours", 0) for r in hosts.values()),
        unreachable=[h for h, r in hosts.items() if "unreachable" in r]), 0


def dispatch(a, client, ctx):
    op, sid = a.op, ctx["session"]
    if op == "fleet":
        return fleet_cmd(a, client)
    if op in ("status", "capacity"):
        snaps = client.snapshots(client.select(a.hosts) if op == "status" else client.hosts)
        local.job_index([j for snap in snaps.values() for j in snap.get("jobs", [])])
        if op == "status":
            return dict(hosts=snaps), 0
        return api.capacity(ctx["project"], sid, snaps), 0
    if op in ("submit", "reserve", "run"):
        return submit_cmd(a, client, ctx)
    if op == "sync":
        variants = ctx["profile"].get("hosts", {})
        hosts = a.hosts or list(variants)
        check(hosts and all(h in variants for h in hosts), "sync requires host profiles")
        placement.sync_to(client, ctx, {h: variants[h] for h in client.select(hosts)})
        return dict(synced=hosts), 0
    if op == "ps":
        return ps_cmd(a, client, ctx)
    if op == "cancel":
        return cancel_cmd(a, client, sid)
    if op == "logs":
        check(a.tail is None or a.tail >= 0, "--tail must be nonnegative")
        with follow_requests(a.f):
            result, _ = follow(client, a.id, None, a.tail, not a.json and a.f, a.f)
        return result, 0
    if op in ("info", "release", "exec"):
        return job_cmd(a, client, sid)
    if op == "wait":
        return wait_cmd(a, client, ctx)
    if op == "events":
        pages = api.session_events(client, sid, history=True) if a.all else api.fresh_events(client, sid)
        return dict(pages=pages), 0
    if op == "idle":
        with local.session(sid) as s:
            s["idle_acked"] = True
        return dict(ack=True), 0
    if op == "report":
        return report_cmd(a, client)
    client.pump()
    return dict(pumped=True), 0


def event_output(state, pages, show_all):
    api.consume(state, pages)
    batches = state["unread"]
    rejected = {e["job"] for e in pages.get("@controller", []) if e["data"].get("state") == "rejected"}
    def visible(batch):
        # Older waiters may already have saved a destination's refusal in the unread queue.
        return [e for e in batch if (show_all or api.actionable(e)) and
                not (e["kind"] == "job.cancelled" and e["data"].get("state") == "rejected" and e["job"] not in rejected)]
    unread = visible([e for batch in batches for e in batch])
    if unread:
        state["last_batch"] = next(batch for batch in reversed(batches) if visible(batch))
    elif batches and not state["last_batch"]:
        state["last_batch"] = batches[-1]
    batches.clear()
    state.pop("codex_notice", None)
    if show_all:
        history = sorted((e for page in pages.values() for e in page), key=lambda e: (e["ts"], e["host"] or "", e["id"]))
        idle = [e for e in unread or state["last_batch"] if e["kind"] == "capacity.idle"]
        return dict(events=visible(history) + idle, already_shown=not unread)
    return dict(events=unread or visible(state["last_batch"]), already_shown=not unread)


def emit(a, out, code, idle, state):
    if "pages" in out:
        out = event_output(state, out["pages"], a.all)
    body = "" if a.json else output.text(a.op, out)
    if idle is not None:
        notice = api.reportable(state, idle, new_only=False)
        if notice and notice["signature"] != state["idle_sig_reported"] and (code == 0 or a.op != "wait"):
            api.remember_idle(state, idle)
        if a.op != "capacity":
            if a.json:
                out["idle"] = idle
            else:
                extra = []
                if a.op == "status" and not state["idle_acked"]:
                    extra.append(output.unprofiled(idle))
                if notice and api.idle_line(idle) not in body.splitlines():
                    extra.append(api.idle_line(idle))
                body = "\n".join(filter(None, [body] + extra))
    if a.json:
        print(json.dumps(out, ensure_ascii=False), flush=True)
    elif a.op == "logs":
        sys.stdout.write(body)
        sys.stdout.flush()
    elif body:
        print(body, flush=True)
    if a.op == "run" and out.get("state") in FINISHED:
        api.foreground_seen(state, {out["id"]})
    elif a.op == "wait" and a.ids and state is not None:
        api.foreground_seen(state, {j["id"] for j in out.get("jobs", []) if j["state"] in FINISHED
                                    and j.get("session") == state["session"]})


def main(argv=None):
    try:
        with ExitStack() as following:
            return _main(argv, following)
    except BrokenPipeError:
        # The reader (e.g. head) already closed its pipe. Do not flush it
        # again at interpreter exit or turn this into an internal error.
        with open(os.devnull, "w") as sink:
            for stream in (sys.stdout, sys.stderr):
                if stream in (sys.__stdout__, sys.__stderr__) and stream is not None and not stream.closed:
                    os.dup2(sink.fileno(), stream.fileno())
        return 141
    except Exception as exc:
        path = local.paths()[1] / "controller.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as log:
            traceback.print_exc(file=log)
        message = " ".join(str(exc).splitlines())
        print("gtb: internal error: %s: %s (log: %s) — next: gtb fleet doctor" %
              (type(exc).__name__, message, path), file=sys.stderr)
        return 70


def _main(argv, following):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--json"] and argv[1:2] in (["hook"], ["install"]):
        argv = argv[1:]
    if argv[:1] == ["hook"]:
        from . import agent_hooks
        return agent_hooks.main(argv[1:])
    if argv[:1] == ["install"]:
        from . import install
        return install.main(argv[1:])
    split = argv.index("--") if "--" in argv else len(argv)
    as_json = "--json" in argv[:split]
    p = parser()
    try:
        a = p.parse_args(argv)
        if a.op == "exec":
            prefix = len(argv) - len(a.command)
            while prefix < split and a.command[:1] in (["--detach"], ["--json"]):
                setattr(a, a.command.pop(0)[2:], True)
                prefix += 1
        as_json = a.json
        if a.op == "fleet" and a.action == "init":
            local.fleet(init=True)
        client = Client()
        ctx = local.context()
        ctx["following"] = following
        project = getattr(a, "project", None) or ctx["project"]
        local.project_hosts(project, ctx["profile"].get("hosts", {}))
        with local.session(ctx["session"]) as state:
            state.update(agent=ctx["owner"]["agent"], cwd=ctx["cwd"], project=project, last_used=time.time())
        out, code = dispatch(a, client, ctx)
        if a.op not in ("pump", "wait", "fleet"):
            api.background_pump(local.cache(), 20)
        timeout_text = not as_json and code == 124 and (out.get("timed_out") or out.get("events") == [])
        if a.op in FOOTER and not (a.op == "wait" and ("message" in out or timeout_text)):
            if a.op == "capacity":
                idle = out
            else:
                refresh = a.op not in ("events", "wait", "cancel")
                snaps = out["hosts"] if a.op == "status" else client.footer_hosts(
                    ctx["project"], api.session_state(ctx["session"]), refresh)
                idle = api.capacity(ctx["project"], ctx["session"], snaps)
            # Commit the cursors and shown batches only after stdout has been flushed.
            with local.session(ctx["session"]) as state:
                emit(a, out, code, idle, state)
        else:
            emit(a, out, code, None, None)
        return code
    except BrokenPipeError:
        raise
    except (Failure, ValueError, OSError, subprocess.CalledProcessError) as exc:
        code = exc.code if isinstance(exc, Failure) else 2 if isinstance(exc, ValueError) else 125
        if as_json:
            print(json.dumps(dict(error=str(exc), code=code), ensure_ascii=False))
        else:
            print("gtb:", exc, file=sys.stderr)
        return code
