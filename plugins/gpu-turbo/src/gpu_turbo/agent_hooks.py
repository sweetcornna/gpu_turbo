"""gtb hook：Claude Code / Codex / Antigravity 的 hook 入口。

三家同一套逻辑，输入输出的差异只在 HOSTS 这张表里。数据一律经 gpu_turbo.controller.api 取得（DESIGN 附录 A.4）。
任何异常都静默放行（exit 0、不输出）：hook 出错绝不能卡住会话。
"""
import importlib
import json
import os
import re
import shlex
import signal
import sys
import time

WAIT_S = 86000  # 略短于 hooks.json 里 StopWaiter 的 timeout（86400），先自己干净退出

WAITER_CLAUDE = ("后台起 `gtb wait`，然后结束回合。Bash 工具的参数：`{\"command\": \"gtb wait\", "
                 "\"description\": \"gtb wait\", \"run_in_background\": true, \"timeout\": 3600000}`；"
                 "code mode 的 REPL 里：`await tools.Bash({command: 'gtb wait', description: 'gtb wait', "
                 "run_in_background: true, timeout: 3600000})`。它返回时你会被唤醒（通知里没有输出），只运行 `gtb events` 看详情。")
WAITER_CODEX = ("在当前回合运行 `exec_command({\"cmd\": \"gtb wait\", \"yield_time_ms\": 30000})`。"
                "若返回 session_id，用 write_stdin 等同一进程退出，再运行 `gtb events`。不要向聊天队列发消息。")
WAITER_AGY = ("用后台 run_command 运行 `gtb wait`（参数 `{\"CommandLine\": \"gtb wait\", \"WaitMsBeforeAsync\": 500}`），"
              "然后结束回合；它结束时你会被唤醒并直接看到输出。")
# pending_events 取走的批次已标为已展示；waiter 自己读到的批次没有，仍要经 gtb events 展示一次
SHOWN = "[gpu-turbo] 这些事件已展示，无需再运行 gtb events（被 waiter 返回或自动通知叫醒时仍照常运行，它只列出还没展示过的）。"
WOKEN = ("[gpu-turbo] 这是 waiter 返回：按 gpu-turbo skill 的固定动作先运行 `gtb events`。"
         "上面这一批会在那里再列一次并记为已展示，不要重复处理。")

HOSTS = {
    "claude": dict(session="session_id", loop="stop_hook_active", block="block", camel=False, hint=True, noop=None,
                   waiter=WAITER_CLAUDE),
    "codex": dict(session="session_id", loop="stop_hook_active", block="block", camel=False, hint=True, noop=None,
                  waiter=WAITER_CODEX),
    # agy：防循环看 executionNum（continuationActive 实测不可靠）；PreToolUse 只能给权限决定、没有注入通道，
    # 所以不提示；输出 {} 会被当成拒绝，PreToolUse 无意见时必须什么都不输出。
    "agy": dict(session="conversationId", loop="executionNum", block="continue", camel=True, hint=False, noop="{}",
                waiter=WAITER_AGY),
}

SSH_OPTS_WITH_ARG = set("BbcDEeFIiJLlmOoPpQRSWw")
GPU_SIGNAL = re.compile(
    r"CUDA_VISIBLE_DEVICES=|ASCEND_RT_VISIBLE_DEVICES=|nvidia-smi|npu-smi|\btorchrun\b|\baccelerate\s+launch\b|"
    r"\bdeepspeed\b|\bvllm\s+serve\b|vllm\.entrypoints|sglang\.launch_server|\blmdeploy\s+serve\b|"
    r"\bllamafactory-cli\b|\blm_eval\b|\bpython3?\s+(?:-u\s+)?(?:-m\s+)?\S*(?:train|finetune|sft)\S*")
USES_GTB = re.compile(r"(?:^|[\s;&|(/'\"])(?:gtb|gpu-turbo)(?=$|[\s;&|)'\"])")


def api():
    return importlib.import_module("gpu_turbo.controller.api")


def session_of(h, data):
    return os.environ.get("GPU_TURBO_SESSION") or data[h["session"]]


def inject(h, event, text):
    if h["camel"]:
        return {"injectSteps": [{"systemMessage": {"systemMessage": text}}]}
    return {"hookSpecificOutput": {"hookEventName": event, "additionalContext": text}}


def session_start(h, data, event):
    a = api()
    brief = a.session_brief(session_of(h, data), a.project_of(data["cwd"]))
    return inject(h, event, brief) if brief else None


def prompt(h, data, event):
    a = api()
    events = a.pending_events(session_of(h, data))
    return inject(h, event, a.render(events) + "\n" + SHOWN) if events else None


def grant_text(grants):
    lines = ["[gpu-turbo] 这些预留已授予，但现在没有命令在用："]
    for g in grants:
        lines.append("  %s  %s GPU %s  claim_by %s" % (g["id"], g["host"], ",".join(map(str, g["gpus"])),
                                                       time.strftime("%H:%M:%S", time.localtime(g["claim_by"]))))
    lines.append("用 `gtb exec <id> -- <命令>` 跑起来（跟随到命令结束；每次 exec 结束后认领期限重新计时），"
                 "不需要了就 `gtb release <id>`。过了 claim_by 还没有新的 exec，预留会被收回给别人。")
    return "\n".join(lines)


def idle_text(idle):
    hosts = {}
    for s in idle["slots"]:
        note = "" if s["class"] == "clean" else " " + s["class"]
        hosts.setdefault(s["host"], []).append("GPU%s %.1fG%s" % (s["gpu"], s["free_mib"] / 1024.0, note))
    lines = ["[gpu-turbo] 项目 %s 现在有空闲 GPU：" % idle["project"],
             "  空槽：" + "；".join("%s %s" % (host, ", ".join(cards)) for host, cards in hosts.items())]
    for q in idle["queued"]:
        lines.append("  排队中 %s @%s：%s" % (q["id"], q["host"], q["blocked_reason"] or "等待调度"))
    if idle["unprofiled_hosts"]:
        lines.append("  另有未建档的空闲机器：%s（在那台机器上配好环境后登记进 .gpu-turbo.json，任务才会落上去）"
                     % ", ".join(idle["unprofiled_hosts"]))
    lines += ["空槽就是待办。结束之前二选一：",
              "  1. 把剩余所有能独立跑的工作现在全部交出去（gtb submit --array A-B / -f jobs.jsonl / --after ID；"
              "排队任务放不下就按上面的原因改小 --vram 或改用 --gpus MIN-MAX）；",
              "  2. 确实没有可交的活了：运行 `gtb idle --ack`，并用一句话说明原因。"]
    return "\n".join(lines)


def stop(h, data, event):
    if data.get(h["loop"]):
        return None
    a = api()
    session = session_of(h, data)
    state = a.session_state(session)
    if not state["jobs"]:  # 本会话没提交过任务（读过事件的会话也会有会话文件，不算用过 gtb）
        return None
    found = []
    grants = a.unclaimed_grants(session)
    if grants:
        found.append(("grant", ",".join(sorted(g["id"] for g in grants)), grant_text(grants)))
    if a.has_active_jobs(session) and not a.has_live_waiter(session):
        found.append(("waiter", state["jobs"][-1],
                      "[gpu-turbo] 本会话有任务在跑或排队，但没有 waiter：任务结束、预留获批、出现空槽时没人叫你。" + h["waiter"]))
    idle = a.stop_idle(session, a.project_of(data["cwd"]))
    if idle:
        found.append(("idle", idle["signature"], idle_text(idle)))
    # hook 记不了“空槽已报”，同一签名只拦一次靠 stop_nudged
    found = [(kind, key, text) for kind, key, text in found if state["stop_nudged"].get(kind) != key]
    if not found:
        return None
    for kind, key, _ in found:
        a.mark_stop_nudged(session, kind, key)
    return {"decision": h["block"], "reason": "\n\n".join(text for _, _, text in found)}


def ssh_targets(command):
    lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        words = iter(list(lexer))
    except ValueError:
        words = iter(command.split())
    targets = []
    for word in words:
        if os.path.basename(word) != "ssh":
            continue
        for arg in words:
            if not arg.startswith("-"):
                targets.append(arg.rsplit("@", 1)[-1])
                break
            if len(arg) == 2 and arg[1] in SSH_OPTS_WITH_ARG:
                next(words, None)
    return targets


def pre_tool_use(h, data, event):
    if not h["hint"]:
        return None
    command = data["toolCall"]["args"].get("CommandLine") if h["camel"] else data["tool_input"].get("command")
    if not command or not GPU_SIGNAL.search(command) or USES_GTB.search(command):
        return None
    targets = ssh_targets(command)
    if not targets:
        return None
    fleet = set(api().fleet_aliases())
    hit = [t for t in targets if t in fleet]
    if not hit:
        return None
    return inject(h, event, "[gpu-turbo] 这条命令像是绕过调度器直接在 fleet 机器 %s 上挑卡或起 GPU 任务。"
                            "改用 `gtb submit` / `gtb run`：调度器负责选机选卡、记账、排队，不会和别的会话撞卡；看卡用 `gtb status`。"
                            "要看远端的文件或环境，用 `gtb run -H %s --gpus 0 -- '<命令>'`，也不要自己 ssh。" % (hit[0], hit[0]))


def stop_waiter(h, data):
    a = api()
    session = session_of(h, data)
    # 没有活跃任务就不等；已有存活的 waiter（后台 gtb wait 或别的 StopWaiter）也不等
    if not a.has_active_jobs(session) or not a.register_waiter(session, "stop-hook"):
        return 0
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        # 被后台 gtb wait 接管时返回 []，安静退出
        events = a.wait_actionable(session, a.project_of(data["cwd"]), WAIT_S)
    finally:
        a.clear_waiter(session)
    if not events:
        return 0
    sys.stderr.write(a.render(events) + "\n" + WOKEN + "\n")
    return 2


EVENTS = {"SessionStart": session_start, "UserPromptSubmit": prompt, "PreInvocation": prompt,
          "Stop": stop, "PreToolUse": pre_tool_use}


def main(argv):
    try:
        if len(argv) != 3 or argv[0] != "--host":
            raise ValueError("usage: gtb hook --host claude|codex|agy <Event>")
        h, event = HOSTS[argv[1]], argv[2]
        data = json.load(sys.stdin)
        # controller 第一次建会话文件时按进程 cwd 记 cwd / project；agy 的 hook 是在插件目录里跑的
        os.chdir(data["cwd"])
        if event == "StopWaiter":
            return stop_waiter(h, data)
        out = EVENTS[event](h, data, event)
    except Exception:
        return 0
    if out is not None:
        print(json.dumps(out))
    elif h["noop"] and event != "PreToolUse":
        print(h["noop"])
    return 0
