import inspect
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

from gpu_turbo import agent_hooks

ROOT = Path(__file__).resolve().parents[2]
PLUGIN = ROOT / "plugins/gpu-turbo"
FIXTURES = Path(__file__).resolve().parent / "fixtures"
PROMPT = {"claude": "UserPromptSubmit", "codex": "UserPromptSubmit", "agy": "PreInvocation"}
SLOT = {"host": "v100x4", "gpu": 0, "class": "clean", "free_mib": 31978, "profiled": True}
IDLE = {"project": "demo-proj", "ts": 0, "slots": [SLOT], "cpu": [], "unprofiled_hosts": [], "queued": [],
        "signature": "s1"}


def fixture(host, name):
    return json.loads((FIXTURES / host / (name + ".json")).read_text())


def with_command(host, data, command):
    if host == "agy":
        data["toolCall"]["args"]["CommandLine"] = command
    else:
        data["tool_input"]["command"] = command
    return data


class FakeApi:
    """controller/api.py 里 hook 用到的那些函数；返回值的形状照真实实现。"""

    def __init__(self, **kw):
        self.calls = []
        self.fail = False
        self.state = {"jobs": ["j-1"], "stop_nudged": {}}
        self.brief = ""
        self.events = []
        self.idle = None
        self.grants = []
        self.active = False
        self.live_waiter = False
        self.wait_result = []
        self.aliases = ["3090", "lab-3090", "l40", "lab-l40", "4090x4", "4090x2", "v100x4"]
        self.__dict__.update(kw)

    def __getattr__(self, name):
        raise AttributeError(name)

    def _call(self, name, *args):
        self.calls.append((name,) + args)
        if self.fail:
            raise OSError("cache unreadable")

    def project_of(self, cwd):
        self._call("project_of", cwd)
        return "demo-proj"

    def fleet_aliases(self):
        self._call("fleet_aliases")
        return self.aliases

    def session_brief(self, session, project):
        self._call("session_brief", session, project)
        return self.brief

    def pending_events(self, session):
        self._call("pending_events", session)
        events, self.events = self.events, []
        return events

    def stop_idle(self, session, project):
        self._call("stop_idle", session, project)
        return self.idle

    def unclaimed_grants(self, session):
        self._call("unclaimed_grants", session)
        return self.grants

    def has_active_jobs(self, session):
        self._call("has_active_jobs", session)
        return self.active

    def has_live_waiter(self, session):
        self._call("has_live_waiter", session)
        return self.live_waiter

    def session_state(self, session):
        self._call("session_state", session)
        return self.state

    def mark_stop_nudged(self, session, kind, key):
        self._call("mark_stop_nudged", session, kind, key)
        self.state["stop_nudged"][kind] = key

    def register_waiter(self, session, kind):
        self._call("register_waiter", session, kind)
        if self.live_waiter:
            return False
        self.live_waiter = True
        return True

    def clear_waiter(self, session):
        self._call("clear_waiter", session)
        self.live_waiter = False

    def wait_actionable(self, session, project, timeout_s):
        self._call("wait_actionable", session, project, timeout_s)
        return self.wait_result

    def render(self, events):
        self._call("render", events)
        return "gtb: %d events. Details below / gtb events\n%s" % (len(events), "\n".join(e["kind"] for e in events))

    def called(self, name):
        return [c for c in self.calls if c[0] == name]


_CWD = tempfile.TemporaryDirectory(prefix="gtb-proj-")  # 解释器退出时清理
CWD = _CWD.name


def run(api, host, event, data, argv=None):
    if isinstance(data, dict):
        data = dict(data, cwd=CWD)
    stdin = io.StringIO(data if isinstance(data, str) else json.dumps(data))
    here = os.getcwd()
    out, err = io.StringIO(), io.StringIO()
    env = {k: v for k, v in os.environ.items() if k != "GPU_TURBO_SESSION"}
    with mock.patch.dict(sys.modules, {"gpu_turbo.controller.api": api}), \
            mock.patch.dict(os.environ, env, clear=True), mock.patch("signal.signal"), \
            mock.patch.object(sys, "stdin", stdin), mock.patch.object(sys, "stdout", out), \
            mock.patch.object(sys, "stderr", err):
        try:
            code = agent_hooks.main(argv or ["--host", host, event])
        finally:
            os.chdir(here)
    return code, out.getvalue(), err.getvalue()


class ApiContractTests(unittest.TestCase):
    def test_fake_api_matches_the_real_one(self):
        # hook 出错静默放行，api 改名或改参数时只有这里会报出来
        from gpu_turbo.controller import api as real
        for name, fake in inspect.getmembers(FakeApi, inspect.isfunction):
            if name.startswith("_") or name == "called":
                continue
            with self.subTest(name=name):
                args = list(inspect.signature(fake).parameters)[1:]
                inspect.signature(getattr(real, name)).bind(*args)


class OutputFormatTests(unittest.TestCase):
    def test_inject_formats(self):
        for host in ("claude", "codex", "agy"):
            for event in ("SessionStart", PROMPT[host]):
                with self.subTest(host=host, event=event):
                    api = FakeApi(brief="demo-proj: 2 running on l40", events=[{"kind": "job.finished"}])
                    code, out, _ = run(api, host, event, fixture(host, event))
                    # 注入的事件已由 pending_events 标为已展示，文案要告诉 agent 不必再跑 gtb events
                    text = ("demo-proj: 2 running on l40" if event == "SessionStart" else
                            api.render([{"kind": "job.finished"}]) + "\n" + agent_hooks.SHOWN)
                    want = ({"injectSteps": [{"systemMessage": {"systemMessage": text}}]} if host == "agy" else
                            {"hookSpecificOutput": {"hookEventName": event, "additionalContext": text}})
                    self.assertEqual((code, json.loads(out)), (0, want))
                    if event == "SessionStart":  # 项目名交给 api.project_of(stdin 的 cwd)
                        self.assertEqual(api.called("project_of"), [("project_of", CWD)])
                        self.assertEqual(api.called("session_brief")[0][2], "demo-proj")
                    # 没有内容时：Claude / Codex 不输出，agy 输出实测过的 {}
                    code, out, _ = run(FakeApi(), host, event, fixture(host, event))
                    self.assertEqual((code, out.strip()), (0, "{}" if host == "agy" else ""))

    def test_stop_block_formats(self):
        claim_by = 1796462400.0
        for host, decision in (("claude", "block"), ("codex", "block"), ("agy", "continue")):
            with self.subTest(host=host):
                api = FakeApi(grants=[{"id": "j-3k9x2m7qab", "host": "l40", "gpus": [1], "claim_by": claim_by}])
                code, out, _ = run(api, host, "Stop", fixture(host, "Stop"))
                result = json.loads(out)
                self.assertEqual((code, sorted(result), result["decision"]), (0, ["decision", "reason"], decision))
                self.assertIn("gtb exec", result["reason"])
                self.assertIn("j-3k9x2m7qab", result["reason"])
                self.assertIn("claim_by " + time.strftime("%H:%M:%S", time.localtime(claim_by)), result["reason"])

    def test_pre_tool_use_formats(self):
        command = "ssh 3090 'cd /data/x && CUDA_VISIBLE_DEVICES=6 python train.py --lr 3e-4'"
        for host in ("claude", "codex"):
            with self.subTest(host=host):
                code, out, _ = run(FakeApi(), host, "PreToolUse", with_command(host, fixture(host, "PreToolUse"), command))
                result = json.loads(out)["hookSpecificOutput"]
                self.assertEqual((code, result["hookEventName"]), (0, "PreToolUse"))
                self.assertIn("3090", result["additionalContext"])
                self.assertIn("gtb submit", result["additionalContext"])
                self.assertIn("gtb run -H 3090 --gpus 0", result["additionalContext"])
        api = FakeApi()
        code, out, _ = run(api, "agy", "PreToolUse", with_command("agy", fixture("agy", "PreToolUse"), command))
        self.assertEqual((code, out, api.calls), (0, "", []))


class HookConfigTests(unittest.TestCase):
    def commands(self, hooks):
        return {event: [h["command"] for entry in entries for h in entry.get("hooks", [entry])]
                for event, entries in hooks.items()}

    def test_each_host_calls_its_own_launcher_form(self):
        claude = json.loads((PLUGIN / "hooks/hooks.json").read_text())["hooks"]
        codex = json.loads((PLUGIN / ".codex-plugin/plugin.json").read_text())["hooks"]["hooks"]
        agy = json.loads((PLUGIN / "hooks.json").read_text())["gpu-turbo"]
        cases = [(claude, '"${CLAUDE_PLUGIN_ROOT}/bin/gtb" hook --host claude ',
                  ["PreToolUse", "SessionStart", "Stop", "UserPromptSubmit"]),
                 (codex, '"${PLUGIN_ROOT}/bin/gtb" hook --host codex ', ["PreToolUse", "SessionStart", "Stop", "UserPromptSubmit"]),
                 # agy：不靠可执行位；不注册 PreToolUse（只能给权限决定）
                 (agy, "sh ./bin/gtb hook --host agy ", ["PreInvocation", "SessionStart", "Stop"])]
        for hooks, prefix, events in cases:
            with self.subTest(prefix=prefix):
                commands = self.commands(hooks)
                self.assertEqual(sorted(commands), events)
                for event, lines in commands.items():
                    for line in lines:
                        self.assertTrue(line.startswith(prefix), line)
                        self.assertIn(line[len(prefix):], (event, "StopWaiter"))


class StopTests(unittest.TestCase):
    def stop(self, api, host="claude", name="Stop"):
        code, out, _ = run(api, host, "Stop", fixture(host, name))
        self.assertEqual(code, 0)
        return json.loads(out)["reason"] if out.strip() not in ("", "{}") else None

    def test_each_kind_blocks_once_per_key(self):
        grant = {"id": "j-r1", "host": "l40", "gpus": [0, 2], "claim_by": 1796462400.0}
        cases = [
            ("grant", dict(grants=[grant]), lambda api: api.grants.append(dict(grant, id="j-r2")), "gtb release"),
            ("waiter", dict(active=True), lambda api: api.state["jobs"].append("j-2"), "gtb wait"),
            ("idle", dict(idle=IDLE), lambda api: setattr(api, "idle", dict(IDLE, signature="s2")), "gtb idle --ack"),
        ]
        for kind, setup, change, needle in cases:
            with self.subTest(kind=kind):
                api = FakeApi(**setup)
                self.assertIn(needle, self.stop(api))
                self.assertIsNone(self.stop(api))
                change(api)
                self.assertIn(needle, self.stop(api))
                self.assertEqual([c[2] for c in api.called("mark_stop_nudged")], [kind, kind])
        self.assertEqual(api.called("stop_idle")[0], ("stop_idle", "00000008-0000-4000-8000-000000000008", "demo-proj"))

    def test_waiter_nudge_names_the_host_specific_way(self):
        # 照抄就能用的调用：工具超时要长过 gtb wait 自己的 25 min
        for host, needles in (("claude", ["run_in_background", '"timeout": 3600000', "tools.Bash(", "gtb events"]),
                              ("codex", ["当前回合", '"cmd": "gtb wait"', "write_stdin"]),
                              ("agy", ["后台 run_command", '"CommandLine": "gtb wait"'])):
            with self.subTest(host=host):
                reason = self.stop(FakeApi(active=True), host)
                for needle in needles:
                    self.assertIn(needle, reason)

    def test_loop_guard(self):
        for host in ("claude", "codex", "agy"):
            with self.subTest(host=host):
                api = FakeApi(active=True, idle=IDLE, grants=[{"id": "j-r1", "host": "l40", "gpus": [1], "claim_by": 0.0}])
                self.assertIsNone(self.stop(api, host, "Stop-active"))
                self.assertEqual(api.calls, [])

    def test_quiet_when_unused_or_nothing_due(self):
        unused = FakeApi(state={"jobs": [], "cursors": {"l40": 3}, "stop_nudged": {}}, idle=IDLE)
        self.assertIsNone(self.stop(unused))
        self.assertEqual(unused.called("stop_idle"), [])
        self.assertIsNone(self.stop(FakeApi(active=True, live_waiter=True)))

    def test_idle_text_is_actionable(self):
        idle = dict(IDLE, unprofiled_hosts=["4090x4"],
                    slots=[SLOT, dict(SLOT, gpu=1), dict(SLOT, host="3090", gpu=6, free_mib=22528, **{"class": "ext"})],
                    queued=[{"id": "j-big", "host": "l40", "blocked_reason": "need 40000 MiB on 1 GPU; best is GPU2 with 4198"}])
        reason = self.stop(FakeApi(idle=idle))
        for needle in ("demo-proj", "v100x4 GPU0 31.2G, GPU1 31.2G", "3090 GPU6 22.0G ext", "j-big",
                       "best is GPU2 with 4198", "gtb submit --array", "gtb idle --ack"):
            self.assertIn(needle, reason)
        slots_line, = [line for line in reason.splitlines() if "空槽：" in line]
        self.assertNotIn("4090x4", slots_line)  # 未建档机器单列一行
        self.assertIn(".gpu-turbo.json", [line for line in reason.splitlines() if "4090x4" in line][0])


class StopWaiterTests(unittest.TestCase):
    def test_existing_waiter_exits_at_once(self):
        api = FakeApi(active=True, live_waiter=True)
        self.assertEqual(run(api, "claude", "StopWaiter", fixture("claude", "Stop")), (0, "", ""))
        self.assertEqual(api.called("wait_actionable"), [])

    def test_wakes_with_exit_2(self):
        api = FakeApi(active=True, wait_result=[{"kind": "job.finished"}, {"kind": "capacity.idle"}])
        code, out, err = run(api, "claude", "StopWaiter", fixture("claude", "Stop"))
        self.assertEqual((code, out), (2, ""))
        self.assertTrue(err.startswith("gtb: 2 events"))
        self.assertIn("gtb events", err.splitlines()[-1])  # waiter 读到的批次没标已展示，要经 gtb events 处理
        self.assertEqual(api.called("register_waiter")[0][2], "stop-hook")
        self.assertEqual(api.called("wait_actionable")[0][2], "demo-proj")
        self.assertFalse(api.live_waiter)

    def test_quiet_exit_without_events_or_active_jobs(self):
        api = FakeApi(active=True)  # 也是被后台 gtb wait 接管时的样子：wait_actionable 返回 []
        self.assertEqual(run(api, "claude", "StopWaiter", fixture("claude", "Stop")), (0, "", ""))
        self.assertFalse(api.live_waiter)
        api = FakeApi(active=False)
        self.assertEqual(run(api, "claude", "StopWaiter", fixture("claude", "Stop")), (0, "", ""))
        self.assertEqual(api.called("register_waiter"), [])


class PreToolUseTests(unittest.TestCase):
    BYPASS = ["ssh 3090 'CUDA_VISIBLE_DEVICES=0 python train.py'",
              "ssh -o BatchMode=yes lab-l40 nvidia-smi --query-gpu=index,memory.free --format=csv",
              'cd x && ssh me@4090x2 "cd /dev/shm/p && torchrun --nproc_per_node 2 train.py"',
              "ssh -p 22 -t v100x4 vllm serve Qwen/Qwen3-8B --port 8000"]
    QUIET = ["echo hi", "ssh 3090 'ls /data; df -h'", "ssh win-pc nvidia-smi", "CUDA_VISIBLE_DEVICES=0 python train.py",
             "gtb submit --gpus 1 -- python train.py", "ssh 3090 nvidia-smi; gtb status", "scp 3090:/data/a.txt ."]

    def test_hint_only_for_fleet_bypass(self):
        for host, name in (("claude", "PreToolUse"), ("claude", "PreToolUse-codemode"), ("codex", "PreToolUse")):
            for command in self.BYPASS:
                with self.subTest(host=host, command=command):
                    code, out, _ = run(FakeApi(), host, "PreToolUse", with_command(host, fixture(host, name), command))
                    self.assertIn("gtb", json.loads(out)["hookSpecificOutput"]["additionalContext"])
            for command in self.QUIET:
                with self.subTest(host=host, command=command):
                    api = FakeApi()
                    self.assertEqual(run(api, host, "PreToolUse", with_command(host, fixture(host, name), command)),
                                     (0, "", ""))

    def test_hosts_outside_the_fleet_are_not_flagged(self):
        api = FakeApi(aliases=[])
        command = self.BYPASS[0]
        self.assertEqual(run(api, "claude", "PreToolUse", with_command("claude", fixture("claude", "PreToolUse"), command)),
                         (0, "", ""))


class SilentFallbackTests(unittest.TestCase):
    def test_api_errors_pass_silently(self):
        for host in ("claude", "codex", "agy"):
            cases = [("SessionStart", "SessionStart"), (PROMPT[host], PROMPT[host]), ("Stop", "Stop"),
                     ("PreToolUse", "PreToolUse"), ("StopWaiter", "Stop")]
            for event, name in cases:
                data = fixture(host, name)
                if event == "PreToolUse":
                    with_command(host, data, PreToolUseTests.BYPASS[0])
                with self.subTest(host=host, event=event):
                    self.assertEqual(run(FakeApi(fail=True, active=True), host, event, data), (0, "", ""))

    def test_missing_api_bad_input_and_bad_argv(self):
        self.assertEqual(run(None, "claude", "Stop", fixture("claude", "Stop")), (0, "", ""))
        self.assertEqual(run(FakeApi(), "claude", "Stop", "not json"), (0, "", ""))
        self.assertEqual(run(FakeApi(), "claude", "Stop", fixture("claude", "Stop"), argv=["Stop"]), (0, "", ""))
        self.assertEqual(run(FakeApi(), "claude", "Nope", fixture("claude", "Stop")), (0, "", ""))


if __name__ == "__main__":
    unittest.main()
