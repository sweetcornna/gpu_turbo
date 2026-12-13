import json
import os
from pathlib import Path
import sqlite3
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch

from gpu_turbo.controller import local, output, remote, transport
from gpu_turbo.controller.client import Client
from gpu_turbo.node import daemon, mps, probe, store
from gpu_turbo.node.common import DEFAULTS, HASH_OPTIONAL, VERSION, detect_backend, home_dir, policy, policy_hash, service_env
from tests.hooks.test_agent_hooks import FakeApi, fixture, run as run_hook, with_command
from tests.kernel.test_npu_probe import (
    A3_4DIE_INFO, A3_4DIE_MAP, A3_CONTAINER_INFO, A3_CONTAINER_MAP_5COL,
    HEADER_ONLY_INFO, HEADER_ONLY_MAP,
)

FAKE_NPU_SCRIPT = """#!/usr/bin/env python3
import json
import os
from pathlib import Path
import sys
import time

state_path = Path(os.environ["FAKE_NPU_STATE"])
state = json.loads(state_path.read_text())
log_path = state_path.with_name("calls.log")
with log_path.open("a") as f:
    f.write(json.dumps(sys.argv[1:]) + "\\n")

if state.get("delay"):
    time.sleep(state["delay"])
if state.get("fail"):
    sys.stderr.write("npu-smi failed\\n")
    sys.exit(1)

args = sys.argv[1:]
if args == ["info", "-m"]:
    sys.stdout.write(state.get("info_m", ""))
elif args == ["info"]:
    idx_file = state_path.with_name("info_count.txt")
    n = int(idx_file.read_text()) if idx_file.exists() else 0
    idx_file.write_text(str(n + 1))
    samples = state.get("info_samples", [state.get("info", "")])
    sys.stdout.write(samples[min(n, len(samples) - 1)])
else:
    sys.exit(2)
"""


def _write_fake_proc(root):
    proc = root / "proc"
    proc.mkdir()
    (proc / "meminfo").write_text("MemTotal:       524288000 kB\nMemAvailable:   400000000 kB\n")
    (proc / "stat").write_text("cpu  100 0 50 850 0 0 0 0 0 0\n")
    return proc


class NpuNodeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="npu-test-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.fake_npu = self.root / "fake_npu_smi.py"
        self.fake_npu.write_text(FAKE_NPU_SCRIPT)
        self.fake_npu.chmod(0o755)
        self.state_file = self.root / "npu_state.json"

    def set_npu_state(self, **data):
        self.state_file.write_text(json.dumps(data))
        for name in ("calls.log", "info_count.txt"):
            (self.root / name).unlink(missing_ok=True)

    def test_detect_backend_matrix(self):
        clean_env = {k: v for k, v in os.environ.items()
                     if k not in ("GPU_TURBO_NVIDIA_SMI", "GPU_TURBO_NPU_SMI", "GPU_TURBO_ACCELERATOR")}
        with patch.dict(os.environ, clean_env, clear=True):
            # Explicit policy accelerator overrides auto-detection.
            self.assertEqual(detect_backend({"accelerator": "npu"}), ("npu", "npu-smi"))
            self.assertEqual(detect_backend({"accelerator": "nvidia"}), ("nvidia", "nvidia-smi"))
            with patch.dict(os.environ, {"GPU_TURBO_NPU_SMI": "/fake/npu-smi"}):
                self.assertEqual(detect_backend({"accelerator": "npu"}), ("npu", "/fake/npu-smi"))
                self.assertEqual(detect_backend({"accelerator": "nvidia"}), ("nvidia", "nvidia-smi"))
                # In auto mode, explicit GPU_TURBO_NPU_SMI selects NPU even if real nvidia-smi exists in PATH.
                with patch("shutil.which", side_effect=lambda name, **kw: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None):
                    self.assertEqual(detect_backend({"accelerator": "auto"}), ("npu", "/fake/npu-smi"))
                    self.assertEqual(detect_backend({}), ("npu", "/fake/npu-smi"))
            # Explicit GPU_TURBO_ACCELERATOR env var when policy is unset/auto.
            with patch.dict(os.environ, {"GPU_TURBO_ACCELERATOR": "npu"}):
                self.assertEqual(detect_backend({}), ("npu", "npu-smi"))
                self.assertEqual(detect_backend({"accelerator": "auto"}), ("npu", "npu-smi"))
                self.assertEqual(detect_backend({"accelerator": "nvidia"}), ("nvidia", "nvidia-smi"))
            # Auto mode with PATH detection only.
            with patch("shutil.which", side_effect=lambda name, **kw: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None):
                self.assertEqual(detect_backend({}), ("nvidia", "nvidia-smi"))
            with patch("shutil.which", side_effect=lambda name, **kw: "/usr/local/bin/npu-smi" if name == "npu-smi" else None):
                self.assertEqual(detect_backend({}), ("npu", "npu-smi"))
            with patch("shutil.which", return_value=None):
                self.assertEqual(detect_backend({}), ("nvidia", "nvidia-smi"))
            # Explicit GPU_TURBO_NVIDIA_SMI takes priority over GPU_TURBO_NPU_SMI in auto mode.
            with patch.dict(os.environ, {"GPU_TURBO_NVIDIA_SMI": "/fake/nv", "GPU_TURBO_NPU_SMI": "/fake/npu"}):
                self.assertEqual(detect_backend({}), ("nvidia", "/fake/nv"))

    def test_measure_npu_queries_brackets_and_no_gpus(self):
        fake_proc = _write_fake_proc(self.root)
        p = policy(self.root, {"host": "a3-host", "accelerator": "npu", "probe_timeout_s": 5})

        # 1. Healthy 4-die A3 with two-sample process bracket; MPS role scanning is skipped even with mps_root.
        info2 = A3_4DIE_INFO.replace("| 0       0                 | 1001          | python                   | 1000                    |",
                                     "| 0       0                 | 1001          | python                   | 1500                    |\n"
                                     "| 0       0                 | 9999          | transient                | 200                     |")
        self.set_npu_state(info_m=A3_4DIE_MAP, info_samples=[A3_4DIE_INFO, info2])
        env = {"GPU_TURBO_NPU_SMI": str(self.fake_npu), "FAKE_NPU_STATE": str(self.state_file)}
        with patch.dict(os.environ, env), patch.object(probe, "PROC", fake_proc), \
                patch.object(mps, "roles", side_effect=AssertionError("must not call mps.roles on NPU")):
            raw = probe.measure(p, {}, [], set(), mps_root=self.root / "mps")
        calls = [json.loads(line) for line in (self.root / "calls.log").read_text().splitlines()]
        self.assertEqual(calls, [["info", "-m"], ["info"], ["info"]])
        self.assertFalse(raw["no_gpus"])
        self.assertEqual(raw["failures"], [])
        self.assertEqual(len(raw["cards"]), 4)
        self.assertTrue(all(c["mps"] is False for c in raw["cards"]))
        self.assertEqual(raw["cards"][0]["apps"], [
            {"pid": 1001, "used_mib": 1000, "util": None},
            {"pid": 9999, "used_mib": 0, "util": None},
        ])

        # 2. Unhealthy die reports failure and keeps no_gpus=False.
        warn = A3_4DIE_INFO.replace("| 0     Ascend910           | OK            | -",
                                    "| 0     Ascend910           | Alarm         | -")
        self.set_npu_state(info_m=A3_4DIE_MAP, info_samples=[warn, warn])
        with patch.dict(os.environ, env), patch.object(probe, "PROC", fake_proc):
            raw_warn = probe.measure(p, raw, [], set())
        self.assertFalse(raw_warn["no_gpus"])
        self.assertEqual(raw_warn["failures"], ["unhealthy NPU 1"])

        # 3. Clean 0-NPU output sets no_gpus=True with no failures.
        self.set_npu_state(info_m=HEADER_ONLY_MAP, info_samples=[HEADER_ONLY_INFO, HEADER_ONLY_INFO])
        with patch.dict(os.environ, env), patch.object(probe, "PROC", fake_proc):
            raw_empty = probe.measure(p, {}, [], set())
        self.assertTrue(raw_empty["no_gpus"])
        self.assertEqual(raw_empty["cards"], [])
        self.assertEqual(raw_empty["failures"], [])

        # 4. Garbage exit-0 output does NOT claim no_gpus=True and records failure.
        self.set_npu_state(info_m="dcmi init error\n", info_samples=["dcmi init error\n", "dcmi init error\n"])
        with patch.dict(os.environ, env), patch.object(probe, "PROC", fake_proc):
            raw_garbage = probe.measure(p, {}, [], set())
        self.assertFalse(raw_garbage["no_gpus"])
        self.assertIn("invalid npu-smi output", raw_garbage["failures"])

        # 5. Command failure preserves previous cards as unhealthy and keeps no_gpus=False.
        self.set_npu_state(fail=True)
        with patch.dict(os.environ, env), patch.object(probe, "PROC", fake_proc):
            raw_fail = probe.measure(p, raw, [], set())
        self.assertFalse(raw_fail["no_gpus"])
        self.assertEqual([c["healthy"] for c in raw_fail["cards"]], [False, False, False, False])
        self.assertTrue(raw_fail["failures"])

        # 6. Timeout preserves previous cards as unhealthy and keeps no_gpus=False.
        p_fast = policy(self.root, {"host": "a3-host", "accelerator": "npu", "probe_timeout_s": 0.2})
        self.set_npu_state(delay=1.5, info_m=A3_4DIE_MAP, info_samples=[A3_4DIE_INFO, A3_4DIE_INFO])
        with patch.dict(os.environ, env), patch.object(probe, "PROC", fake_proc):
            raw_to = probe.measure(p_fast, raw, [], set())
        self.assertFalse(raw_to["no_gpus"])
        self.assertEqual([c["healthy"] for c in raw_to["cards"]], [False, False, False, False])
        self.assertTrue(raw_to["failures"])

        # 7. Auto mode fallback when neither nvidia-smi nor npu-smi exists fails cleanly.
        p_auto = policy(self.root, {"host": "cpu-only", "probe_timeout_s": 2})
        with patch.dict(os.environ, {"PATH": str(self.root / "empty-bin")}, clear=True), \
                patch.object(probe, "PROC", fake_proc):
            raw_none = probe.measure(p_auto, {}, [], set())
        self.assertFalse(raw_none["no_gpus"])
        self.assertEqual(raw_none["cards"], [])
        self.assertTrue(raw_none["failures"])

    def test_launch_spec_ascend_vs_cuda_env_and_mps_skip(self):
        job = {
            "id": "j-npu1",
            "group": None,
            "array_index": None,
            "host": "a3",
            "res": {"cpus": 8, "mem_mib": 16384, "exclusive": False, "vram_mib": 32768, "mps": True},
            "granted_cpus": 8,
            "variants": {"a3": {"cwd": "/work", "setup": "source /usr/local/Ascend/set_env.sh", "env": {"FOO": "bar"}}},
        }
        run = {"run_id": "r-npu1", "n": 1, "nonce": "abc123", "command": "python bench.py", "log": "/tmp/r-npu1.log"}
        npu_alloc = [
            {"gpu_index": 0, "gpu_uuid": "NPU-7-0-0", "reserved_mib": 32768, "total_mib": 65536},
            {"gpu_index": 1, "gpu_uuid": "NPU-7-1-1", "reserved_mib": 32768, "total_mib": 65536},
        ]
        # 1. Multi-die NPU allocation detected by UUID even without accelerator policy field.
        p_auto = policy(self.root, {"host": "a3"})
        self.assertTrue(p_auto["mps"])  # MPS is on by default in 0.2.13.
        spec = store.launch_spec(self.root, job, run, p_auto, npu_alloc)
        env = spec["env"]
        self.assertEqual(env["ASCEND_RT_VISIBLE_DEVICES"], "0,1")
        self.assertEqual(env["GPU_TURBO_MPS"], "0")
        self.assertNotIn("mps", spec)
        for cuda_var in ("CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES",
                         "CUDA_MPS_PIPE_DIRECTORY", "CUDA_MPS_LOG_DIRECTORY", "CUDA_MPS_PINNED_DEVICE_MEM_LIMIT"):
            self.assertNotIn(cuda_var, env)
        self.assertEqual(env["GPU_TURBO_GPUS"], "0,1")
        self.assertEqual(env["GPU_TURBO_NUM_GPUS"], "2")
        self.assertEqual(env["GPU_TURBO_GPU_UUIDS"], "NPU-7-0-0,NPU-7-1-1")
        self.assertEqual(env["GPU_TURBO_VRAM_MIB"], "32768,32768")
        self.assertEqual(env["GPU_TURBO_VRAM_FRACTION"], "0.5,0.5")
        self.assertEqual(env["GPU_TURBO_JOB"], "j-npu1")
        self.assertEqual(env["GPU_TURBO_NONCE"], "abc123")
        self.assertEqual(env["FOO"], "bar")

        # 1b. Single-die shared NPU job MUST skip CUDA MPS even when policy mps=True (0.2.13 default!).
        p_npu = policy(self.root, {"host": "a3", "accelerator": "npu"})
        for pol in (p_auto, p_npu):
            single_npu = store.launch_spec(self.root, job, run, pol, npu_alloc[:1])
            self.assertNotIn("mps", single_npu)
            self.assertEqual(single_npu["env"]["ASCEND_RT_VISIBLE_DEVICES"], "0")
            self.assertEqual(single_npu["env"]["GPU_TURBO_MPS"], "0")
            for cuda_var in ("CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES",
                             "CUDA_MPS_PIPE_DIRECTORY", "CUDA_MPS_LOG_DIRECTORY"):
                self.assertNotIn(cuda_var, single_npu["env"])

        # 1c. mps.start / mps.reap never spawn nvidia-cuda-mps-control for NPU cards or NPU hosts.
        with patch("subprocess.run", side_effect=AssertionError("must never spawn nvidia-cuda-mps-control on NPU")):
            with self.assertRaises(mps.Unavailable):
                mps.start(self.root, p_auto, "NPU-7-0-0")
            with self.assertRaises(mps.Unavailable):
                mps.start(self.root, p_npu, "GPU-abcd-1234")
            mps_dir = mps.folder(self.root, p_npu, "NPU-7-0-0")
            (mps_dir / "pipe").mkdir(parents=True)
            (mps_dir / "uuid").write_text("NPU-7-0-0")
            mps.reap(self.root, p_npu, set(), {}, 1000)
            mps.reap(self.root, p_auto, set(), {}, 1000)

        # 2. CPU-only job on NPU host gets empty ASCEND_RT_VISIBLE_DEVICES and no CUDA/MPS vars.
        cpu_spec = store.launch_spec(self.root, job, run, p_npu, [])
        self.assertEqual(cpu_spec["env"]["ASCEND_RT_VISIBLE_DEVICES"], "")
        self.assertEqual(cpu_spec["env"]["GPU_TURBO_MPS"], "0")
        self.assertNotIn("mps", cpu_spec)
        for cuda_var in ("CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"):
            self.assertNotIn(cuda_var, cpu_spec["env"])

        # 3. CPU-only job on auto-detected NPU host (via GPU_TURBO_NPU_SMI).
        with patch.dict(os.environ, {"GPU_TURBO_NPU_SMI": str(self.fake_npu)}, clear=False):
            env_without_nv = {k: v for k, v in os.environ.items() if k != "GPU_TURBO_NVIDIA_SMI"}
            with patch.dict(os.environ, env_without_nv, clear=True):
                cpu_auto = store.launch_spec(self.root, job, run, p_auto, [])
        self.assertEqual(cpu_auto["env"]["ASCEND_RT_VISIBLE_DEVICES"], "")
        self.assertNotIn("CUDA_VISIBLE_DEVICES", cpu_auto["env"])

        # 4. NVIDIA allocation preserves exact existing CUDA/NVIDIA/MPS behavior.
        gpu_alloc = [{"gpu_index": 2, "gpu_uuid": "GPU-abcd-1234", "reserved_mib": 12288, "total_mib": 24576}]
        gpu_mps_spec = store.launch_spec(self.root, job, run, p_auto, gpu_alloc)
        self.assertEqual(gpu_mps_spec["mps"], "GPU-abcd-1234")
        self.assertEqual(gpu_mps_spec["env"]["GPU_TURBO_MPS"], "1")
        self.assertEqual(gpu_mps_spec["env"]["CUDA_VISIBLE_DEVICES"], "GPU-abcd-1234")
        self.assertIn("CUDA_MPS_PIPE_DIRECTORY", gpu_mps_spec["env"])
        self.assertNotIn("ASCEND_RT_VISIBLE_DEVICES", gpu_mps_spec["env"])

        p_no_mps = policy(self.root, {"host": "a3", "mps": False})
        gpu_spec = store.launch_spec(self.root, job, run, p_no_mps, gpu_alloc)
        self.assertNotIn("mps", gpu_spec)
        self.assertEqual(gpu_spec["env"]["GPU_TURBO_MPS"], "0")
        self.assertEqual(gpu_spec["env"]["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
        self.assertEqual(gpu_spec["env"]["CUDA_VISIBLE_DEVICES"], "2")
        self.assertEqual(gpu_spec["env"]["NVIDIA_VISIBLE_DEVICES"], "2")
        self.assertNotIn("ASCEND_RT_VISIBLE_DEVICES", gpu_spec["env"])

    def test_daemon_dispatch_skips_mps_on_npu(self):
        db = sqlite3.connect(":memory:", isolation_level=None)
        self.addCleanup(db.close)
        db.row_factory = sqlite3.Row
        db.executescript(store.SCHEMA)
        p = policy(self.root, {"host": "a3"})
        self.assertTrue(p["mps"])
        j = {
            "id": "j-npu-disp",
            "state": "starting",
            "name": "npu-task",
            "project": "p",
            "session": "s",
            "group": None,
            "array_index": None,
            "host": "a3",
            "attempt": 0,
            "res": {"cpus": 4, "mem_mib": 4096, "exclusive": False, "vram_mib": 16384, "mps": True},
            "granted_cpus": 4,
            "variants": {"a3": {"cwd": "/work", "setup": "", "env": {}}},
        }
        lease = {"job": "j-npu-disp", "gpu_index": 0, "gpu_uuid": "NPU-7-0-0",
                 "reserved_mib": 16384, "total_mib": 65536}
        with store.transaction(db, True):
            db.execute("INSERT INTO jobs VALUES (?, ?, ?)", (j["id"], j["state"], json.dumps(j)))
            db.execute("INSERT INTO leases VALUES (?, ?, ?, NULL, ?)",
                       (j["id"], lease["gpu_uuid"], 100.0, json.dumps(lease)))
            store.new_run(db, self.root, j, "r-npu-disp", "python train.py", p, 100.0)
            store.save(db, j)

        launched = []
        status = {"policy": p, "gpus": [], "jobs": [j]}
        with patch.object(mps, "start", side_effect=AssertionError("must never call mps.start on NPU")), \
                patch.object(daemon, "launch", side_effect=lambda home, r, intent: launched.append(json.loads(r["launch"])) or True):
            daemon.dispatch(db, self.root, status)
        self.assertEqual(len(launched), 1)
        self.assertNotIn("mps", launched[0])
        self.assertEqual(launched[0]["env"]["ASCEND_RT_VISIBLE_DEVICES"], "0")
        self.assertEqual(launched[0]["env"]["GPU_TURBO_MPS"], "0")
        self.assertNotIn("CUDA_VISIBLE_DEVICES", launched[0]["env"])
        self.assertNotIn("CUDA_MPS_PIPE_DIRECTORY", launched[0]["env"])

    def test_policy_home_dir_and_service_env(self):
        # Default policy omits accelerator so existing NVIDIA policy hashes never change.
        default_p = policy(self.root, {"host": "3090"})
        self.assertNotIn("accelerator", default_p)
        base_without_mps = {k: v for k, v in default_p.items() if k not in HASH_OPTIONAL}
        self.assertEqual(policy_hash(default_p), policy_hash(base_without_mps))
        for valid in ("auto", "nvidia", "npu"):
            self.assertEqual(policy(self.root, {"accelerator": valid})["accelerator"], valid)
        for bad in ("tpu", "", None, 1, True):
            with self.assertRaises(ValueError):
                policy(self.root, {"accelerator": bad})

        # home_dir accepts GPU_TURBO_NPU_SMI without GPU_TURBO_NVIDIA_SMI.
        with patch.dict(os.environ, {"GPU_TURBO_HOME": str(self.root), "GPU_TURBO_NPU_SMI": str(self.fake_npu)}, clear=True):
            self.assertEqual(home_dir(), self.root.resolve())
        with patch.dict(os.environ, {"GPU_TURBO_HOME": str(self.root)}, clear=True):
            with self.assertRaisesRegex(ValueError, "GPU_TURBO_NVIDIA_SMI"):
                home_dir()

        # fleet.json accepts accelerator="npu" on an Ascend host without affecting NVIDIA hosts.
        ctl_home = self.root / "ctl"
        ctl_home.mkdir()
        fleet_cfg = local.default_fleet()
        fleet_cfg["hosts"]["ascend-a3"] = dict(ssh=["ascend-a3"], accelerator="npu",
                                               scratch="/tmp/gtb", tags=["ascend", "910c"])
        (ctl_home / "fleet.json").write_text(json.dumps(fleet_cfg))
        with patch.dict(os.environ, {"GPU_TURBO_CTL_HOME": str(ctl_home)}):
            loaded = local.fleet()
        self.assertEqual(loaded["hosts"]["ascend-a3"]["accelerator"], "npu")

        # Standalone remote.py execution via `python3 -c` works for doctor on NPU.
        import subprocess
        remote_src = Path(remote.__file__).read_text()
        self.set_npu_state(info_m=A3_CONTAINER_MAP_5COL, info_samples=[A3_CONTAINER_INFO, A3_CONTAINER_INFO])
        sub_env = {
            "HOME": str(self.root),
            "PATH": os.environ.get("PATH", ""),
            "GPU_TURBO_NVIDIA_SMI": str(self.root / "missing-nvidia-smi"),
            "GPU_TURBO_NPU_SMI": str(self.fake_npu),
            "FAKE_NPU_STATE": str(self.state_file),
        }
        proc = subprocess.run([sys.executable, "-c", remote_src, "doctor"], capture_output=True, text=True,
                              env=sub_env, check=True, timeout=10)
        standalone_doc = json.loads(proc.stdout)
        self.assertFalse(standalone_doc["nvidia_smi"])
        self.assertTrue(standalone_doc["npu_smi"])

        # Packaged .pyz archive contains parse_npus and detect_backend cleanly (no controller imports).
        pyz = self.root / "gpu_turbo.pyz"
        pyz.write_bytes(transport.archive())
        check_pyz = subprocess.run(
            [sys.executable, "-I", "-B", "-S", "-c",
             "import sys; sys.path.insert(0, sys.argv[1]); "
             "from gpu_turbo.kernel import parse_npus; "
             "from gpu_turbo.node.common import detect_backend; "
             "from gpu_turbo.node.store import launch_spec; "
             "print(detect_backend({'accelerator': 'npu'})[0])",
             str(pyz)],
            capture_output=True, text=True, check=True, timeout=10,
        )
        self.assertEqual(check_pyz.stdout.strip(), "npu")

        # service_env forwards NPU and MPS control env vars and strips job/session vars.
        with patch.dict(os.environ, {
            "GPU_TURBO_HOME": str(self.root),
            "GPU_TURBO_NPU_SMI": str(self.fake_npu),
            "GPU_TURBO_ACCELERATOR": "npu",
            "GPU_TURBO_MPS_CONTROL": "/usr/bin/nvidia-cuda-mps-control",
            "GPU_TURBO_NONCE": "secret",
            "GPU_TURBO_SESSION": "sess",
        }, clear=True):
            self.assertEqual(sorted(service_env()), [
                "GPU_TURBO_ACCELERATOR", "GPU_TURBO_HOME", "GPU_TURBO_MPS_CONTROL", "GPU_TURBO_NPU_SMI",
            ])

    def test_remote_doctor_raw_and_client_doctor_on_npu(self):
        fake_proc = _write_fake_proc(self.root)
        self.set_npu_state(info_m=A3_CONTAINER_MAP_5COL, info_samples=[A3_CONTAINER_INFO, A3_CONTAINER_INFO])
        env = {
            "GPU_TURBO_NVIDIA_SMI": str(self.root / "missing-nvidia-smi"),
            "GPU_TURBO_NPU_SMI": str(self.fake_npu),
            "FAKE_NPU_STATE": str(self.state_file),
            "PATH": os.environ.get("PATH", ""),
        }
        with patch.dict(os.environ, env, clear=True), patch.object(remote, "PROC", fake_proc), \
                patch.object(remote, "STATE", self.root / "state"), \
                patch.object(remote, "CODE", self.root / "gpu_turbo.pyz"):
            doc = remote.doctor()
            self.assertFalse(doc["nvidia_smi"])
            self.assertTrue(doc["npu_smi"])

            raw = remote.raw("npu")
            self.assertEqual(raw["accelerator"], "npu")
            self.assertEqual(len(raw["npu"]), 3)

        # transport.probe parses raw NPU response into standard snapshot.
        class StubTransport:
            def remote(self, host, op, *args):
                self.seen = (host, op, args)
                return raw

        t = StubTransport()
        eff = policy(self.root, {"host": "a3", "accelerator": "npu"})
        snap = transport.probe(t, "a3", eff)
        self.assertEqual(t.seen, ("a3", "probe", ("npu",)))
        self.assertEqual([(g["index"], g["uuid"], g["healthy"]) for g in snap["gpus"]], [
            (0, "NPU-7-0-0", True),
            (1, "NPU-7-1-1", True),
        ])

        # client.doctor accepts npu_smi (and skips mps_control) on NPU/auto hosts while keeping NVIDIA MPS checks.
        for accel, nv, npu, mps_ok, expected_ok in [
            ("auto", False, True, False, True),
            ("auto", True, False, True, True),
            ("auto", True, False, False, False),
            ("auto", False, False, False, False),
            ("npu", False, True, False, True),
            ("npu", True, False, True, False),
            ("nvidia", False, True, False, False),
            ("nvidia", True, False, True, True),
            ("nvidia", True, False, False, False),
        ]:
            with self.subTest(accel=accel, nv=nv, npu=npu, mps_ok=mps_ok):
                cfg = dict(version=1, defaults={}, hosts={"h": {"ssh": ["h"], "accelerator": accel}})
                h_pol = policy(Path("/node/.local/state/gpu-turbo"), {"host": "h", "accelerator": accel})
                p_hash = policy_hash(h_pol)

                class DoctorTransport:
                    def remote(self, host, op, *args):
                        if op == "meta":
                            return dict(home="/node", version=VERSION, content_hash="same")
                        if op == "doctor":
                            return dict(ssh=True, python=[3, 10, 0], flock=True, daemon=True,
                                        nvidia_smi=nv, npu_smi=npu, mps_control=mps_ok, crontab=True,
                                        version=VERSION, content_hash="same")
                        raise AssertionError(op)

                    def rpc(self, host, req):
                        return dict(v=1, version=VERSION, policy_hash=p_hash, daemon_alive=True)

                with patch("gpu_turbo.controller.client.content_hash", return_value="same"):
                    res = Client(cfg, DoctorTransport()).doctor("h")
                self.assertEqual(res["ok"], expected_ok)

    def test_output_renders_ascend_visible_devices_on_npu_grant(self):
        npu_event = dict(job="j-r1", host="a3", kind="job.granted",
                         data=dict(gpus=[0, 1], reserved_mib=[32768, 32768], claim_by=1796462400.0, accelerator="npu"))
        txt = output.events_text([npu_event])
        self.assertIn("ASCEND_RT_VISIBLE_DEVICES=0,1", txt)
        self.assertNotIn("CUDA_VISIBLE_DEVICES", txt)

        gpu_event = dict(job="j-r2", host="l40", kind="job.granted",
                         data=dict(gpus=[0], reserved_mib=[20480], claim_by=1796462400.0))
        gpu_txt = output.events_text([gpu_event])
        self.assertIn("CUDA_VISIBLE_DEVICES=0", gpu_txt)

        waited_txt = output.waited([dict(
            job=dict(id="j-r1", name="res", state="granted", host="a3", gpus=[0, 1],
                     granted_at=100.0, claim_ttl_s=60, res=dict(vram_mib=32768)),
            leases=[
                dict(gpu_index=0, gpu_uuid="NPU-7-0-0", reserved_mib=32768, peak_mib=0, granted_at=100.0),
                dict(gpu_index=1, gpu_uuid="NPU-7-1-1", reserved_mib=32768, peak_mib=0, granted_at=100.0),
            ],
            runs=[],
        )])
        self.assertIn("ASCEND_RT_VISIBLE_DEVICES=0,1", waited_txt)

    def test_agent_hooks_detect_npu_bypass(self):
        aliases = ["3090", "ascend-a3"]
        bypass = [
            "ssh ascend-a3 'npu-smi info'",
            "ssh -o BatchMode=yes ascend-a3 npu-smi info -m",
            "ssh ascend-a3 'ASCEND_RT_VISIBLE_DEVICES=0,1 python bench.py'",
        ]
        quiet = [
            "ssh other-host npu-smi info",
            "ASCEND_RT_VISIBLE_DEVICES=0 python bench.py",
            "ssh ascend-a3 npu-smi info; gtb status",
            "ssh ascend-a3 'ls /work'",
        ]
        for host, name in (("claude", "PreToolUse"), ("claude", "PreToolUse-codemode"), ("codex", "PreToolUse")):
            for cmd in bypass:
                with self.subTest(host=host, cmd=cmd):
                    code, out, _ = run_hook(FakeApi(aliases=aliases), host, "PreToolUse",
                                            with_command(host, fixture(host, name), cmd))
                    self.assertEqual(code, 0)
                    self.assertIn("gtb", json.loads(out)["hookSpecificOutput"]["additionalContext"])
            for cmd in quiet:
                with self.subTest(host=host, cmd=cmd):
                    self.assertEqual(
                        run_hook(FakeApi(aliases=aliases), host, "PreToolUse",
                                 with_command(host, fixture(host, name), cmd)),
                        (0, "", ""),
                    )


if __name__ == "__main__":
    unittest.main()
