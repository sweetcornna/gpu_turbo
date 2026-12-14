#!/usr/bin/env python3
"""Stands in for nvidia-cuda-mps-control: `-d` starts the fake server found on PATH (it plays the
control daemon too), stdin commands (get_server_list, get_client_list, terminate_client, quit) talk to
it. Its clients are the processes with this pipe directory and FAKE_MPS_CLIENT=1 in their environment
(a real server sees only processes with a CUDA context). Starts, quits and terminations are logged."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

home = Path(os.environ["GPU_TURBO_HOME"])
pipe = Path(os.environ["CUDA_MPS_PIPE_DIRECTORY"])
pidfile = pipe / "control.pid"


def log(op, **extra):
    with (home / "mps-calls.jsonl").open("a") as f:
        f.write(json.dumps(dict(op=op, cvd=os.environ.get("CUDA_VISIBLE_DEVICES"), pipe=str(pipe),
                            path=os.environ.get("PATH"), **extra)) + "\n")


def clients():
    mark = {b"CUDA_MPS_PIPE_DIRECTORY=" + os.fsencode(str(pipe)), b"FAKE_MPS_CLIENT=1"}
    found = []
    for d in Path("/proc").iterdir():
        try:
            if d.name.isdigit() and mark <= set((d / "environ").read_bytes().split(b"\0")):
                found.append(int(d.name))
        except OSError:
            continue
    return found


def running():
    try:
        pid = int(pidfile.read_text())
        os.kill(pid, 0)
        return pid
    except (OSError, ValueError):
        return None


if sys.argv[1:] == ["-d"]:
    smi = json.loads((home / "smi.json").read_text())
    server = shutil.which("nvidia-cuda-mps-server")
    if smi.get("mps_fail") or server is None:
        print("An instance of this daemon is already running" if server else "server not on PATH")
        sys.exit(1)
    log("start")
    subprocess.Popen([sys.executable, server], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    end = time.monotonic() + 5
    while not running() and time.monotonic() < end:
        time.sleep(0.02)
else:
    command = sys.stdin.read().strip()
    pid = running()
    if pid is None:
        print("Cannot find MPS control daemon process")
        sys.exit(1)
    words = command.split()
    if command == "get_server_list":
        print(pid)
    elif words[:1] in (["get_client_list"], ["terminate_client"]) and words[1:2] != [str(pid)]:
        print("Server %s not found" % words[1])
        if words[0] == "terminate_client":
            print("1")
    elif words[:1] == ["get_client_list"]:
        print("\n".join(map(str, clients())))
    elif words[:1] == ["terminate_client"]:
        client = int(words[2])
        if client in clients():
            # The real server ends the client's GPU work here; the process itself lives on until signalled.
            log("terminate", client=client)
            print("0")
        else:
            print("Invalid process %d!\n1" % client)
    elif command == "quit":
        log("quit")
        (pipe / "quit").touch()
    else:
        sys.exit(2)
