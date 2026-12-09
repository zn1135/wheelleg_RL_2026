#!/usr/bin/env python3
"""Run a training command in the Colab kernel foreground with periodic output.

Colab reclaims VMs whose Jupyter kernel stays IDLE (~20-30 min), even if a
detached OS process is running. Running the worker or train command through this
wrapper keeps the kernel BUSY and emits a heartbeat/log tail every N seconds so
`colab exec` does not hit its silence timeout.

Example (inside `colab exec -s <name> --timeout 3600`):
  python scripts/colab/run_foreground.py \\
    --log-file artifacts/.../train.log -- \\
    mjlab_training/.venv/bin/python .../launch-source.py worker --output ...
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-file", type=Path, help="Optional log file to tail while running.")
    parser.add_argument("--heartbeat", type=float, default=20.0, help="Seconds between keepalive/log polls.")
    parser.add_argument("--cwd", type=Path, default=None, help="Working directory for the child process.")
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to run (prefix with --).")
    args = parser.parse_args()
    if args.cmd and args.cmd[0] == "--":
        args.cmd = args.cmd[1:]
    if not args.cmd:
        parser.error("missing command after --")
    return args


def main() -> int:
    args = parse_args()
    env = os.environ.copy()
    log_pos = 0
    log_handle = None
    if args.log_file:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
        log_handle = args.log_file.open("a", encoding="utf-8")
        proc = subprocess.Popen(
            args.cmd,
            cwd=args.cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
        )
    else:
        proc = subprocess.Popen(args.cmd, cwd=args.cwd, env=env, stdin=subprocess.DEVNULL)

    start = time.monotonic()
    try:
        while True:
            rc = proc.poll()
            if args.log_file and args.log_file.exists():
                with args.log_file.open("r", encoding="utf-8", errors="replace") as f:
                    f.seek(log_pos)
                    chunk = f.read()
                    log_pos = f.tell()
                if chunk:
                    sys.stdout.write(chunk)
                    sys.stdout.flush()
            if rc is not None:
                return rc
            elapsed = int(time.monotonic() - start)
            print(f"[colab-keepalive] pid={proc.pid} elapsed={elapsed}s", flush=True)
            time.sleep(max(1.0, args.heartbeat))
    finally:
        if log_handle is not None:
            log_handle.close()


if __name__ == "__main__":
    raise SystemExit(main())
