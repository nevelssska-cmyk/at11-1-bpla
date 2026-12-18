#!/usr/bin/env python3
"""Restart the on-board heartbeat watchdog as a detached process.

Run on the drone over SSH:  python3 start_watchdog.py --port 9999 --timeout 2.0
Kills old at11_watchdog.py instances, starts a fresh one (important: a
watchdog that already landed once stays landed until restarted), redirects
its output to /tmp/at11_wd.log and prints AT11_WD_UP when it is alive.
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HOME = Path("/home/pioneermini")
WATCHDOG = HOME / "at11_watchdog.py"
LOG = "/tmp/at11_wd.log"


def kill_old() -> None:
    me = os.getpid()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == me:
            continue
        try:
            cmd = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="ignore")
        except OSError:
            continue
        if "at11_watchdog.py" in cmd:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
    time.sleep(0.4)
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == me:
            continue
        try:
            cmd = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="ignore")
        except OSError:
            continue
        if "at11_watchdog.py" in cmd:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=9999)
    ap.add_argument("--timeout", type=float, default=2.0)
    args = ap.parse_args()
    kill_old()
    log = open(LOG, "wb")
    proc = subprocess.Popen(
        [sys.executable, "-u", str(WATCHDOG), "--port", str(args.port),
         "--timeout", str(args.timeout)],
        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
        start_new_session=True, close_fds=True, cwd=str(HOME))
    log.close()
    time.sleep(1.0)
    if proc.poll() is None:
        print("AT11_WD_UP", flush=True)
        return 0
    print(f"watchdog exited rc={proc.returncode}", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
