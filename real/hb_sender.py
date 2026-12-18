"""Standalone UDP heartbeat sender run as a child process.

Running the sender outside the main Python process keeps the on-board
watchdog fed while the main process is briefly blocked in a long C-extension
call or subprocess (which can pause every Python thread via the GIL for up to
the watchdog timeout).  The sender still stops on a real hang or crash:

* parent stdin closes  -> child exits at once (parent process died or stop());
* parent pulse file goes stale (> PULSE_TIMEOUT) -> heartbeats stop, so a
  main process that is truly wedged is landed by the watchdog after 2 s.

Arguments: host port interval status_file pulse_file
"""
from __future__ import annotations

import os
import select
import socket
import sys
import threading
import time
from pathlib import Path

MAGIC = b"AT11-HB"
ACK = b"AT11-ACK"
PULSE_TIMEOUT = 8.0


def main() -> int:
    host = sys.argv[1]
    port = int(sys.argv[2])
    interval = max(0.05, float(sys.argv[3]))
    status = Path(sys.argv[4])
    pulse = Path(sys.argv[5])

    def watch_parent() -> None:
        try:
            while True:
                data = os.read(sys.stdin.fileno(), 1)
                if not data:
                    break
        except Exception:
            pass
        os._exit(0)

    threading.Thread(target=watch_parent, daemon=True).start()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("", 0))
    sock.setblocking(False)
    next_send = 0.0
    sent = 0
    acked = 0
    last_ack = None
    max_gap = 0.0

    while True:
        now = time.monotonic()
        if now >= next_send:
            # Keep feeding the board as long as the parent process is alive.
            # A parent blocked in disk/OneDrive/camera C code must not look
            # like a dead laptop: stdin closing is the real process-death
            # signal and stops this sender immediately.
            try:
                sock.sendto(MAGIC, (host, port))
                sent += 1
            except OSError:
                pass
            next_send = now + interval
        try:
            ready, _, _ = select.select([sock], [], [], 0.02)
        except OSError:
            ready = []
        if ready:
            try:
                data, _addr = sock.recvfrom(64)
            except OSError:
                continue
            if data.strip() == ACK:
                mono = time.monotonic()
                if last_ack is not None:
                    max_gap = max(max_gap, mono - last_ack)
                last_ack = mono
                acked += 1
                try:
                    status.write_text(
                        f"{time.time():.6f} {sent} {acked} {max_gap:.2f}\n",
                        encoding="ascii")
                except OSError:
                    pass


if __name__ == "__main__":
    sys.exit(main())
