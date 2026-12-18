"""UDP heartbeat sent from the laptop to the on-board watchdog.

The laptop is not the safety authority: if it dies or loses Wi-Fi, the
on-board watchdog lands the aircraft after two seconds of silence.  This
client makes that contract explicit by refusing to fly when no watchdog ever
answers.

The UDP sender runs as a small child process (``real/hb_sender.py``) so a
brief blocking call in the main process cannot starve the heartbeat and
trigger a false watchdog landing.  The child also watches a pulse file
written by a dedicated parent thread: if the parent really hangs for more
than ~2.5 s the heartbeats stop and the watchdog lands; if the parent dies
the stdin pipe closes and the child exits at once.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

MAGIC = b"AT11-HB"
ACK = b"AT11-ACK"
DEFAULT_PORT = 9999
SENDER = Path(__file__).resolve().with_name("hb_sender.py")


class HeartbeatLink:
    def __init__(self, host: str, port: int = DEFAULT_PORT,
                 interval: float = 0.2, logger=print):
        self.host = host
        self.port = int(port)
        self.interval = float(interval)
        self.logger = logger
        self._proc: subprocess.Popen | None = None
        self._stop = threading.Event()
        self._pulse_thread: threading.Thread | None = None
        stem = f"at11_hb_{os.getpid()}_{id(self):x}"
        self._status = Path(tempfile.gettempdir()) / f"{stem}.status"
        self._pulse = Path(tempfile.gettempdir()) / f"{stem}.pulse"
        self._last_ack: float | None = None
        self.acked = 0
        self.sent = 0
        self.max_gap = 0.0
        self.last_error: str | None = None

    def _refresh(self) -> bool:
        try:
            raw = self._status.read_text(encoding="ascii").strip().split()
            epoch = float(raw[0])
            self.sent = int(raw[1])
            self.acked = int(raw[2])
            if len(raw) >= 4:
                self.max_gap = float(raw[3])
            self._last_ack = epoch
            return True
        except (OSError, ValueError, IndexError):
            return False

    def _pulse_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._pulse.write_text(f"{time.time():.3f}\n", encoding="ascii")
            except OSError:
                pass
            self._stop.wait(min(0.2, self.interval))

    def start(self, timeout: float = 5.0) -> bool:
        if self._proc is not None:
            return self.alive()
        self._stop.clear()
        try:
            for path in (self._status, self._pulse):
                try:
                    path.unlink()
                except OSError:
                    pass
            try:
                self._pulse.write_text(f"{time.time():.3f}\n", encoding="ascii")
            except OSError:
                pass
            self._pulse_thread = threading.Thread(target=self._pulse_loop,
                                                  name="heartbeat-pulse", daemon=True)
            self._pulse_thread.start()
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            self._proc = subprocess.Popen(
                [sys.executable, "-I", "-u", str(SENDER), str(self.host),
                 str(self.port), str(self.interval), str(self._status),
                 str(self._pulse)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, creationflags=flags)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            self._proc = None
            return False
        deadline = time.monotonic() + float(timeout)
        while time.monotonic() < deadline:
            if self.alive():
                return True
            time.sleep(0.02)
        return False

    def alive(self) -> bool:
        if self._proc is None or self._proc.poll() is not None:
            return False
        if not self._refresh():
            return False
        return (time.time() - (self._last_ack or 0.0)) <= max(1.0, 5 * self.interval)

    def stop(self) -> None:
        self._stop.set()
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except OSError:
                pass
            try:
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        timer = self._pulse_thread
        self._pulse_thread = None
        if timer is not None and timer.is_alive():
            timer.join(timeout=0.5)
        for path in (self._status, self._pulse):
            try:
                path.unlink()
            except OSError:
                pass

    def describe(self) -> dict:
        self._refresh()
        return {"host": self.host, "port": self.port,
                "sent": self.sent, "acked": self.acked,
                "max_gap_s": round(float(self.max_gap), 2),
                "alive": self.alive(), "error": self.last_error}
