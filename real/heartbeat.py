"""UDP heartbeat sent from the laptop to the on-board watchdog.

The laptop is not the safety authority: if it dies or loses Wi-Fi, the
on-board watchdog lands the aircraft after two seconds of silence.  This
client makes that contract explicit by refusing to fly when no watchdog ever
answers.
"""
from __future__ import annotations

import select
import socket
import threading
import time

MAGIC = b"AT11-HB"
ACK = b"AT11-ACK"
DEFAULT_PORT = 9999


class HeartbeatLink:
    def __init__(self, host: str, port: int = DEFAULT_PORT,
                 interval: float = 0.2, logger=print):
        self.host = host
        self.port = int(port)
        self.interval = float(interval)
        self.logger = logger
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._sock: socket.socket | None = None
        self._last_ack: float | None = None
        self.acked = 0
        self.sent = 0
        self.last_error: str | None = None

    def start(self, timeout: float = 5.0) -> bool:
        if self._thread is not None:
            return self.alive()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind(("", 0))
        self._sock.setblocking(False)
        self._thread = threading.Thread(target=self._loop, name="watchdog-heartbeat",
                                        daemon=True)
        self._thread.start()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.alive():
                return True
            time.sleep(0.02)
        return False

    def alive(self) -> bool:
        if self._last_ack is None:
            return False
        return (time.monotonic() - self._last_ack) <= max(1.0, 5 * self.interval)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        self._sock = None
        self._thread = None

    # ------------------------------------------------------------------ #
    def _loop(self) -> None:
        next_send = 0.0
        while not self._stop.is_set():
            now = time.monotonic()
            if now >= next_send and self._sock is not None:
                try:
                    self._sock.sendto(MAGIC, (self.host, self.port))
                    self.sent += 1
                except OSError as exc:
                    self.last_error = str(exc)
                next_send = now + self.interval
            try:
                ready, _, _ = select.select([self._sock], [], [], 0.02)
            except (OSError, ValueError):
                break
            if ready:
                try:
                    data, _ = self._sock.recvfrom(64)
                except OSError:
                    continue
                if data.strip() == ACK:
                    self._last_ack = time.monotonic()
                    self.acked += 1
                    self.last_error = None
        return

    def describe(self) -> dict:
        return {"host": self.host, "port": self.port,
                "sent": self.sent, "acked": self.acked,
                "alive": self.alive(), "error": self.last_error}
