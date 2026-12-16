#!/usr/bin/env python3
"""On-board heartbeat watchdog for the AT11-2 demo.

Copy this single file to the drone and run it there (CodeOss terminal or SSH):

    python3 watchdog.py --port 9999 --timeout 2.0

It listens for a UDP heartbeat from the laptop.  If the heartbeat stops for
``--timeout`` seconds while the aircraft is in the air, it lands **in place**.
It never calls ``rtl``: a blind return is exactly what the task forbids.

Why it must run on board: the laptop cannot send a landing command after it
loses Wi-Fi.  The watchdog can.

Network test without a drone (run on any machine):

    python3 watchdog.py --no-drone --port 9999

Then from the laptop: ``python run_real.py heartbeat --host <ip>``.
"""
from __future__ import annotations

import argparse
import select
import signal
import socket
import sys
import time

MAGIC = b"AT11-HB"          # must match real/heartbeat.py
ACK = b"AT11-ACK"
FLYING = {"sky", "in_sky"}


def should_land(now: float, last_seen: float | None, timeout: float,
                flying: bool) -> bool:
    """Pure policy, so it can be unit-tested without a socket or a drone."""
    if last_seen is None or not flying:
        return False
    return (now - last_seen) > timeout


def _state_name(value) -> str:
    name = getattr(value, "name", None)
    if isinstance(name, str):
        return name.lower()
    return str(value).strip().lower().rsplit(".", 1)[-1]


class Watchdog:
    def __init__(self, *, port: int, timeout: float, bind: str = "0.0.0.0",
                 no_drone: bool = False, logger=print):
        self.port = int(port)
        self.timeout = float(timeout)
        self.bind = bind
        self.no_drone = bool(no_drone)
        self.logger = logger
        self.drone = None
        self.last_seen: float | None = None
        self.landed = False
        self.flying = False
        self._stop = False

    def _connect(self) -> None:
        if self.no_drone:
            self.logger("[watchdog] режим без дрона: команды посадки не отправляются")
            return
        try:
            from pioneer_sdk2 import Pioneer
        except ImportError:
            self.logger("[watchdog] ОШИБКА: нет pioneer_sdk2, запустите на борту "
                        "или добавьте --no-drone")
            raise SystemExit(2)
        try:
            # wait_callback=False: the SDK's land() waits for the COPTER_LANDED
            # event with no timeout; the watchdog must never block.  It sends
            # the mode value itself and never uses the SDK's event waits.
            self.drone = Pioneer(tcp="127.0.0.1:20556", wait_callback=False,
                                 safety_command=False, logger=False)
            self.logger("[watchdog] подключено к автопилоту 127.0.0.1:20556")
        except Exception as exc:
            self.logger(f"[watchdog] ОШИБКА подключения: {exc}")
            self.logger("[watchdog] если порт занят основным скриптом, "
                        "автопилот не пускает второе подключение")
            raise SystemExit(3)

    def _refresh_state(self) -> None:
        if self.no_drone:
            # Bench mode has no telemetry.  Once a heartbeat has been seen the
            # aircraft is assumed airborne, so stopping the heartbeat exercises
            # the real decision path instead of a special test branch.
            self.flying = self.last_seen is not None
            return
        if self.drone is None:
            return
        try:
            state = _state_name(self.drone.get_fly_state())
            z = None
            try:
                pos = self.drone.get_local_position_lps()
                if pos is not None:
                    z = float(pos[2])
            except Exception:
                pass
            # stale event-driven state must not hide an airborne drone
            self.flying = state in FLYING or (z is not None and z > 0.12)
        except Exception as exc:
            self.logger(f"[watchdog] нет состояния полёта: {exc}")

    def _land(self, reason: str) -> None:
        self.logger(f"[watchdog] ПОСАДКА НА МЕСТЕ: {reason}")
        if self.drone is None:
            self.landed = True
            return
        try:
            # same field the SDK's land() writes; never waits for an event
            self.drone.messenger.hub["UavMonitor"]["mode"].write(23)
            self.logger("[watchdog] команда посадки отправлена (mode=23)")
        except Exception as exc:
            self.logger(f"[watchdog] посадка не отправлена: {exc}")
        self.landed = True

    def run(self) -> int:
        self._connect()
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.bind, self.port))
        self.logger(f"[watchdog] слушаю UDP {self.bind}:{self.port}, "
                    f"таймаут {self.timeout:.1f} с")
        last_check = 0.0
        try:
            while not self._stop:
                ready, _, _ = select.select([sock], [], [], 0.1)
                now = time.monotonic()
                if ready:
                    try:
                        data, addr = sock.recvfrom(64)
                    except OSError:
                        continue
                    if data.strip() == MAGIC:
                        self.last_seen = now
                        try:
                            sock.sendto(ACK, addr)
                        except OSError:
                            pass
                        if self.landed:
                            self.logger("[watchdog] связь вернулась, но посадка уже "
                                        "выполнена — взлёт не выполняется")
                        if now - last_check > 1.0:
                            last_check = now
                            self._refresh_state()
                            self.logger(f"[watchdog] связь есть, в воздухе: {self.flying}")
                if self.landed:
                    continue
                if now - last_check > 1.0:
                    last_check = now
                    self._refresh_state()
                if should_land(now, self.last_seen, self.timeout, self.flying):
                    silence = now - (self.last_seen or now)
                    self._land(f"нет heartbeat {silence:.1f} с")
        except KeyboardInterrupt:
            self._refresh_state()
            if self.flying:
                self._land("остановка оператором (Ctrl+C)")
        finally:
            sock.close()
            # SIGINT is handled by a flag, so the loop can end here without an
            # exception: never leave the aircraft in the air with no watchdog.
            if self._stop and self.flying and not self.landed:
                self._land("остановка сторожа оператором")
            if self.drone is not None:
                try:
                    self.drone.close_connection()
                except Exception:
                    pass
        return 0

    def request_stop(self, *_args) -> None:
        self._stop = True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AT11-2 on-board watchdog")
    parser.add_argument("--port", type=int, default=9999)
    parser.add_argument("--timeout", type=float, default=2.0,
                        help="seconds without a heartbeat before landing")
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--no-drone", action="store_true",
                        help="network test only: never touches the autopilot")
    args = parser.parse_args(argv)

    watchdog = Watchdog(port=args.port, timeout=args.timeout,
                        bind=args.bind, no_drone=args.no_drone)
    signal.signal(signal.SIGINT, watchdog.request_stop)
    return watchdog.run()


if __name__ == "__main__":
    sys.exit(main())
