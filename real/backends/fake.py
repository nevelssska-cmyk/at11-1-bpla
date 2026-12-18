"""A kinematic stand-in backend.

It exists so the runner, the frame maths, the safety supervisor, the watchdog
handshake and the tests can run on a laptop with no hardware.  The camera is a
blank frame on purpose: the CV pipeline is supposed to fail on it, which is a
useful reminder that a dry run proves plumbing, not perception.
"""
from __future__ import annotations

import math
import time

import numpy as np

from real.types import Pose, Snapshot


class FakeBackend:
    name = "fake"

    def __init__(self, speed: float = 0.4, camera_size: tuple[int, int] = (720, 1080),
                 logger=print, **_: object):
        self.speed = float(speed)
        self.camera_size = camera_size
        self.logger = logger
        self.connected = False
        self.state = "land"
        self.x = self.y = 0.0
        self.alt = 0.0
        self.yaw = 0.0
        self.led_on = False
        self.led_mission = False
        self.gimbal_deg: float | None = None
        self._tx: float | None = None
        self._ty = 0.0
        self._tz = 0.0
        self._vx = self._vy = self._vz = 0.0
        self._last = time.monotonic()

    # ------------------------------------------------------------------ #
    def connect(self) -> None:
        self.connected = True
        self._last = time.monotonic()

    def close(self) -> None:
        self.connected = False

    def describe(self) -> dict:
        return {"backend": "fake", "camera": "synthetic", "speed_m_s": self.speed}

    def boot_count(self) -> int | None:
        return None

    def battery(self) -> dict | None:
        return {"voltage_v": 8.4, "temperature_c": 30.0, "age_s": 0.0}

    # ------------------------------------------------------------------ #
    def arm(self) -> bool:
        if self.state != "land":
            return False
        self.state = "armed"
        return True

    def takeoff(self) -> bool:
        if self.state != "armed":
            return False
        self.state = "sky"
        self._tz = 1.0
        return True

    def land(self) -> bool:
        self._tx = self.x
        self._ty = self.y
        self._tz = 0.0
        return True

    def fly_to(self, x: float, y: float, z: float, speed: float,
               yaw: float | None = None, time_s: int | None = None) -> None:
        self._tx, self._ty, self._tz = float(x), float(y), float(z)
        self.speed = max(0.05, float(speed))

    def stop(self) -> None:
        self._tx, self._ty = self.x, self.y
        self._tz = self.alt

    def hold(self, z: float) -> None:
        self._tx, self._ty, self._tz = self.x, self.y, float(z)

    def set_led(self, on: bool) -> None:
        self.led_on = bool(on)
        self.led_mission = False

    def set_mission_led(self, on: bool) -> None:
        self.led_on = bool(on)
        self.led_mission = bool(on)

    def set_gimbal(self, pitch_deg: float) -> bool:
        self.gimbal_deg = float(pitch_deg)
        return True

    # ------------------------------------------------------------------ #
    def _integrate(self) -> None:
        now = time.monotonic()
        dt = max(0.0, now - self._last)
        self._last = now
        if self._tx is not None:
            step = self.speed * dt
            dx, dy = self._tx - self.x, self._ty - self.y
            dist = math.hypot(dx, dy)
            if dist <= max(step, 1e-6):
                self.x, self.y = self._tx, self._ty
                self._vx = self._vy = 0.0
            else:
                self.x += dx / dist * step
                self.y += dy / dist * step
                self._vx, self._vy = dx / dist * self.speed, dy / dist * self.speed
            if self._vx or self._vy:
                self.yaw = math.degrees(math.atan2(self._vx, self._vy))
        dz = self._tz - self.alt
        climb = min(0.5 * dt, abs(dz))
        self.alt += math.copysign(climb, dz) if abs(dz) > 1e-9 else 0.0
        self.alt = max(0.0, self.alt)
        if self.alt <= 0.05 and self._tz <= 0.05:
            self.state = "land"
            self._tx = None

    def snapshot(self) -> Snapshot:
        self._integrate()
        now = time.monotonic()
        pose = Pose(self.x, self.y, self.yaw, self.alt, now)
        return Snapshot(pose=pose, fly_state=self.state, nav_status="ok",
                        age_s=0.0, ok=self.connected)

    def grab_frame(self, timeout: float = 2.0) -> np.ndarray | None:
        h, w = self.camera_size
        frame = np.full((h, w, 3), 38, np.uint8)
        return frame
