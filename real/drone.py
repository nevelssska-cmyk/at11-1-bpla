"""The object ``ReconRun`` and ``ExecutorRun`` already know how to fly.

It mirrors ``sim.drone.Drone`` attribute for attribute, but every position is
converted between the drone's local navigation frame L and the field frame F,
and every command goes to a :class:`real.backend.DroneBackend`.

Contract kept from the simulator:

* ``x, y`` are metres in F; ``yaw`` is the heading in F, same convention as
  ``sim.drone.Drone.update`` (0 deg is +y);
* ``goto`` takes F coordinates;
* ``arrived`` / ``alt_reached`` are recomputed on every ``update``;
* ``reset`` puts the vehicle at the requested F point, which on real hardware
  means "take off if needed and fly there", not "teleport".
"""
from __future__ import annotations

import math
import time

from real.backend import DroneBackend
from real.types import AdapterError, Pose
from shared.frames import LocalFrame
from shared.world import ALT_NOMINAL, SPEED_LIMIT, wrap_deg

POSE_FRESH_SECONDS = 0.3        # same budget as the executor (task C6)
ARRIVED_TOLERANCE = 0.15        # horizontal, metres
ALTITUDE_TOLERANCE = 0.10       # vertical, metres
FRAME_JUMP_TOLERANCE = 0.50     # a take-off must not move the nav frame


class RealDrone:
    def __init__(self, backend: DroneBackend, frame: LocalFrame, *,
                 speed: float = SPEED_LIMIT, yaw_sign: float = 1.0,
                 logger=print):
        self.backend = backend
        self.frame = frame
        self.speed_limit = float(speed)
        self.yaw_sign = float(yaw_sign)
        self.logger = logger

        self.x, self.y = frame.to_field(0.0, 0.0)
        self.alt = 0.0
        self.yaw = 0.0
        self.vx = self.vy = self.valt = 0.0
        self.target: tuple[float, float] | None = None
        self.target_alt = ALT_NOMINAL
        self.landing = False
        self.arrived = True
        self.alt_reached = True
        self.settled = True
        self.last_pose_wall = time.time()
        self._goto_at = 0.0
        self._goto_budget = 1.0
        self._goto_resend = 0

        self.fault: str | None = None
        self.stale = False
        self.link_alive = False
        self.pose_age_s = 0.0
        self.flying = False
        self._connected = False
        self._land_sent = False
        self._fly_state = "unknown"
        self._nav_status = "unknown"

    # ------------------------------------------------------------------ #
    @property
    def connected(self) -> bool:
        return self._connected

    def connect(self) -> None:
        if self._connected:
            return
        self.backend.connect()
        self._connected = True
        self.update(0.0)

    def close(self) -> None:
        try:
            self.backend.close()
        finally:
            self._connected = False

    # ------------------------------------------------------------------ #
    def _check_frame_at(self, start: tuple[float, float], pose: Pose,
                        when: str) -> None:
        """Refuse to fly if the local frame no longer matches the measured one.

        OPT can restart its origin when the aircraft is armed or takes off.  A
        shift like that is silent: every coordinate is still plausible, the
        aircraft simply flies to the wrong place.  The take-off point is known
        in F, so the pose there is a direct test of the L -> F transform.
        """
        ex, ey = self.frame.to_local(float(start[0]), float(start[1]))
        off = math.hypot(pose.x - ex, pose.y - ey)
        if off > FRAME_JUMP_TOLERANCE:
            raise AdapterError(
                f"локальный фрейм не совпадает с привязкой ({when}): "
                f"ожидалось ({ex:+.2f}, {ey:+.2f}), получено "
                f"({pose.x:+.2f}, {pose.y:+.2f}), расхождение {off:.2f} м; "
                "OPT обнулился — выполните align на этой точке")

    def reset(self, start: tuple[float, float] = (0.0, 0.0)) -> None:
        """Place the vehicle at ``start`` in F, taking off first if needed."""
        if not self._connected:
            self.connect()
        snap = self.backend.snapshot()
        self._fly_state = snap.fly_state
        if snap.fly_state in {"land", "armed", "unknown"}:
            pre = snap.pose
            if snap.fly_state == "unknown":
                raise AdapterError("автопилот не сообщает состояние полёта")
            if pre is not None:
                self._check_frame_at(start, pre, "до взлёта")
            if not self.backend.arm():
                raise AdapterError("arm отклонён: проверьте батарею и уровень")
            if not self.backend.takeoff():
                raise AdapterError("взлёт не подтверждён автопилотом")
            self._wait(lambda: self._in_sky(), 15.0, "взлёт")
            post = self.backend.snapshot().pose
            if post is not None:
                self._check_frame_at(start, post, "после взлёта")
        self.logger(f"[real] на точке старта F={start[0]:.2f},{start[1]:.2f}")
        self._goto_f(float(start[0]), float(start[1]), ALT_NOMINAL, landing=False)
        try:
            self._wait(lambda: self.settled, 60.0, "полёт к точке старта")
        except AdapterError:
            # Do not abandon the flight here: report the residual and let the
            # mission itself decide.  The runner lands on any hard failure.
            self.logger(f"[real] точка старта не достигнута: "
                        f"остаток {self.distance_to(*start):.2f} м")

    def goto(self, x: float, y: float, alt: float = ALT_NOMINAL,
             landing: bool = False) -> None:
        self._goto_f(float(x), float(y), float(alt), landing=bool(landing))

    def stop(self) -> None:
        self.backend.stop()

    def set_manual(self, vx: float, vy: float, valt: float) -> None:
        # Manual velocity control is out of scope for the mission adapter.
        self.backend.stop()
        self.target = None

    def distance_to(self, x: float, y: float) -> float:
        return math.hypot(x - self.x, y - self.y)

    def set_led(self, on: bool) -> None:
        self.backend.set_led(bool(on))

    def hold(self) -> None:
        z = self.alt if self.alt > 0.2 else ALT_NOMINAL
        self.backend.hold(z)
        self.target = (self.x, self.y)
        self.target_alt = z

    def land_in_place(self) -> bool:
        ok = bool(self.backend.land())
        self.landing = True
        self._land_sent = True
        self.target = (self.x, self.y)
        self.target_alt = 0.0
        return ok

    # ------------------------------------------------------------------ #
    def update(self, dt: float) -> None:
        snap = self.backend.snapshot()
        self._fly_state = snap.fly_state
        self._nav_status = snap.nav_status
        self.pose_age_s = max(0.0, float(snap.age_s))
        self.link_alive = bool(snap.ok)
        self.stale = (snap.pose is None
                      or self.pose_age_s > POSE_FRESH_SECONDS
                      or snap.nav_status in {"cannot", "no_data", "unknown"})
        if snap.pose is not None:
            p: Pose = snap.pose
            self.x, self.y = self.frame.to_field(p.x, p.y)
            self.yaw = wrap_deg(self.yaw_sign * p.yaw_deg + self.frame.yaw_deg)
            self.alt = float(p.alt_m)
            self.last_pose_wall = time.time() - snap.age_s
        self.flying = snap.fly_state == "sky" or self.alt > 0.30
        if self.target is not None:
            horizontal = math.hypot(self.x - self.target[0],
                                    self.y - self.target[1])
            self.alt_reached = abs(self.alt - self.target_alt) <= ALTITUDE_TOLERANCE
            # ``arrived`` keeps the simulator meaning (over the point) because
            # the executor asks "arrived and on the ground" when it lands.
            # ``settled`` adds the altitude and is what a survey waits for: the
            # camera is calibrated for one altitude, so photographing while
            # still climbing would put every pixel at the wrong scale.
            self.arrived = horizontal <= ARRIVED_TOLERANCE
            self.settled = self.arrived and self.alt_reached
            if self.landing and self.arrived and not self._land_sent:
                self.backend.land()
                self._land_sent = True
            elif not self.arrived:
                self._maybe_resend()

    # ------------------------------------------------------------------ #
    def _maybe_resend(self) -> None:
        """Repeat a move that the autopilot stopped short of.

        ``go_to_local_point`` takes a flight duration; wind, drift or a slow
        link can leave the aircraft a metre short.  Two resends keep the
        mission moving without turning a small offset into an endless wait.
        """
        if self._goto_resend >= 2 or self.target is None:
            return
        if time.monotonic() - self._goto_at < self._goto_budget * 1.5 + 2.0:
            return
        lx, ly = self.frame.to_local(*self.target)
        self._goto_resend += 1
        self.logger(f"[real] повтор команды на точку (попытка {self._goto_resend})")
        self.backend.fly_to(lx, ly, self.target_alt, self.speed_limit,
                            time_s=max(1, int(round(self._goto_budget))))
        self._goto_at = time.monotonic()

    # ------------------------------------------------------------------ #
    def _goto_f(self, fx: float, fy: float, alt: float, landing: bool) -> None:
        self.target = (fx, fy)
        # A landing leg first flies to the point at working altitude and only
        # then descends: a diagonal descent from 1.2 m is not a safe real move.
        self.target_alt = ALT_NOMINAL if landing else float(alt)
        self.landing = bool(landing)
        self.arrived = False
        self.alt_reached = False
        self._land_sent = False
        lx, ly = self.frame.to_local(fx, fy)
        snap = self.backend.snapshot()
        dist = 0.0
        if snap.pose is not None:
            dist = math.hypot(lx - snap.pose.x, ly - snap.pose.y)
        speed = max(0.05, float(self.speed_limit))
        time_s = max(1, int(round(dist / speed))) if dist > 0.05 else 1
        self._goto_at = time.monotonic()
        self._goto_budget = float(time_s)
        self._goto_resend = 0
        self.backend.fly_to(lx, ly, self.target_alt, speed, time_s=time_s)

    def _in_sky(self) -> bool:
        state = self.backend.snapshot().fly_state
        return state in {"sky", "in_sky"}

    def _wait(self, predicate, timeout: float, what: str) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.update(0.05)
            if predicate():
                return
            time.sleep(0.05)
        raise AdapterError(f"таймаут {timeout:.0f} с: {what}")


__all__ = ["RealDrone", "POSE_FRESH_SECONDS", "ARRIVED_TOLERANCE",
           "ALTITUDE_TOLERANCE", "FRAME_JUMP_TOLERANCE"]
