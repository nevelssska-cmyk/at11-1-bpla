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

POSE_FRESH_SECONDS = 3.0        # tolerate ~2.2 s battery-read stalls; sustained stale still lands at once
ARRIVED_TOLERANCE = 0.15        # horizontal, metres
ALTITUDE_TOLERANCE = 0.10       # vertical, metres
YAW_TOLERANCE_DEG = 3.0         # a survey heading must really settle before capture
FRAME_JUMP_TOLERANCE = 0.25     # a take-off must not move the nav frame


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
        self.target_yaw: float | None = None
        self.landing = False
        self.arrived = True
        self.alt_reached = True
        self.yaw_reached = True
        self.settled = True
        self.last_pose_wall = time.time()
        self._goto_at = 0.0
        self._goto_budget = 1.0
        self._goto_resend = 0
        self._goto_yaw_local: float | None = None

        self.stale_reason: str | None = None
        self.fault: str | None = None
        self.stale = False
        self.link_alive = False
        self.pose_age_s = 0.0
        self.flying = False
        self.battery_voltage: float | None = None
        self.battery_temperature: float | None = None
        self._connected = False
        self._land_sent = False
        self._fly_state = "unknown"
        self._nav_status = "unknown"
        self.led_on = False
        self.led_mission = False
        self.role: str | None = None
        # In-flight envelope guards (set by the runner from the field profile).
        self.safe_bounds: tuple[float, float, float, float] | None = None
        self.safe_no_fly: list[tuple[float, float]] = []
        self._last_good_pose: tuple[float, float, float] | None = None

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
        orient = getattr(self.backend, "orientation", None)
        if callable(orient):
            try:
                o = orient()
            except Exception:
                o = None
            if isinstance(o, dict) and o.get("roll") is not None:
                if abs(float(o.get("roll", 0.0))) > 55.0 or abs(float(o.get("pitch", 0.0))) > 55.0:
                    raise AdapterError(
                        f"борт лежит не на шасси (roll={float(o.get('roll', 0)):+.1f}°, "
                        f"pitch={float(o.get('pitch', 0)):+.1f}°) — поднимите ровно")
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
             landing: bool = False, yaw: float | None = None) -> None:
        self._goto_f(float(x), float(y), float(alt), landing=bool(landing),
                     yaw=yaw)

    def stop(self) -> None:
        self.backend.stop()

    def set_manual(self, vx: float, vy: float, valt: float) -> None:
        # Manual velocity control is out of scope for the mission adapter.
        self.backend.stop()
        self.target = None
        self.target_yaw = None

    def distance_to(self, x: float, y: float) -> float:
        return math.hypot(x - self.x, y - self.y)

    def set_led(self, on: bool) -> None:
        self.led_on = bool(on)
        self.led_mission = False
        self.backend.set_led(bool(on))

    def set_mission_led(self, on: bool) -> None:
        self.led_on = bool(on)
        self.led_mission = bool(on)
        setter = getattr(self.backend, "set_mission_led", None)
        if callable(setter):
            setter(bool(on))
        else:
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
        self.target_yaw = None
        return ok

    # ------------------------------------------------------------------ #
    def update(self, dt: float) -> None:
        snap = self.backend.snapshot()
        self._fly_state = snap.fly_state
        self._nav_status = snap.nav_status
        self.pose_age_s = max(0.0, float(snap.age_s))
        self.link_alive = bool(snap.ok)
        try:
            batt = self.backend.battery() if hasattr(self.backend, "battery") else None
        except Exception:
            batt = None
        if isinstance(batt, dict):
            self.battery_voltage = batt.get("voltage_v")
            self.battery_temperature = batt.get("temperature_c")
        if snap.pose is None:
            self.stale_reason = "no_pose"
        elif self.pose_age_s > POSE_FRESH_SECONDS:
            self.stale_reason = f"pose_age={self.pose_age_s:.2f}s"
        elif snap.nav_status in {"cannot", "no_data"}:
            self.stale_reason = f"nav={snap.nav_status}"
        else:
            self.stale_reason = None
        self.stale = self.stale_reason is not None
        if snap.pose is not None:
            p: Pose = snap.pose
            self.x, self.y = self.frame.to_field(p.x, p.y)
            self.yaw = wrap_deg(self.yaw_sign * p.yaw_deg + self.frame.yaw_deg)
            self.alt = float(p.alt_m)
            self.last_pose_wall = time.time() - snap.age_s
        self.flying = snap.fly_state == "sky" or self.alt > 0.30
        if snap.pose is not None:
            self._guard_pose(snap.pose)
        if self.fault:
            self.stale_reason = self.fault
            self.stale = True
            self.target = None
        if self.target is not None:
            horizontal = math.hypot(self.x - self.target[0],
                                    self.y - self.target[1])
            self.alt_reached = abs(self.alt - self.target_alt) <= ALTITUDE_TOLERANCE
            self.yaw_reached = (self.target_yaw is None or
                                abs(wrap_deg(self.yaw - self.target_yaw)) <= YAW_TOLERANCE_DEG)
            # ``arrived`` keeps the simulator meaning (over the point) because
            # the executor asks "arrived and on the ground" when it lands.
            # ``settled`` adds the altitude and heading and is what a survey
            # waits for: photographing while still climbing or still rotating
            # would make the reported camera pose disagree with the frame.
            self.arrived = horizontal <= ARRIVED_TOLERANCE
            self.settled = self.arrived and self.alt_reached and self.yaw_reached
            if self.landing and self.arrived and not self._land_sent:
                self.backend.land()
                self._land_sent = True
            elif not self.arrived or (not self.landing and not self.settled):
                # A horizontal arrival alone is not enough: a low altitude or
                # a refused yaw leaves the capture pose wrong, so resend too.
                self._maybe_resend()

    # ------------------------------------------------------------------ #
    # ------------------------------------------------------------------ #
    def _guard_pose(self, pose: Pose) -> None:
        """Stop trusting a pose that jumps, leaves the sheet or enters NFZ.

        The autopilot chases local-frame coordinates; if OPT shifts its origin
        or reports a corrupted position by several metres, following it would
        fly the aircraft out of the field.  Mark the fault so the supervisor
        lands in place at once and block any further ``fly_to`` commands.
        """
        if self.fault is not None:
            return
        reason: str | None = None
        bounds = self.safe_bounds
        if bounds is not None and (self.flying or self.alt > 0.05):
            xmin, xmax, ymin, ymax = bounds
            if not (xmin <= self.x <= xmax and ymin <= self.y <= ymax):
                reason = (f"pose_outside_field:({self.x:+.2f},{self.y:+.2f}) "
                          f"allowed=({xmin:.2f}..{xmax:.2f}, {ymin:.2f}..{ymax:.2f})")
        if reason is None and self.safe_no_fly and (self.flying or self.alt > 0.05):
            if _point_in_poly(self.x, self.y, self.safe_no_fly):
                reason = f"pose_in_no_fly:({self.x:+.2f},{self.y:+.2f})"
        if reason is None and self._last_good_pose is not None:
            px, py, pt = self._last_good_pose
            dt_pose = float(pose.t) - pt
            dist = math.hypot(self.x - px, self.y - py)
            # Physically the drone moves <= ~0.5 m/s (0.4 cruise); a metre in
            # one or two telemetry samples is a navigation frame glitch.
            if dist > 0.8 and dt_pose <= 1.5:
                reason = (f"pose_jump:{dist:.2f}m/{dt_pose:.2f}s "
                          f"({px:+.2f},{py:+.2f})->({self.x:+.2f},{self.y:+.2f})")
        if reason is not None:
            self.fault = reason
            self.target = None
            self.logger(f"[real] ПОЗА НЕДОСТОВЕРНА: {reason} — немедленная посадка")
            return
        self._last_good_pose = (self.x, self.y, float(pose.t))

    def _maybe_resend(self) -> None:
        """Repeat a move that the autopilot stopped short of.

        ``go_to_local_point`` takes a flight duration; wind, drift or a slow
        link can leave the aircraft a metre short.  Two resends keep the
        mission moving without turning a small offset into an endless wait.
        """
        if self.fault or self._goto_resend >= 2 or self.target is None:
            return
        if time.monotonic() - self._goto_at < self._goto_budget * 1.5 + 2.0:
            return
        lx, ly = self.frame.to_local(*self.target)
        self._goto_resend += 1
        self.logger(f"[real] повтор команды на точку (попытка {self._goto_resend})")
        self.backend.fly_to(lx, ly, self.target_alt, self.speed_limit,
                            yaw=self._goto_yaw_local,
                            time_s=max(1, int(round(self._goto_budget))))
        self._goto_at = time.monotonic()

    # ------------------------------------------------------------------ #
    def _goto_f(self, fx: float, fy: float, alt: float, landing: bool,
                yaw: float | None = None) -> None:
        if self.fault:
            return
        self.target = (fx, fy)
        # A landing leg first flies to the point at working altitude and only
        # then descends: a diagonal descent from 1.2 m is not a safe real move.
        self.target_alt = ALT_NOMINAL if landing else float(alt)
        self.target_yaw = None if yaw is None else float(yaw)
        self.landing = bool(landing)
        self.arrived = False
        self.alt_reached = False
        self._land_sent = False
        lx, ly = self.frame.to_local(fx, fy)
        local_yaw = (None if self.target_yaw is None else
                     wrap_deg((self.target_yaw - self.frame.yaw_deg) / self.yaw_sign))
        self._goto_yaw_local = local_yaw
        snap = self.backend.snapshot()
        dist = 0.0
        if snap.pose is not None:
            dist = math.hypot(lx - snap.pose.x, ly - snap.pose.y)
        speed = max(0.05, float(self.speed_limit))
        # Give the autopilot extra time for a smooth approach instead of a
        # short violent dash: fewer oscillations at the waypoint, sharper
        # frames, no needless resend jerks.  Actual speed stays <= limit.
        time_s = max(2, int(math.ceil(dist / speed * 1.35)) + 1) if dist > 0.05 else 1
        self._goto_at = time.monotonic()
        self._goto_budget = float(time_s)
        self._goto_resend = 0
        self.backend.fly_to(lx, ly, self.target_alt, speed, yaw=local_yaw,
                            time_s=time_s)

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


def _point_in_poly(px: float, py: float, poly) -> bool:
    inside = False
    n = len(poly)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = float(poly[i][0]), float(poly[i][1])
        xj, yj = float(poly[j][0]), float(poly[j][1])
        if (yi > py) != (yj > py) and px < (xj - xi) * (py - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


__all__ = ["RealDrone", "POSE_FRESH_SECONDS", "ARRIVED_TOLERANCE",
           "ALTITUDE_TOLERANCE", "FRAME_JUMP_TOLERANCE"]
