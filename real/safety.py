"""Safety supervisor for a real flight.

The simulator injects navigation and link faults by time; a real aircraft
reports them itself.  This module turns the live state into the same policy:

* stale fix (older than 3000 ms, or the navigation solution says CANNOT/NO_DATA)
  -> land in place at once, no hold;
* lost control link -> hold for 2.0 s, then land in place;
* altitude outside the mission corridor -> land in place.

``rtl`` is never a possible answer: a blind return is exactly what the task
forbids.  On real hardware a lost link also means the laptop cannot send the
landing command at all, which is why the on-board watchdog is the second layer.
"""
from __future__ import annotations

from dataclasses import dataclass

from shared.world import ALT_MAX, ALT_MIN, POSE_FRESH_SECONDS

LINK_HOLD_SECONDS = 2.0
ALT_CORRIDOR = (0.6, ALT_MAX + 0.4)
BATTERY_MIN_V = 7.0            # operator-relaxed critical in-flight voltage; return home / land
BATTERY_MAX_TEMP_C = 70.0      # battery over-temperature sensor limit


@dataclass(frozen=True)
class Decision:
    action: str | None      # None | "hold" | "land"
    reason: str = ""


class SafetySupervisor:
    def __init__(self, *, hold_s: float = LINK_HOLD_SECONDS,
                 stale_s: float = POSE_FRESH_SECONDS,
                 alt_min: float = ALT_CORRIDOR[0],
                 alt_max: float = ALT_CORRIDOR[1],
                 min_battery_v: float = BATTERY_MIN_V,
                 max_battery_temp_c: float = BATTERY_MAX_TEMP_C):
        self.hold_s = float(hold_s)
        self.stale_s = float(stale_s)
        self.alt_min = float(alt_min)
        self.alt_max = float(alt_max)
        self.min_battery_v = float(min_battery_v)
        self.max_battery_temp_c = float(max_battery_temp_c)
        self._link_lost_at: float | None = None
        self._landed = False
        self._alt_ok = False
        self.events: list[dict] = []

    def reset(self) -> None:
        self._link_lost_at = None
        self._landed = False
        self._alt_ok = False

    def step(self, drone, now: float) -> Decision:
        if self._landed:
            return Decision(None, "already_landed")
        if not drone.connected:
            self._landed = True
            self.events.append({"action": "land", "reason": "link_down", "t": now})
            return Decision("land", "link_down")
        if drone.stale:
            self._landed = True
            detail = (f"{getattr(drone, 'stale_reason', None) or 'stale'}; "
                      f"age={getattr(drone, 'pose_age_s', 0.0):.2f}s; "
                      f"nav={getattr(drone, '_nav_status', '?')}; "
                      f"alt={getattr(drone, 'alt', 0.0):.2f}")
            self.events.append({"action": "land", "reason": "stale_localization",
                                "t": now, "detail": detail})
            return Decision("land", "stale_localization")
        if not drone.link_alive:
            if self._link_lost_at is None:
                self._link_lost_at = now
                self.events.append({"action": "hold", "reason": "link_lost", "t": now})
                return Decision("hold", "link_lost")
            if now - self._link_lost_at < self.hold_s:
                return Decision("hold", "link_lost_hold")
            self._landed = True
            self.events.append({"action": "land", "reason": "link_lost_hold_done", "t": now})
            return Decision("land", "link_lost_hold_done")
        self._link_lost_at = None
        volts = getattr(drone, "battery_voltage", None)
        if volts is not None and float(volts) <= self.min_battery_v:
            self._landed = True
            detail = f"battery={float(volts):.2f}V"
            self.events.append({"action": "land", "reason": "battery_low",
                                "t": now, "detail": detail})
            return Decision("land", "battery_low")
        temp = getattr(drone, "battery_temperature", None)
        if temp is not None and float(temp) >= self.max_battery_temp_c:
            self._landed = True
            detail = f"battery_temp={float(temp):.0f}C"
            self.events.append({"action": "land", "reason": "battery_hot",
                                "t": now, "detail": detail})
            return Decision("land", "battery_hot")
        # The climb through 0.6 m on take-off is not a fault.  The corridor is
        # only enforced once the aircraft has actually reached it.
        if drone.alt >= self.alt_min:
            self._alt_ok = True
        if drone.flying and drone.alt > self.alt_max:
            self._landed = True
            self.events.append({"action": "land", "reason": "altitude_high", "t": now})
            return Decision("land", "altitude_high")
        if (self._alt_ok and drone.flying and not drone.landing
                and drone.alt < self.alt_min):
            self._landed = True
            self.events.append({"action": "land", "reason": "altitude_low", "t": now})
            return Decision("land", "altitude_low")
        return Decision(None, "")
