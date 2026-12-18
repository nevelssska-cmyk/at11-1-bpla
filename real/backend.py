"""Platform contract.

A backend is the only place that knows a vendor SDK.  Everything above it
speaks metres in the drone's local frame and the states below.  Adding a new
airframe means adding one file in ``real/backends`` and nothing else.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from real.types import Snapshot


@runtime_checkable
class DroneBackend(Protocol):
    name: str

    def connect(self) -> None:
        """Open the link and start background telemetry/camera threads."""

    def close(self) -> None:
        """Stop the threads and close the link.  Must be safe to call twice."""

    def describe(self) -> dict:
        """Version, link, camera and gimbal facts for the report."""

    # -- flight -----------------------------------------------------------
    def arm(self) -> bool: ...
    def takeoff(self) -> bool: ...
    def land(self) -> bool: ...

    def fly_to(self, x: float, y: float, z: float, speed: float,
               yaw: float | None = None, time_s: int | None = None) -> None:
        """Non-blocking move to a point in the drone's local frame L."""

    def stop(self) -> None:
        """Zero velocity without changing altitude."""

    def hold(self, z: float) -> None:
        """Hold the current horizontal position at altitude ``z``."""

    # -- payload ----------------------------------------------------------
    def set_led(self, on: bool) -> None:
        """System/status LED (preflight, standby)."""

    def set_mission_led(self, on: bool) -> None:
        """Mission execution LED (red on the 2 s operation)."""

    def set_gimbal(self, pitch_deg: float) -> bool:
        """Point the camera; returns False when the platform cannot do it."""

    # -- sensing ----------------------------------------------------------
    def snapshot(self) -> Snapshot: ...

    def boot_count(self) -> int | None:
        """Autopilot boot counter, when the platform exposes one."""
        return None

    def battery(self) -> dict | None:
        """Latest battery data: voltage_v, temperature_c, age_s."""
        return None

    def grab_frame(self, timeout: float = 2.0) -> np.ndarray | None:
        """Newest BGR frame, or ``None`` if the camera is unavailable."""
