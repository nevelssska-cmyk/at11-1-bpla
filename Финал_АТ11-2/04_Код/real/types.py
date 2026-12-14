"""Shared data types for the real-drone adapter layer."""
from __future__ import annotations

from dataclasses import dataclass


class AdapterError(RuntimeError):
    """The adapter cannot continue safely (no fix, frame jump, refused takeoff)."""


class BackendError(RuntimeError):
    """The platform SDK or the transport failed."""


@dataclass(frozen=True)
class Pose:
    """One navigation sample in the drone's own local frame L."""

    x: float
    y: float
    yaw_deg: float
    alt_m: float
    t: float                # time.monotonic() when the sample was read
    t_sdk: float | None = None


@dataclass(frozen=True)
class Snapshot:
    """Latest cached platform state.

    The whole runner reads this instead of calling the SDK in its hot loop, so
    a slow telemetry read can never stall a mission step and the age of the fix
    is explicit rather than guessed.
    """

    pose: Pose | None
    fly_state: str          # land | armed | sky | unknown
    nav_status: str         # ok | low | cannot | no_data | unknown
    age_s: float            # age of the newest sample, seconds
    ok: bool                # transport healthy
    error: str | None = None
