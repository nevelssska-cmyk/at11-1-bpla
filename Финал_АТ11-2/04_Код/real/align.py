"""Attach the drone's local navigation frame L to the field frame F.

The navigation solution starts at an arbitrary point with an arbitrary heading.
One measurement fixes the whole transform: the operator places the drone on a
marked field point, pointing along a known field heading, and the adapter reads
what the drone reports.  Everything else is the same similarity used by
``shared.frames``, so the maths cannot drift apart from the simulator.

Field heading convention (same as ``sim.drone.Drone.yaw``): 0 deg is +y,
90 deg is +x.  Put the nose towards +y and pass ``--heading 0``.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path

from real.types import Pose
from shared.contracts import read_json, write_json
from shared.frames import LocalFrame
from shared.world import wrap_deg

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ALIGN_PATH = PROJECT_ROOT / "state" / "real_align.json"


def compute_frame(pose: Pose, start_f: tuple[float, float],
                  heading_f: float, yaw_sign: float = 1.0) -> LocalFrame:
    """Build the measured L -> F frame from one placed sample."""
    yaw_deg = wrap_deg(float(heading_f) - float(yaw_sign) * float(pose.yaw_deg))
    c = math.cos(math.radians(yaw_deg))
    s = math.sin(math.radians(yaw_deg))
    ox = float(start_f[0]) - (pose.x * c - pose.y * s)
    oy = float(start_f[1]) - (pose.x * s + pose.y * c)
    return LocalFrame("L_real", (ox, oy), yaw_deg)


def residual_m(frame: LocalFrame, pose: Pose,
               start_f: tuple[float, float]) -> float:
    """How far the measured sample lands from the marked point, in metres."""
    lx, ly = frame.to_local(*start_f)
    return math.hypot(lx - pose.x, ly - pose.y)


def save(frame: LocalFrame, meta: dict, path: str | Path = ALIGN_PATH) -> Path:
    payload = {
        "frame": {"name": frame.name, "origin": list(frame.origin),
                  "yaw_deg": frame.yaw_deg},
        "meta": dict(meta),
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
    }
    return write_json(path, payload)


def load(path: str | Path = ALIGN_PATH) -> tuple[LocalFrame, dict]:
    payload = read_json(path)
    spec = payload["frame"]
    frame = LocalFrame(str(spec["name"]), tuple(spec["origin"]),
                       float(spec["yaw_deg"]))
    return frame, dict(payload.get("meta") or {})
