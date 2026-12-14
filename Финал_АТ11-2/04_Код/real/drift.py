"""Drift characterisation on the real aircraft.

This is the experiment that decides whether 0.25 m is honest on OPT alone.
Fly to a point, stop, and compare what the drone believes with what the laser
marking says on the floor.  No mission, no CV, no camera.

If the worst error is below ~0.10 m the beacons are unnecessary.  Between 0.10
and 0.30 m the demo needs the ArUco anchors.  Above 0.30 m, or a navigation
status that keeps dropping to LOW/CANNOT, the 0.25 m claim is not supported and
the report must say so.
"""
from __future__ import annotations

import csv
import math
import time
from datetime import datetime, timezone
from pathlib import Path

from shared.contracts import write_json
from shared.world import ALT_NOMINAL

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = PROJECT_ROOT / "state"

DEFAULT_POINTS: list[tuple[float, float]] = [
    (1.0, 1.0), (3.0, 1.0), (5.0, 1.0),
    (1.0, 2.0), (3.0, 2.0), (5.0, 2.0),
    (1.0, 3.0), (3.0, 3.0), (5.0, 3.0),
    (0.9, 1.05),
]


def _parse_pair(text: str) -> tuple[float, float] | None:
    parts = text.replace(",", " ").replace(";", " ").split()
    if len(parts) != 2:
        return None
    try:
        return float(parts[0]), float(parts[1])
    except ValueError:
        return None


def run_drift(drone, points: list[tuple[float, float]] | None = None, *,
              alt: float = ALT_NOMINAL, hover_s: float = 1.5,
              ask=input, logger=print, out_dir: str | Path = STATE_DIR) -> dict:
    points = list(points or DEFAULT_POINTS)
    rows: list[dict] = []
    for index, (fx, fy) in enumerate(points, 1):
        logger(f"[drift] {index}/{len(points)} -> F({fx:.2f}, {fy:.2f})")
        drone.goto(fx, fy, alt)
        deadline = time.monotonic() + 40.0
        while not drone.arrived and time.monotonic() < deadline:
            drone.update(0.05)
            time.sleep(0.05)
        if not drone.arrived:
            logger("[drift] точка не достигнута за 40 с, пропускаю")
            rows.append({"index": index, "target_x": fx, "target_y": fy,
                         "reached": False})
            continue
        time.sleep(hover_s)
        drone.update(0.05)
        believed = (float(drone.x), float(drone.y))
        actual = None
        if ask is not None:
            answer = ask(
                f"  лазер: фактические x y (Enter — пропустить): ").strip()
            if answer:
                actual = _parse_pair(answer)
                if actual is None:
                    logger("  не разобрал координаты, пропускаю замер")
        row = {"index": index, "target_x": fx, "target_y": fy,
               "reached": True,
               "believed_x": round(believed[0], 4),
               "believed_y": round(believed[1], 4)}
        if actual is not None:
            ex, ey = believed[0] - actual[0], believed[1] - actual[1]
            row.update({
                "actual_x": actual[0], "actual_y": actual[1],
                "error_x_m": round(ex, 4), "error_y_m": round(ey, 4),
                "error_m": round(math.hypot(ex, ey), 4),
            })
        rows.append(row)

    measured = [r for r in rows if "error_m" in r]
    errors = [r["error_m"] for r in measured]
    stats = {
        "points": len(rows),
        "measured": len(measured),
        "max_m": round(max(errors), 4) if errors else None,
        "mean_m": round(sum(errors) / len(errors), 4) if errors else None,
        "rms_m": round(math.sqrt(sum(e * e for e in errors) / len(errors)), 4)
        if errors else None,
        "bias_x_m": round(sum(r["error_x_m"] for r in measured) / len(measured), 4)
        if measured else None,
        "bias_y_m": round(sum(r["error_y_m"] for r in measured) / len(measured), 4)
        if measured else None,
    }
    if stats["max_m"] is not None:
        if stats["max_m"] <= 0.10:
            stats["verdict"] = "OPT достаточно, маяки не нужны"
        elif stats["max_m"] <= 0.30:
            stats["verdict"] = "нужны ArUco-маяки для коррекции"
        else:
            stats["verdict"] = "0.25 м не подтверждаются на OPT"

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "alt_m": alt, "hover_s": hover_s, "rows": rows, "stats": stats}
    write_json(out_dir / f"drift_{stamp}.json", payload)
    with open(out_dir / f"drift_{stamp}.csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r}))
        writer.writeheader()
        writer.writerows(rows)
    logger("[drift] итог: " + ", ".join(
        f"{k}={v}" for k, v in stats.items() if v is not None))
    return payload
