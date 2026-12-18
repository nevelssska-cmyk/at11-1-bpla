#!/usr/bin/env python3
"""Manual Python-API simulation of the full AT11-2 work cycle (no hardware).

Each stage is run explicitly by the operator:
    python tools/manual_api_sim.py cv
    python tools/manual_api_sim.py validate
    python tools/manual_api_sim.py exec
    python tools/manual_api_sim.py all

The script uses only Python APIs (cv.pipeline, cv.validator, cv.planner,
sim.executor.ExecutorRun) with a lightweight kinematic field-frame drone.
It never touches real ``missions/``, ``state/`` or real action registries.
Work products go to ``runs/manual_api_sim/`` (ignored by git).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cv.mission import checksum_of  # noqa: E402
from cv.pipeline import run_pipeline  # noqa: E402
from cv.planner import plan  # noqa: E402
from cv.validator import validate_mission, verify_checksum  # noqa: E402
from shared.contracts import iso, read_json, utc_now, write_json  # noqa: E402
from shared.frames import LocalFrame  # noqa: E402
from shared.profile import FINAL_3X3  # noqa: E402
from shared.world import (  # noqa: E402
    ALT_MAX, ALT_MIN, ALT_NOMINAL, EXEC_LIMIT_SECONDS, SPEED_LIMIT,
)
from sim.executor import ExecutorRun  # noqa: E402

WORK = ROOT / "runs" / "manual_api_sim"
MISSION_PATH = WORK / "mission.json"
PLAN_PATH = WORK / "plan.json"


# --------------------------------------------------------------------------- #
# Lightweight field-frame drone with the same surface as sim.drone.Drone.
# It makes ExecutorRun work through the pure Python API without Ursina.
# --------------------------------------------------------------------------- #
@dataclass
class ManualDrone:
    x: float = 1.5
    y: float = 1.0
    alt: float = ALT_NOMINAL
    yaw: float = 0.0
    speed_limit: float = SPEED_LIMIT
    target: tuple[float, float] | None = None
    target_alt: float = ALT_NOMINAL
    target_yaw: float | None = None
    landing: bool = False
    arrived: bool = True
    alt_reached: bool = True
    yaw_reached: bool = True
    settled: bool = True
    vx: float = 0.0
    vy: float = 0.0
    led: bool = False
    led_mission: bool = False
    led_toggles: list = field(default_factory=list)

    def reset(self, start: tuple[float, float] = (1.5, 1.0)) -> None:
        self.x, self.y = float(start[0]), float(start[1])
        self.alt = ALT_NOMINAL
        self.yaw = 0.0
        self.target = None
        self.target_alt = ALT_NOMINAL
        self.target_yaw = None
        self.landing = False
        self.arrived = self.alt_reached = self.yaw_reached = self.settled = True
        self.vx = self.vy = 0.0
        self.led = self.led_mission = False

    def set_led(self, on: bool) -> None:
        self.led = bool(on)
        self.led_mission = False

    def set_mission_led(self, on: bool) -> None:
        self.led = bool(on)
        self.led_mission = bool(on)

    def goto(self, x: float, y: float, alt: float = ALT_NOMINAL,
             landing: bool = False, yaw: float | None = None) -> None:
        self.target = (float(x), float(y))
        self.target_alt = float(alt)
        self.target_yaw = None if yaw is None else float(yaw)
        self.landing = bool(landing)
        self.arrived = False
        self.yaw_reached = self.target_yaw is None

    def update(self, dt: float) -> None:
        if self.target is not None:
            tx, ty = self.target
            dx, dy = tx - self.x, ty - self.y
            dist = math.hypot(dx, dy)
            if dist <= 0.045:
                self.x, self.y = tx, ty
                self.vx = self.vy = 0.0
                self.arrived = True
            else:
                step = min(self.speed_limit * dt, dist)
                ux, uy = dx / dist, dy / dist
                self.x += ux * step
                self.y += uy * step
                self.vx, self.vy = ux * self.speed_limit, uy * self.speed_limit
                self.arrived = False
            da = self.target_alt - self.alt
            if abs(da) <= 0.01:
                self.alt = self.target_alt
                self.alt_reached = True
            else:
                self.alt += math.copysign(min(0.45 * dt, abs(da)), da)
                self.alt_reached = False
        else:
            self.arrived = True
            self.alt_reached = True
        margin = 0.06
        self.x = max(margin, min(FINAL_3X3.field_w - margin, self.x))
        self.y = max(margin, min(FINAL_3X3.field_h - margin, self.y))
        self.alt = (max(0.04, min(ALT_MAX, self.alt)) if self.landing
                    else max(ALT_MIN, min(ALT_MAX, self.alt)))
        if self.target_yaw is not None:
            delta = (self.target_yaw - self.yaw + 180.0) % 360.0 - 180.0
            self.yaw += delta * min(1.0, 6.0 * dt)
            self.yaw_reached = abs(delta) <= 3.0
        else:
            self.yaw_reached = True
        self.settled = self.arrived and self.alt_reached and self.yaw_reached


def _latest_full_recon() -> Path | None:
    runs = sorted((ROOT / "runs").glob("real_recon_*"),
                  key=lambda p: p.stat().st_mtime, reverse=True)
    for run in runs:
        frames = run / "frames"
        if (frames / "calib.png").exists() and (frames / "f009.png").exists():
            return run
    return None


def _sim_frame() -> LocalFrame:
    """Executor local frame from the saved real align, or a safe default."""
    p = ROOT / "state" / "real_align_executor.json"
    if p.exists():
        spec = read_json(p).get("frame") or {}
        if spec.get("origin"):
            return LocalFrame(str(spec.get("name", "L_real")),
                              tuple(spec["origin"]), float(spec.get("yaw_deg", 0.0)))
    return LocalFrame("L_real", (1.5, 1.0), 0.0)


# --------------------------------------------------------------------------- #
def stage_cv() -> int:
    print("=== STAGE CV: разведка (сохранённые кадры) -> CV -> миссия ===")
    run = _latest_full_recon()
    if run is None:
        print("нет полного real_recon_* с calib/f001..f009")
        return 1
    anchor = LocalFrame("L_real", (0.475, 1.0), 0.0)
    ap = ROOT / "state" / "real_align_recon.json"
    if ap.exists():
        spec = read_json(ap).get("frame") or {}
        if spec.get("origin"):
            anchor = LocalFrame(str(spec.get("name", "L_real")),
                                tuple(spec["origin"]), float(spec.get("yaw_deg", 0.0)))
    WORK.mkdir(parents=True, exist_ok=True)
    sim_missions = WORK / "cv_missions"
    res = run_pipeline(run, mission_dir=sim_missions, profile=FINAL_3X3,
                       anchor=anchor, allow_failed=True)
    m = res.mission or {}
    print("  прогон:", run.name, "anchor:", anchor.origin)
    print("  counts:", res.report.get("counts"))
    print("  цели:", [(round(t["point"]["x"], 3), round(t["point"]["y"], 3))
                     for t in m.get("targets", [])])
    print("  отклонено:", [(round(r.get("x", 0.0), 2), round(r.get("y", 0.0), 2),
                           r.get("reasons")) for r in res.rejected])
    if not m:
        print("CV не дал миссию")
        return 1
    # Manual simulation copy with fresh TTL; the real missions/ file is untouched.
    now = utc_now()
    m = dict(m)
    m["created_at"] = iso(now)
    m["valid_until"] = iso(now + timedelta(minutes=15))
    m["note"] = (str(m.get("note", "")) + " | manual API simulation copy (runs/manual_api_sim)")
    m["checksum"] = checksum_of(m)
    write_json(MISSION_PATH, m)
    print("  simulation mission:", MISSION_PATH, "checksum:",
          "OK" if verify_checksum(m) else "MISMATCH")
    print("  реальные missions/ и state/ не изменялись")
    return 0


def stage_validate() -> int:
    print("=== STAGE VALIDATE: проверка миссии и планирование маршрута ===")
    if not MISSION_PATH.exists():
        print("сначала выполните: python tools/manual_api_sim.py cv")
        return 1
    m = read_json(MISSION_PATH)
    errs = validate_mission(m, field_w=FINAL_3X3.field_w, field_h=FINAL_3X3.field_h)
    print("  mission_id:", m.get("mission_id"),
          "checksum:", "OK" if verify_checksum(m) else "MISMATCH")
    print("  validation:", errs or "OK")
    print("  targets:", [(round(t["point"]["x"], 3), round(t["point"]["y"], 3),
                        t.get("klass")) for t in m.get("targets", [])])
    p = plan((1.5, 1.0), m.get("targets", []), forbidden=list(FINAL_3X3.no_fly),
             max_time=EXEC_LIMIT_SECONDS, field_w=FINAL_3X3.field_w,
             field_h=FINAL_3X3.field_h)
    write_json(PLAN_PATH, p)
    print("  plan: valid=", p.get("valid"), "order=", p.get("order"),
          "length_m=", p.get("length_m"), "estimated_s=", p.get("estimated_s"))
    route = []
    for q in p.get("route", []):
        if isinstance(q, dict):
            route.append((round(q.get("x", 0.0), 2), round(q.get("y", 0.0), 2)))
        else:
            route.append((round(q[0], 2), round(q[1], 2)))
    print("  route:", route)
    return 0 if not errs and p.get("valid") else 1


def stage_exec() -> int:
    print("=== STAGE EXEC: имитация исполнителя по миссии (Python API) ===")
    if not MISSION_PATH.exists():
        print("сначала выполните: python tools/manual_api_sim.py cv")
        return 1
    m = read_json(MISSION_PATH)
    errs = validate_mission(m, field_w=FINAL_3X3.field_w, field_h=FINAL_3X3.field_h)
    if errs:
        print("  миссия не проходит validate_mission:", errs)
        return 1
    run_dir = WORK / "exec_run"
    if run_dir.exists():
        shutil.rmtree(run_dir, ignore_errors=True)
    registry = WORK / "registry.json"
    try:
        registry.unlink()
    except OSError:
        pass
    frame = _sim_frame()
    drone = ManualDrone()
    run = ExecutorRun(
        drone, MISSION_PATH, run_dir, frame=frame, start=(1.5, 1.0),
        registry_path=registry, known_calibrations={m["calibration_version"]},
        navigation_source=lambda: (0.02, True), profile=FINAL_3X3,
        localization_timeout_s=3.0)
    steps = 0
    while not run.done and steps < 20000:
        run.step(0.1)
        steps += 1
    print("  done:", run.done, "error:", run.error, "aborted:", run.aborted,
          "reason:", run.abort_reason, "t_s:", round(run.t, 1))
    actions = list(run.actions)
    confirmed = sum(1 for a in actions if a.get("status") == "confirmed")
    print("  confirmed:", confirmed, "/", len(m.get("targets", [])))
    for a in actions:
        print("   ", a.get("target_id"), a.get("status"), "point=",
              (a.get("point_field") or {}).get("x"), (a.get("point_field") or {}).get("y"),
              "distance=", a.get("distance_m"), "led_s=", a.get("led_continuous_s"))
    print("  final:", round(drone.x, 3), round(drone.y, 3), "alt", round(drone.alt, 3),
          "mission_led:", drone.led_mission)
    print("  summary:", run_dir / "summary.json")
    print("  реальные missions/, state/ и реестр действий не изменялись")
    return 0 if (run.done and not run.aborted and confirmed == len(m.get("targets", []))) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Ручная Python-API имитация полного цикла AT11-2")
    ap.add_argument("stage", choices=("cv", "validate", "exec", "all"))
    args = ap.parse_args()
    if args.stage in {"cv", "all"} and stage_cv() != 0:
        return 1
    if args.stage in {"validate", "all"} and stage_validate() != 0:
        return 1
    if args.stage in {"exec", "all"} and stage_exec() != 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
