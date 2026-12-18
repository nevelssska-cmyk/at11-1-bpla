"""End-to-end CV pipeline: recon run -> observation map -> mission file.

The pipeline reads only the run directory produced by the simulator (frames,
local poses, calibration markers).  It never imports ``sim.field`` and never
reads ``ground_truth.json``.  The mission JSON file is the hand-off boundary to
the executor.
"""
from __future__ import annotations

import json
import shutil
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np

from cv.calibration import (Calibration, CalibrationError, calibrate,
                            calibration_quality_errors, local_to_pixel,
                            pixel_to_local)
from cv.detect import detect_plots
from cv.image_io import read_image
from cv.merge import merge_detections
from cv.mission import apply_subset, build_mission, observation_map
from cv.planner import plan
from cv.validator import validate_mission
from shared.contracts import (
    iso, parse_iso, read_json, utc_now, write_json,
)
from shared.frames import apply_similarity
from shared.profile import BASE_PROFILE, FieldProfile, get_profile
from shared.world import EXEC_LIMIT_SECONDS, HOME, NO_FLY

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = PROJECT_ROOT / "runs"
MISSIONS_DIR = PROJECT_ROOT / "missions"


class PipelineError(RuntimeError):
    pass


@dataclass
class PipelineResult:
    run_id: str
    valid: bool
    errors: list[str]
    mission: dict | None
    mission_path: str | None
    plan: dict | None
    report: dict
    report_path: str
    observations: list = field(default_factory=list)
    calibration: dict | None = None
    rejected: list = field(default_factory=list)
    duration_s: float = 0.0
    full_mission: dict | None = None


def _progress(cb: Callable[[str, float], None] | None, stage: str, fraction: float) -> None:
    if cb:
        try:
            cb(stage, fraction)
        except Exception:
            pass


def _frame_meta(run_dir: Path, frame_id: str) -> dict:
    return read_json(run_dir / "frames" / f"{frame_id}.json")


def _image(run_dir: Path, meta: dict):
    image = read_image(run_dir / meta["image"])
    if image is None:
        raise PipelineError(f"cannot read image {meta['image']}")
    return image


def _projected_plot_detections(img, meta: dict, calibration: Calibration,
                               tilt_used: float, prof: FieldProfile,
                               cx, cy, frame_id: str):
    """Detect the fixed printed plots by projecting the known field layout.

    The real plot fill is close in colour to the paper and is broken up by
    plant artwork, so a pure colour contour detector misses most plots.  The
    layout is fixed and known from the profile; projecting each plot's corners
    with the calibrated camera model and checking the image inside that quad
    for dark/green fill and yellow dots gives stable detections.
    """
    import cv2
    import math
    from cv.detect import Detection

    if not prof.plots:
        return []
    scale, yaw_deg, tx, ty = calibration.transform
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    b, g, r = [ch.astype(np.int16) for ch in cv2.split(img)]
    exg = 2 * g - r - b
    med = float(np.median(gray))
    fill_mask = ((gray < 0.88 * med) | (exg > 10)).astype(np.uint8)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (15, 75, 130), (45, 255, 255))

    def f_to_l(fx: float, fy: float) -> tuple[float, float]:
        dx, dy = (fx - tx) / scale, (fy - ty) / scale
        return dx * c + dy * s, -dx * s + dy * c

    out = []
    pose = meta["pose"]
    for plot in prof.plots:
        px, py = float(plot["x"]), float(plot["y"])
        pw, ph = float(plot["w"]), float(plot["h"])
        quad = []
        for dx, dy in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
            lx, ly = f_to_l(px + dx * pw, py + dy * ph)
            q = local_to_pixel(lx, ly, pose, calibration.f_px,
                               tilt_deg=tilt_used, cx=cx, cy=cy,
                               width=w, height=h)
            if q is None:
                quad = []
                break
            quad.append((float(q[0]), float(q[1])))
        if not quad:
            continue
        # expected quad area and visible fraction
        area_exp = 0.5 * abs(sum(quad[i][0] * quad[(i + 1) % 4][1]
                                 - quad[(i + 1) % 4][0] * quad[i][1]
                                 for i in range(4)))
        if area_exp < 1500:
            continue
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [np.round(quad).astype(np.int32)], 1)
        visible = int(mask.sum())
        if visible < 0.08 * area_exp or visible < 450:
            continue
        pixels = mask.astype(bool)
        fill_frac = float(fill_mask[pixels].mean())
        if fill_frac < 0.12:
            continue
        yellow_frac = float((yellow[pixels] > 0).mean())
        klass = "A" if yellow_frac >= 0.004 else "B"
        cu = sum(p[0] for p in quad) / 4.0
        cv_ = sum(p[1] for p in quad) / 4.0
        out.append(Detection(
            klass=klass, u=float(cu), v=float(cv_), score=float(yellow_frac),
            color_fraction=float(yellow_frac), shape_score=1.0,
            frame_id=frame_id,
            details={"source": "projected_plot",
                     "plot_id": str(plot["id"]),
                     "quad_px": [[round(x, 2), round(y, 2)] for x, y in quad],
                     "yellow_frac": round(yellow_frac, 4)}))
    return out


def run_pipeline(run_dir: str | Path, progress: Callable[[str, float], None] | None = None,
                 mission_dir: str | Path | None = None,
                 budget_s: float = EXEC_LIMIT_SECONDS,
                 profile: FieldProfile | str | None = None,
                 anchor=None,
                 allow_failed: bool = False) -> PipelineResult:
    started = time.time()
    run_dir = Path(run_dir)
    mission_dir = Path(mission_dir) if mission_dir else MISSIONS_DIR
    prof = get_profile(profile or BASE_PROFILE)
    mission_dir.mkdir(parents=True, exist_ok=True)

    _progress(progress, "загрузка разведданных", 0.02)
    run = read_json(run_dir / "run.json")
    run_id = str(run["run_id"])
    start_point = run.get("executor_start_f")
    executor_start = ((float(start_point["x"]), float(start_point["y"]))
                      if start_point is not None else HOME)
    if run.get("failed") and not allow_failed:
        raise PipelineError(f"recon run failed: {run.get('error')}")
    frame_ids = [f for f in run.get("frames", []) if f != "calib"]
    if not frame_ids:
        raise PipelineError("run contains no scan frames")

    calib_meta = _frame_meta(run_dir, "calib")
    calib_img = _image(run_dir, calib_meta)
    _progress(progress, "калибровка кадра", 0.10)
    # The dedicated calibration hover can miss the printed squares at the
    # frame edge when the pad anchor is a few centimetres off.  The same
    # squares are visible in scan frames; try them as independent calibration
    # candidates and keep the one that resolves the most markers.
    calibration: Calibration | None = None
    calib_error: Exception | None = None
    used_calib_id = "calib"
    candidates = [("calib", calib_meta, calib_img)]
    for fid in frame_ids:
        try:
            meta = _frame_meta(run_dir, fid)
            img = _image(run_dir, meta)
        except Exception:
            continue
        candidates.append((fid, meta, img))
    for fid, meta, img in candidates:
        cam = meta.get("camera") or {}
        try:
            cand = calibrate(
                img, meta["pose"],
                f_px=cam.get("f_px"),
                profile=prof, anchor=anchor,
                cx=cam.get("cx"), cy=cam.get("cy"))
        except CalibrationError as exc:
            calib_error = calib_error or exc
            continue
        if calibration is None:
            calibration, used_calib_id = cand, fid
            continue
        # Prefer a candidate that actually resolved both controller squares.
        def _score(cal: Calibration) -> tuple[int, float]:
            finite = [v for v in cal.check_errors_mm.values() if v != float("inf")]
            return (len(cal.markers), -(min(finite) if finite else 1e9))
        if _score(cand) > _score(calibration):
            calibration, used_calib_id = cand, fid
    if calibration is None:
        raise PipelineError(str(calib_error or "calibration failed")) from calib_error
    tilt_used = float(getattr(calibration, "tilt_deg", prof.tilt_deg))
    cx_used = getattr(calibration, "cx", None)
    cy_used = getattr(calibration, "cy", None)
    quality_errors = calibration_quality_errors(calibration, prof)
    calib_version = f"calib_{run_id}"
    write_json(run_dir / "calibration.json", {
        "calibration_version": calib_version,
        "frame_id": used_calib_id,
        **calibration.as_dict(),
    })

    all_detections = []
    detection_rows = []
    total = max(1, len(frame_ids))
    for i, fid in enumerate(frame_ids, 1):
        _progress(progress, f"детекция {fid}", 0.10 + 0.65 * i / total)
        meta = _frame_meta(run_dir, fid)
        img = _image(run_dir, meta)
        if prof.marker_kind == "fiducial":
            dets = _projected_plot_detections(img, meta, calibration, tilt_used,
                                              prof, cx_used, cy_used, fid)
            if not dets:
                from cv.printed import detect_printed_plots
                dets = detect_printed_plots(img, fid, prof.mark_classes)
        else:
            dets = detect_plots(img, fid)
        for d in dets:
            quad_px = (d.details or {}).get("quad_px") if prof.marker_kind == "fiducial" else None
            if quad_px:
                # A printed plot is a floor rectangle: the mean of its four
                # corner projections is its exact centre even under strong
                # perspective, while the pixel centroid is pulled to the near
                # side.  Corners come from the detector in the same order.
                pts = []
                for cu, cv in quad_px:
                    loc = pixel_to_local(float(cu), float(cv), meta["pose"],
                                         calibration.f_px, tilt_deg=tilt_used,
                                         cx=cx_used, cy=cy_used)
                    if loc is None:
                        pts = []
                        break
                    pts.append(apply_similarity(calibration.transform, *loc))
                if not pts:
                    continue
                d.x = sum(p[0] for p in pts) / len(pts)
                d.y = sum(p[1] for p in pts) / len(pts)
            else:
                loc = pixel_to_local(d.u, d.v, meta["pose"], calibration.f_px,
                                     tilt_deg=tilt_used, cx=cx_used, cy=cy_used)
                if loc is None:
                    continue
                lx, ly = loc
                d.x, d.y = apply_similarity(calibration.transform, lx, ly)
            if prof.plot_classes and prof.plots:
                nearest = min(prof.plots,
                              key=lambda pl: (d.x - float(pl["x"])) ** 2
                              + (d.y - float(pl["y"])) ** 2)
                dist = ((d.x - float(nearest["x"])) ** 2
                        + (d.y - float(nearest["y"])) ** 2) ** 0.5
                if dist <= 0.28:
                    pid = str(nearest["id"])
                    known = prof.plot_classes.get(pid)
                    if known:
                        d.klass = known
                        d.details = dict(d.details or {})
                        d.details["plot_id"] = pid
                        d.details["class_source"] = "field_map"
            all_detections.append(d)
            detection_rows.append({
                "frame_id": fid, "class": d.klass,
                "u": round(d.u, 2), "v": round(d.v, 2),
                "x": round(d.x, 4), "y": round(d.y, 4),
                "score": round(d.score, 4), "details": d.details,
            })

    _progress(progress, "объединение наблюдений", 0.80)
    observations = merge_detections(all_detections)
    write_json(run_dir / "detections.json", {
        "run_id": run_id,
        "calibration_version": calib_version,
        "detections": detection_rows,
    })

    last_capture = max((parse_iso(_frame_meta(run_dir, fid)["captured_at"])
                        for fid in frame_ids), default=utc_now())
    obs_map = observation_map(observations, run_id, calib_version,
                              calibration=calibration.as_dict(),
                              created_at=parse_iso(run.get("started_at", iso())),
                              field_w=prof.field_w, field_h=prof.field_h,
                              forbidden=list(prof.no_fly))
    write_json(run_dir / "observation_map.json", obs_map)

    _progress(progress, "построение миссии", 0.88)
    mission, rejected = build_mission(observations, run_id, calib_version,
                                      last_frame_at=last_capture,
                                      forbidden=list(prof.no_fly),
                                      field_w=prof.field_w, field_h=prof.field_h,
                                      recon_error_m=calibration.worst_check_mm / 1000.0)
    full_mission = mission
    mission_path = mission_dir / f"{mission['mission_id']}.json"
    # Keep the unmodified CV output for re-planning in the UI.
    write_json(run_dir / "mission_full.json", full_mission)
    write_json(run_dir / "mission_candidate.json", mission)

    planning = {"start": dict(zip(("x", "y"), executor_start)), "order": [], "targets": [],
                "route": [], "length_m": 0.0, "estimated_s": 0.0,
                "reserve_s": 0.0, "total_with_reserve_s": 0.0,
                "method": "none", "comparison": [], "skipped": [],
                "expanded_forbidden": [], "valid": False,
                "budget_s": round(float(budget_s), 1)}
    if mission["targets"]:
        planning = plan(executor_start, mission["targets"],
                        forbidden=list(prof.no_fly), max_time=budget_s,
                        field_w=prof.field_w, field_h=prof.field_h)
        mission = apply_subset(full_mission, planning, budget_s)
        write_json(run_dir / "mission_candidate.json", mission)
        write_json(run_dir / "plan.json", planning)
    write_json(mission_path, mission)

    errors = validate_mission(mission, field_w=prof.field_w, field_h=prof.field_h)
    errors.extend(quality_errors)
    if not mission["targets"]:
        errors.append("no_targets_in_mission")
    if mission["targets"] and not planning.get("valid"):
        errors.append("planner_failed")
    errors = sorted(set(errors))
    valid = not errors
    partial = bool(planning.get("skipped"))

    latest = mission_dir / "latest_valid.json"
    if valid:
        shutil.copyfile(mission_path, latest)
    elif latest.exists():
        latest.unlink(missing_ok=True)

    counts = {k: sum(1 for o in observations if o.klass == k) for k in ("A", "B", "U")}
    report = {
        "run_id": run_id,
        "finished_at": iso(),
        "duration_s": round(time.time() - started, 3),
        "valid": valid,
        "partial": partial,
        "budget_s": round(float(budget_s), 1),
        "validation_errors": errors,
        "profile": prof.name,
        "calibration_version": calib_version,
        "calibration": calibration.as_dict(),
        "counts": {
            "scan_frames": len(frame_ids),
            "detections": len(detection_rows),
            "objects": len(observations),
            "A": counts["A"], "B": counts["B"], "U": counts["U"],
            "mission_targets": len(mission["targets"]),
            "rejected": len(rejected),
            "skipped": len(planning.get("skipped") or []),
        },
        "observations": [o.as_dict() for o in observations],
        "rejected": rejected,
        "mission_id": mission["mission_id"],
        "mission_path": str(mission_path),
        "plan": {k: planning.get(k) for k in
                 ("start", "order", "route", "length_m", "estimated_s", "reserve_s",
                  "total_with_reserve_s", "method", "chosen_method", "comparison",
                  "skipped", "valid", "budget_s")},
    }
    report_path = write_json(run_dir / "report.json", report)
    _progress(progress, "готово", 1.0)

    result = PipelineResult(
        run_id=run_id, valid=valid, errors=errors, mission=mission,
        mission_path=str(mission_path) if valid else None,
        plan=planning, report=report, report_path=str(report_path),
        observations=observations, calibration=calibration.as_dict(),
        rejected=rejected, duration_s=round(time.time() - started, 3),
        full_mission=full_mission,
    )
    return result


def run_pipeline_safe(run_dir: str | Path, progress=None,
                      budget_s: float = EXEC_LIMIT_SECONDS,
                      profile: FieldProfile | str | None = None,
                      anchor=None, allow_failed: bool = False,
                      mission_dir: str | Path | None = None) -> dict:
    """Thread-friendly wrapper returning JSON-ish data and an error string."""
    try:
        result = run_pipeline(run_dir, progress=progress, budget_s=budget_s,
                              profile=profile, anchor=anchor,
                              allow_failed=allow_failed,
                              mission_dir=mission_dir)
        return {
            "ok": True,
            "result": result,
            "error": None,
            "traceback": None,
        }
    except Exception as exc:
        return {
            "ok": False,
            "result": None,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run the CV pipeline on a recon run")
    parser.add_argument("run_dir")
    args = parser.parse_args()
    result = run_pipeline(args.run_dir, progress=lambda s, f: print(f"[{f:4.0%}] {s}"))
    print(json.dumps(result.report, indent=2, ensure_ascii=False))
    print("valid:", result.valid, "mission:", result.mission_path)


if __name__ == "__main__":
    main()
