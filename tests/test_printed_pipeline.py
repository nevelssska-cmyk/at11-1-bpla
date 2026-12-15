"""End-to-end synthetic check of the printed-field recon -> CV -> mission path.

A virtual tilted camera (30-33 deg below horizon) renders the measured 3x3 m
printed field from the nine survey stations and the calibration point.  The
real pipeline then has to anchor on the align frame, fit the tilt on the
printed markers O1/O2/K1, find the plot rectangles and the 3 cm class cubes,
merge the observations and build a valid mission for the executor.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from cv.calibration import camera_f_px, local_to_pixel
from cv.pipeline import run_pipeline
from cv.validator import validate_mission
from shared.contracts import iso, utc_now
from shared.frames import LocalFrame
from shared.profile import FINAL_3X3

IMG_W, IMG_H = 640, 480
F_PX = camera_f_px(IMG_W)
ALT = FINAL_3X3.alt_nominal
TRUTH_TILT = 33.0           # the profile says 30: calibration must fit 33
ANCHOR = LocalFrame("L_real", (0.475, 1.275), 0.0)

BEIGE = (175, 208, 220)     # BGR sheet
PLOT_FILL = (142, 181, 179)
PLANT = (57, 79, 48)        # dark green leaves (S ~100, V ~79)
INK = (20, 20, 20)

# class of every plot: A outside the zone are targets, R1C3 is A inside NFZ,
# B and U are not permitted, R1C4 has no cube at all
CLASSES = {
    "R3C1": "A", "R3C2": "A", "R2C1": "A", "R2C2": "A",
    "R1C1": "A", "R1C2": "A", "R1C3": "A",
    "R3C3": "B", "R2C3": "U",
}
TARGET_IDS = ["R3C1", "R3C2", "R2C1", "R2C2", "R1C1", "R1C2"]


def _pose(station):
    lx, ly = ANCHOR.to_local(*station)
    return {"x": lx, "y": ly, "alt": ALT, "yaw": 0.0}


def _px(fx, fy, station, tilt=TRUTH_TILT):
    lx, ly = ANCHOR.to_local(fx, fy)
    return local_to_pixel(lx, ly, _pose(station), F_PX, tilt_deg=tilt,
                          width=IMG_W, height=IMG_H)


def _corners(plot):
    hw, hh = plot["outer_w"] / 2.0, plot["outer_h"] / 2.0
    return [(plot["x"] - hw, plot["y"] - hh), (plot["x"] + hw, plot["y"] - hh),
            (plot["x"] + hw, plot["y"] + hh), (plot["x"] - hw, plot["y"] + hh)]


def _inside(p, margin=4.0):
    return p is not None and margin <= p[0] <= IMG_W - margin and margin <= p[1] <= IMG_H - margin


def _render(station) -> "np.ndarray":
    img = np.full((IMG_H, IMG_W, 3), BEIGE, np.uint8)
    for plot in FINAL_3X3.plots:
        pts = [_px(fx, fy, station) for fx, fy in _corners(plot)]
        if not all(_inside(p) for p in pts):
            continue
        poly = np.array([[int(round(p[0])), int(round(p[1]))] for p in pts], np.int32)
        cv2.fillPoly(img, [poly], PLOT_FILL)
        # plant artwork: a few dark green blobs away from the centre
        for a, b in ((0.25, 0.30), (0.75, 0.68), (0.30, 0.78)):
            cx = (1 - a) * (1 - b) * pts[0][0] + a * (1 - b) * pts[1][0] + a * b * pts[2][0] + (1 - a) * b * pts[3][0]
            cy = (1 - a) * (1 - b) * pts[0][1] + a * (1 - b) * pts[1][1] + a * b * pts[2][1] + (1 - a) * b * pts[3][1]
            cv2.circle(img, (int(round(cx)), int(round(cy))), 3, PLANT, -1)
        klass = CLASSES.get(plot["id"])
        if klass is None:
            continue
        c = _px(plot["x"], plot["y"], station)
        dx, dy = plot["x"] - station[0], plot["y"] - station[1]
        slant = math.sqrt(dx * dx + dy * dy + ALT * ALT)
        side = max(4.0, 0.03 * F_PX / slant)
        rgb = FINAL_3X3.mark_classes[klass]
        bgr = (int(rgb[2]), int(rgb[1]), int(rgb[0]))
        a0 = (int(round(c[0] - side / 2.0)), int(round(c[1] - side / 2.0)))
        a1 = (int(round(c[0] + side / 2.0)), int(round(c[1] + side / 2.0)))
        cv2.rectangle(img, a0, a1, bgr, -1)

    # printed fiducials as dark two-cell blobs (symmetric about the centre)
    size = FINAL_3X3.marker_size
    for table in (FINAL_3X3.calib_markers, FINAL_3X3.check_markers):
        for _name, (mx, my, _rgb) in table.items():
            quad = [_px(mx + dx, my + dy, station)
                    for dx, dy in ((-size / 2, -size / 2), (size / 2, -size / 2),
                                   (size / 2, size / 2), (-size / 2, size / 2))]
            if not all(_inside(p, 2.0) for p in quad):
                continue
            c = _px(mx, my, station)
            xs = [p[0] for p in quad]
            ys = [p[1] for p in quad]
            hw = max(1.0, (max(xs) - min(xs)) * 0.18)
            hh = max(1.0, (max(ys) - min(ys)) * 0.20)
            cv2.rectangle(img,
                          (int(round(c[0] - hw)), int(round(c[1] - hh))),
                          (int(round(c[0] + hw)), int(round(c[1] + hh))),
                          INK, -1)
    return img


def _write_run(root):
    frames_dir = root / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    frame_ids = ["calib"]
    stations = [("calib", FINAL_3X3.calib_point)] + [
        (f"f{i:03d}", st) for i, st in enumerate(FINAL_3X3.scan_path, 1)]
    now = iso(utc_now())
    for fid, station in stations:
        img = _render(station)
        cv2.imwrite(str(frames_dir / f"{fid}.png"), img)
        meta = {
            "frame_id": fid, "run_id": "real_recon_synth",
            "image": f"frames/{fid}.png",
            "pose": _pose(station),
            "camera": {"f_px": F_PX, "tilt_deg": TRUTH_TILT},
            "captured_at": now,
        }
        import json
        (frames_dir / f"{fid}.json").write_text(json.dumps(meta), encoding="utf-8")
        frame_ids.append(fid)
    run = {
        "run_id": "real_recon_synth",
        "profile": "final_3x3",
        "field": {"width_m": 3.0, "height_m": 3.0, "frame": "F"},
        "local_frame": "L_real",
        "start_f": {"x": FINAL_3X3.starts["recon"][0], "y": FINAL_3X3.starts["recon"][1]},
        "executor_start_f": {"x": FINAL_3X3.starts["executor"][0],
                             "y": FINAL_3X3.starts["executor"][1]},
        "frames": frame_ids,
        "started_at": now,
        "failed": False,
    }
    import json
    (root / "run.json").write_text(json.dumps(run), encoding="utf-8")


def test_synthetic_tilted_run_builds_a_valid_mission(tmp_path):
    run_dir = tmp_path / "real_recon_synth"
    _write_run(run_dir)
    missions = tmp_path / "missions"
    result = run_pipeline(run_dir, mission_dir=missions, budget_s=360.0,
                          profile=FINAL_3X3, anchor=ANCHOR)
    report = result.report
    assert result.valid, (result.errors, report.get("calibration"))
    cal = report["calibration"]
    assert cal["anchored"] is True
    assert cal["tilt_deg"] == pytest.approx(TRUTH_TILT, abs=0.3)
    assert cal["worst_check_mm"] < 15.0

    # every plot except the one without a cube is observed and merged once
    assert len(result.observations) == 9, result.report["counts"]
    assert report["counts"]["A"] == 7 and report["counts"]["B"] == 1 and report["counts"]["U"] == 1

    mission = result.mission
    assert mission["field"] == {"width_m": 3.0, "height_m": 3.0}
    assert len(mission["targets"]) == len(TARGET_IDS)
    by_xy = {p["id"]: (p["x"], p["y"]) for p in FINAL_3X3.plots}
    got = sorted((round(t["point"]["x"], 2), round(t["point"]["y"], 2)) for t in mission["targets"])
    want = sorted(by_xy[i] for i in TARGET_IDS)
    for (gx, gy), (wx, wy) in zip(got, want):
        assert gx == pytest.approx(wx, abs=0.03), (got, want)
        assert gy == pytest.approx(wy, abs=0.03), (got, want)

    rejected = {r["object_id"]: r["reasons"] for r in mission["rejected"]}
    assert any(any("forbidden" in x for x in rs) for rs in rejected.values())   # R1C3 in NFZ
    assert validate_mission(mission, known_calibrations={report["calibration_version"]},
                            field_w=3.0, field_h=3.0) == []
