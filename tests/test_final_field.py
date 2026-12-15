"""Tests for the printed 3x3 m field profile (F) and its vision helpers."""
from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from cv.calibration import CalibrationError, camera_f_px, calibrate, local_to_pixel, pixel_to_local
from cv.printed import detect_fiducials, detect_printed_plots, detect_plot_rects
from shared.frames import LocalFrame, apply_similarity
from shared.profile import BASE_PROFILE, FINAL_3X3, get_profile
from shared.world import FORBIDDEN_EXPANSION, IMG_H, IMG_W, distance_to_polygon


def test_final_profile_geometry_is_the_printed_field():
    prof = FINAL_3X3
    assert (prof.field_w, prof.field_h) == (3.0, 3.0)
    assert prof.marker_kind == "fiducial"
    assert {k: (v[0], v[1]) for k, v in prof.calib_markers.items()} == {
        "O1": (0.15, 2.815), "O2": (2.85, 2.815),
        "O3": (2.85, 0.25), "O4": (0.15, 0.25)}
    assert {k: (v[0], v[1]) for k, v in prof.check_markers.items()} == {
        "K1": (0.98, 1.92), "K2": (2.07, 1.05)}
    assert prof.no_fly == ((1.5, 2.07), (2.89, 2.07), (2.89, 2.85), (1.5, 2.85))
    assert len(prof.plots) == 10
    assert sum(1 for p in prof.plots if p["in_no_fly"]) == 2


def test_starts_are_scaled_proportionally_from_the_base_field():
    rx, ry = 0.95 * 3.0 / 6.0, 1.70 * 3.0 / 4.0
    ex, ey = 3.00 * 3.0 / 6.0, 2.00 * 3.0 / 4.0
    assert FINAL_3X3.starts["recon"] == pytest.approx((rx, ry))
    assert FINAL_3X3.starts["executor"] == pytest.approx((ex, ey))


def test_recon_scan_stays_inside_the_field_and_clear_of_the_forbidden_zone():
    path = FINAL_3X3.scan_path
    assert len(path) >= 6
    for x, y in path:
        assert 0.0 <= x <= 3.0 and 0.0 <= y <= 3.0
        assert distance_to_polygon(x, y, FINAL_3X3.no_fly) > FORBIDDEN_EXPANSION
    # consecutive stations must not cut through the expanded zone
    from cv.planner import safe_leg
    for a, b in zip(path, path[1:]):
        leg = safe_leg(a, b, list(FINAL_3X3.no_fly), field_w=3.0, field_h=3.0)
        assert leg is not None, (a, b)


def test_base_profile_is_unchanged():
    base = get_profile("base")
    assert base.name == "base" and (base.field_w, base.field_h) == (6.0, 4.0)
    assert base.marker_kind == "colour"
    assert set(base.calib_markers) == {"CM1", "CM2", "CM3", "CM4"}


@pytest.mark.parametrize("tilt_deg", [90.0, 60.0, 45.0])
def test_tilted_projection_round_trips(tilt_deg):
    f_px = 480.0
    pose = {"x": 1.3, "y": -0.4, "alt": 1.2, "yaw": 0.35}
    for u, v in [(IMG_W / 2, IMG_H / 2), (400.0, 300.0), (250.0, 420.0)]:
        loc = pixel_to_local(u, v, pose, f_px, tilt_deg=tilt_deg)
        assert loc is not None
        back = local_to_pixel(loc[0], loc[1], pose, f_px, tilt_deg=tilt_deg)
        assert back is not None
        assert back[0] == pytest.approx(u, abs=1e-6)
        assert back[1] == pytest.approx(v, abs=1e-6)


def test_nadir_projection_stays_the_old_formula():
    pose = {"x": 0.5, "y": 0.7, "alt": 1.2, "yaw": 0.0}
    loc = pixel_to_local(320, 240, pose, 457.0)
    assert loc == pytest.approx((0.5, 0.7))
    loc = pixel_to_local(320 + 100, 240, pose, 457.0)
    assert loc[0] == pytest.approx(0.5 + 100 * 1.2 / 457.0)
    assert loc[1] == pytest.approx(0.7)


def _draw_marker(img: np.ndarray, u: float, v: float, size_px: float) -> None:
    x0, y0 = u - size_px / 2.0, v - size_px / 2.0
    for fx0, fy0 in ((0.1, 0.1), (0.5, 0.5)):
        a = (int(round(x0 + fx0 * size_px)), int(round(y0 + fy0 * size_px)))
        b = (int(round(x0 + (fx0 + 0.4) * size_px)),
             int(round(y0 + (fy0 + 0.4) * size_px)))
        cv2.rectangle(img, a, b, (20, 20, 20), -1)


def test_printed_fiducials_are_detected_and_calibration_resolves_their_names():
    f_px = camera_f_px(IMG_W)
    alt = FINAL_3X3.calib_alt
    pose = {"x": 0.0, "y": 0.0, "alt": alt, "yaw": 0.0}
    truth = LocalFrame("L_test", (1.5, 1.53), 0.0)
    img = np.full((IMG_H, IMG_W, 3), 255, np.uint8)
    size_px = FINAL_3X3.marker_size * f_px / alt
    for table in (FINAL_3X3.calib_markers, FINAL_3X3.check_markers):
        for _name, (fx, fy, _rgb) in table.items():
            lx, ly = truth.to_local(fx, fy)
            px = local_to_pixel(lx, ly, pose, f_px, tilt_deg=90.0)
            assert px is not None
            _draw_marker(img, px[0], px[1], size_px)

    found = detect_fiducials(img)
    assert len(found) == 6

    cal = calibrate(img, pose, f_px, profile=FINAL_3X3, tilt_deg=90.0)
    for _name, (fx, fy, _rgb) in FINAL_3X3.calib_markers.items():
        lx, ly = truth.to_local(fx, fy)
        ax, ay = apply_similarity(cal.transform, lx, ly)
        assert math.hypot(ax - fx, ay - fy) < 0.02
    assert cal.worst_check_mm < 20.0


def test_calibration_refuses_when_printed_markers_are_missing():
    img = np.full((IMG_H, IMG_W, 3), 255, np.uint8)
    with pytest.raises(CalibrationError):
        calibrate(img, {"x": 0, "y": 0, "alt": 2.9, "yaw": 0.0}, 457.0,
                  profile=FINAL_3X3)


def test_printed_plot_rectangle_and_class_mark_are_read():
    img = np.full((IMG_H, IMG_W, 3), (175, 208, 220), np.uint8)   # beige sheet
    cv2.rectangle(img, (100, 120), (316, 296), (142, 181, 179), -1)  # sage plot fill
    cv2.circle(img, (208, 208), 9, (30, 30, 220), -1)            # red mark = class A
    rects = detect_plot_rects(img)
    assert len(rects) == 1
    assert rects[0]["u"] == pytest.approx(208, abs=3)
    assert rects[0]["v"] == pytest.approx(208, abs=3)
    dets = detect_printed_plots(img, "f001", FINAL_3X3.mark_classes)
    assert len(dets) == 1 and dets[0].klass == "A"


def test_printed_plot_without_a_mark_is_not_a_target():
    img = np.full((IMG_H, IMG_W, 3), (175, 208, 220), np.uint8)
    cv2.rectangle(img, (100, 120), (316, 296), (142, 181, 179), -1)
    assert detect_printed_plots(img, "f001", FINAL_3X3.mark_classes) == []


def test_printed_profile_knows_three_cm_cubes_and_green_is_class_u():
    assert FINAL_3X3.mark_kind == "cube"
    assert FINAL_3X3.mark_size_m == pytest.approx(0.03)
    assert set(FINAL_3X3.mark_classes) == {"A", "B", "U"}
    r, g, b = FINAL_3X3.mark_classes["U"]
    assert g > r + 100 and g > b + 100      # green cube


def test_green_cube_is_read_as_u_and_plant_artwork_is_ignored():
    img = np.full((IMG_H, IMG_W, 3), (175, 208, 220), np.uint8)
    cv2.rectangle(img, (100, 120), (316, 296), (142, 181, 179), -1)
    # plant-like artwork: print greens (hue ~69, sat ~100, val ~80-150)
    cv2.circle(img, (150, 200), 34, (60, 110, 70), -1)
    cv2.circle(img, (270, 170), 26, (57, 79, 48), -1)
    # a plot with plant artwork but no cube is not a target
    assert detect_printed_plots(img, "f001", FINAL_3X3.mark_classes) == []
    # a bright saturated green cube, ~3 cm at 1.2 m altitude (~11 px)
    cv2.rectangle(img, (203, 203), (214, 214), (0, 200, 0), -1)
    dets = detect_printed_plots(img, "f002", FINAL_3X3.mark_classes)
    assert len(dets) == 1 and dets[0].klass == "U"


@pytest.mark.parametrize("klass,bgr", [("A", (30, 30, 220)), ("B", (200, 70, 30))])
def test_red_and_blue_cubes_are_read(klass, bgr):
    img = np.full((IMG_H, IMG_W, 3), (175, 208, 220), np.uint8)
    cv2.rectangle(img, (100, 120), (316, 296), (142, 181, 179), -1)
    cv2.circle(img, (208, 208), 7, bgr, -1)
    dets = detect_printed_plots(img, "f003", FINAL_3X3.mark_classes)
    assert len(dets) == 1 and dets[0].klass == klass
