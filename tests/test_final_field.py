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


def test_final_profile_is_a_tilted_camera_survey():
    assert FINAL_3X3.tilt_deg == pytest.approx(30.0)
    assert FINAL_3X3.gimbal_deg == pytest.approx(30.0)
    assert (FINAL_3X3.field_w, FINAL_3X3.field_h) == (3.0, 3.0)
    assert FINAL_3X3.alt_nominal == pytest.approx(1.2)
    assert len(FINAL_3X3.scan_path) == 9
    assert FINAL_3X3.calib_point == pytest.approx((1.20, 0.45))


def test_recon_scan_stays_clear_of_the_forbidden_zone():
    path = list(FINAL_3X3.scan_path) + [FINAL_3X3.calib_point]
    for x, y in path:
        # stations may sit just outside the printed sheet (south side, y=-0.6)
        assert -0.8 <= x <= 3.8 and -0.8 <= y <= 3.8
        assert distance_to_polygon(x, y, FINAL_3X3.no_fly) > FORBIDDEN_EXPANSION
    from cv.planner import safe_leg
    for a, b in zip(path, path[1:]):
        leg = safe_leg(a, b, list(FINAL_3X3.no_fly), field_w=3.0, field_h=3.0)
        assert leg is not None, (a, b)


def _plot_quad(plot, station, profile=FINAL_3X3):
    s = 0.5
    w, h = plot.get("outer_w", 0.567), plot.get("outer_h", 0.463)
    pose = {"x": station[0], "y": station[1], "alt": profile.alt_nominal, "yaw": 0.0}
    quad = []
    for dx, dy in ((-s * w, -s * h), (s * w, -s * h), (s * w, s * h), (-s * w, s * h)):
        px = local_to_pixel(plot["x"] + dx, plot["y"] + dy, pose, camera_f_px(IMG_W),
                            tilt_deg=profile.tilt_deg)
        if px is None:
            return None
        quad.append(px)
    return quad


def test_tilted_scan_covers_every_plot_with_enough_resolution():
    f_px = camera_f_px(IMG_W)
    for plot in FINAL_3X3.plots:
        covered = False
        for station in FINAL_3X3.scan_path:
            quad = _plot_quad(plot, station)
            if quad is None:
                continue
            xs = [p[0] for p in quad]
            ys = [p[1] for p in quad]
            if min(xs) < 6 or max(xs) > IMG_W - 6 or min(ys) < 6 or max(ys) > IMG_H - 6:
                continue
            import cv2 as _cv
            import numpy as _np
            arr = _np.array(quad, _np.float32)
            area_frac = float(_cv.contourArea(arr)) / (IMG_W * IMG_H)
            sides = [float(_np.linalg.norm(arr[i] - arr[(i + 1) % 4])) for i in range(4)]
            dx = plot["x"] - station[0]
            dy = plot["y"] - station[1]
            slant = math.sqrt(dx * dx + dy * dy + FINAL_3X3.alt_nominal ** 2)
            cube_px = 0.03 * f_px / slant
            if (0.004 <= area_frac <= 0.35 and max(sides) / min(sides) <= 2.2
                    and cube_px >= 7.0):
                covered = True
                break
        assert covered, plot["id"]


def test_calibration_station_sees_printed_markers():
    from cv.calibration import local_to_pixel as l2p
    pose = {"x": FINAL_3X3.calib_point[0], "y": FINAL_3X3.calib_point[1],
            "alt": FINAL_3X3.alt_nominal, "yaw": 0.0}
    seen = []
    for table in (FINAL_3X3.calib_markers, FINAL_3X3.check_markers):
        for name, (mx, my, _rgb) in table.items():
            quad = [l2p(mx + dx, my + dy, pose, camera_f_px(IMG_W),
                        tilt_deg=FINAL_3X3.tilt_deg)
                    for dx, dy in ((-0.06, -0.06), (0.06, -0.06), (0.06, 0.06), (-0.06, 0.06))]
            if all(p is not None and 4 <= p[0] <= IMG_W - 4 and 4 <= p[1] <= IMG_H - 4
                   for p in quad):
                seen.append(name)
    assert len(seen) >= 3 and {"O1", "O2", "K1"} <= set(seen)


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
    alt = 2.9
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


def _draw_anchored_marker(img: np.ndarray, centre, quad) -> None:
    """Paint the dark cells as a filled blob symmetric about the marker centre."""
    xs = [p[0] for p in quad]
    ys = [p[1] for p in quad]
    hw = max(1.0, (max(xs) - min(xs)) * 0.18)
    hh = max(1.0, (max(ys) - min(ys)) * 0.20)
    a = (int(round(centre[0] - hw)), int(round(centre[1] - hh)))
    b = (int(round(centre[0] + hw)), int(round(centre[1] + hh)))
    cv2.rectangle(img, a, b, (20, 20, 20), -1)


def test_anchored_calibration_checks_markers_and_fits_the_camera_tilt():
    f_px = camera_f_px(IMG_W)
    anchor = LocalFrame("L_real", (0.475, 1.275), 0.0)
    station = FINAL_3X3.calib_point
    lx, ly = anchor.to_local(*station)
    pose = {"x": lx, "y": ly, "alt": FINAL_3X3.alt_nominal, "yaw": 0.0}
    truth_tilt = 27.5          # the profile says 30: the fit must find the truth
    from cv.calibration import local_to_pixel as l2p
    img = np.full((IMG_H, IMG_W, 3), 255, np.uint8)
    drawn = 0
    for table in (FINAL_3X3.calib_markers, FINAL_3X3.check_markers):
        for _name, (mx, my, _rgb) in table.items():
            quad = []
            for dx, dy in ((-0.06, -0.06), (0.06, -0.06), (0.06, 0.06), (-0.06, 0.06)):
                ax, ay = anchor.to_local(mx + dx, my + dy)
                px = l2p(ax, ay, pose, f_px, tilt_deg=truth_tilt)
                quad.append(px)
            if any(p is None or not (4 <= p[0] <= IMG_W - 4 and 4 <= p[1] <= IMG_H - 4)
                   for p in quad):
                continue
            c = l2p(*anchor.to_local(mx, my), pose, f_px, tilt_deg=truth_tilt)
            _draw_anchored_marker(img, c, quad)
            drawn += 1
    assert drawn >= 3

    cal = calibrate(img, pose, f_px, profile=FINAL_3X3, anchor=anchor)
    assert cal.anchored
    assert cal.tilt_deg == pytest.approx(truth_tilt, abs=0.4)
    assert cal.worst_check_mm < 15.0
    assert set(cal.check_errors_mm) == {"O1", "O2", "K1"}
    # the transform is exactly the measured alignment
    ax, ay = apply_similarity(cal.transform, lx, ly)
    assert (ax, ay) == pytest.approx(station, abs=1e-9)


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
