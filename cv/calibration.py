"""A1: camera / local-frame calibration.

Pixel -> local navigation frame uses the known nadir camera model.  The
local -> field F similarity is fitted from the four calibration markers and
validated on two independent check points.  A direct pixel -> F homography is
also fitted on the calibration frame and reported as a second, independent
check of the flat-field assumption.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import colorsys

import cv2
import numpy as np

from shared.frames import apply_similarity, similarity_from_points, transform_record
from shared.world import CALIB_MARKERS, CHECK_MARKERS, HFOV, IMG_H, IMG_W


class CalibrationError(RuntimeError):
    pass


# The independent check points tell us how well the flat-field model holds.
# Above this residual the coordinates are not trustworthy enough for a 0.13 m
# recon budget, so the run is refused and reconnaissance must be repeated
# (task C7) instead of acting on a doubtful coordinate.
MAX_CHECK_ERROR_MM = 30.0


def camera_f_px(width: int = IMG_W, hfov_deg: float = HFOV) -> float:
    return (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)


def pixel_to_local(u: float, v: float, pose: dict,
                   f_px: float | None = None) -> tuple[float, float]:
    """Pixel -> local navigation frame, given the pose in that local frame."""
    f_px = f_px or camera_f_px()
    alt = float(pose["alt"])
    yaw = math.radians(float(pose["yaw"]))
    rx = (u - IMG_W / 2.0) * alt / f_px
    ry = -(v - IMG_H / 2.0) * alt / f_px
    # Invert the camera yaw: the image is rotated by +yaw relative to L.
    dx = rx * math.cos(yaw) + ry * math.sin(yaw)
    dy = -rx * math.sin(yaw) + ry * math.cos(yaw)
    return float(pose["x"]) + dx, float(pose["y"]) + dy


def local_to_pixel(x: float, y: float, pose: dict,
                   f_px: float | None = None) -> tuple[float, float]:
    f_px = f_px or camera_f_px()
    alt = float(pose["alt"])
    yaw = math.radians(float(pose["yaw"]))
    dx, dy = x - float(pose["x"]), y - float(pose["y"])
    rx = dx * math.cos(yaw) - dy * math.sin(yaw)
    ry = dx * math.sin(yaw) + dy * math.cos(yaw)
    return IMG_W / 2.0 + rx / alt * f_px, IMG_H / 2.0 - ry / alt * f_px


def _bgr(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    return int(rgb[2]), int(rgb[1]), int(rgb[0])


def centroid(frame: np.ndarray, bgr: tuple[int, int, int], tol: int = 45):
    d = np.abs(frame.astype(np.int16) - np.array(bgr, np.int16)).sum(axis=2)
    mask = (d < tol).astype(np.uint8)
    n, _, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[i, cv2.CC_STAT_AREA] < 30:
        return None
    return float(cents[i][0]), float(cents[i][1])


def centroid_hsv(frame: np.ndarray, colors: dict[str, tuple[int, int, int]],
                 hue_tol_deg: float = 12.0, min_sat: int = 90,
                 min_val: int = 70, min_area: int = 25
                 ) -> dict[str, tuple[float, float]]:
    """Hue-based fallback for printed markers under real light.

    ``colors`` maps a marker name to its nominal RGB.  The OpenCV hue channel is
    degrees/2, so the tolerance is halved as well.  A hue window that crosses 0°
    is split into two ranges instead of silently matching nothing.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    out: dict[str, tuple[float, float]] = {}
    for name, rgb in colors.items():
        # colorsys returns hue in 0..1; OpenCV stores it as 0..179, i.e. degrees
        # divided by two, so the product *180 is already in OpenCV units.
        h = colorsys.rgb_to_hsv(*[c / 255.0 for c in rgb])[0] * 180.0
        tol = hue_tol_deg / 2.0
        lo, hi = h - tol, h + tol
        if lo < 0:
            mask = (cv2.inRange(hsv, (0, min_sat, min_val), (int(hi), 255, 255))
                    | cv2.inRange(hsv, (int(180 + lo), min_sat, min_val), (179, 255, 255)))
        elif hi > 179:
            mask = (cv2.inRange(hsv, (int(lo), min_sat, min_val), (179, 255, 255))
                    | cv2.inRange(hsv, (0, min_sat, min_val), (int(hi - 180), 255, 255)))
        else:
            mask = cv2.inRange(hsv, (int(lo), min_sat, min_val), (int(hi), 255, 255))
        n, _, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
        best = None
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            if best is None or area > best[0]:
                best = (area, cents[i])
        if best is not None:
            out[name] = (float(best[1][0]), float(best[1][1]))
    return out


def detect_markers(frame: np.ndarray) -> dict[str, tuple[float, float]]:
    """Find the calibration squares.

    The simulator renders the nominal RGB exactly, so a tight BGR match is the
    first choice.  A printed marker under real light never matches that closely
    (white balance, shading, JPEG), so any marker that the exact match misses is
    retried with a hue window and a saturation floor.  Hue is used instead of
    RGB distance because it survives brightness changes; the saturation floor
    keeps the warm-white card stock out of the mask.
    """
    found = {}
    wanted = {**CALIB_MARKERS, **CHECK_MARKERS}
    for name, (_, _, rgb) in wanted.items():
        c = centroid(frame, _bgr(rgb))
        if c is not None:
            found[name] = c
    missing = [n for n in wanted if n not in found]
    if missing:
        found.update(centroid_hsv(frame, {n: wanted[n][2] for n in missing}))
    return found


@dataclass
class Calibration:
    f_px: float
    transform: tuple[float, float, float, float]   # L -> F similarity
    homography: np.ndarray | None                  # pixel -> F on calib frame
    check_errors_mm: dict[str, float]
    fit_errors_mm: dict[str, float]
    markers: dict[str, tuple[float, float]]
    check_points: dict[str, tuple[float, float]]
    worst_check_mm: float

    def as_dict(self) -> dict:
        return {
            "f_px": self.f_px,
            "local_to_field": transform_record(self.transform),
            "homography_pixel_to_field": (None if self.homography is None
                                          else self.homography.tolist()),
            "fit_errors_mm": self.fit_errors_mm,
            "check_errors_mm": self.check_errors_mm,
            "worst_check_mm": self.worst_check_mm,
            "markers_px": {k: list(v) for k, v in self.markers.items()},
            "check_points_px": {k: list(v) for k, v in self.check_points.items()},
        }


def calibrate(frame: np.ndarray, pose_local: dict,
              f_px: float | None = None) -> Calibration:
    """Fit L -> F and pixel -> F from the calibration frame.

    ``pose_local`` is the camera pose in the local navigation frame.  ``f_px``
    overrides the nominal focal length: a real camera must use the value from
    its intrinsic calibration, otherwise every pixel-to-metre conversion is
    scaled by the ratio of the real and nominal fields of view.
    """
    f_px = float(f_px) if f_px else camera_f_px()
    found = detect_markers(frame)
    missing = [k for k in CALIB_MARKERS if k not in found]
    if missing:
        raise CalibrationError(f"calibration markers not found: {missing}")

    src_local: list[tuple[float, float]] = []
    dst_field: list[tuple[float, float]] = []
    fit_errors: dict[str, float] = {}
    for name, (x, y, _rgb) in CALIB_MARKERS.items():
        u, v = found[name]
        lx, ly = pixel_to_local(u, v, pose_local, f_px)
        src_local.append((lx, ly))
        dst_field.append((x, y))
    transform = similarity_from_points(src_local, dst_field)
    for name, (x, y, _rgb) in CALIB_MARKERS.items():
        lx, ly = pixel_to_local(*found[name], pose_local, f_px)
        fx, fy = apply_similarity(transform, lx, ly)
        fit_errors[name] = math.hypot(fx - x, fy - y) * 1000.0

    check_errors: dict[str, float] = {}
    check_pts: dict[str, tuple[float, float]] = {}
    for name, (x, y, _rgb) in CHECK_MARKERS.items():
        if name not in found:
            check_errors[name] = float("inf")
            continue
        check_pts[name] = found[name]
        lx, ly = pixel_to_local(*found[name], pose_local, f_px)
        fx, fy = apply_similarity(transform, lx, ly)
        check_errors[name] = math.hypot(fx - x, fy - y) * 1000.0

    homography = None
    try:
        src_px = np.array([found[n] for n in CALIB_MARKERS], np.float32)
        dst = np.array([[CALIB_MARKERS[n][0], CALIB_MARKERS[n][1]]
                        for n in CALIB_MARKERS], np.float32)
        homography = cv2.getPerspectiveTransform(src_px, dst)
    except cv2.error:
        homography = None

    worst = max(check_errors.values()) if check_errors else float("inf")
    if worst > MAX_CHECK_ERROR_MM:
        raise CalibrationError(
            f"контрольные точки вне допуска: худшая {worst:.1f} мм "
            f"при пределе {MAX_CHECK_ERROR_MM:.0f} мм; нужна повторная разведка")
    return Calibration(f_px=f_px, transform=transform, homography=homography,
                       check_errors_mm=check_errors, fit_errors_mm=fit_errors,
                       markers=found, check_points=check_pts,
                       worst_check_mm=worst)
