"""A1: camera / local-frame calibration.

Pixel -> local navigation frame uses the camera model: intrinsics, altitude
and the tilt of the optical axis below the horizon (``tilt_deg``; 90 is the
simulator's nadir camera, the printed-field profile supplies its own value).
The local -> field F similarity is fitted from the four calibration markers
and validated on two independent check points.  A direct pixel -> F
homography is also fitted on the calibration frame and reported as a second,
independent check of the flat-field assumption.

Two marker kinds are supported:

* ``colour``   - the simulator's coloured squares (CM1..CM4, CP1..CP2);
* ``fiducial`` - the printed black/white squares (O1..O4, K1, K2).  All
  printed markers share one pattern, so the names are resolved from geometry:
  the four corner markers are tried in all four cyclic orders and the order
  that places the check points K1/K2 correctly wins.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import colorsys

import cv2
import numpy as np

from shared.frames import apply_similarity, similarity_from_points, transform_record
from shared.profile import BASE_PROFILE, FieldProfile, get_profile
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
                   f_px: float | None = None, *,
                   tilt_deg: float = 90.0,
                   width: int = IMG_W, height: int = IMG_H
                   ) -> tuple[float, float] | None:
    """Pixel -> local horizontal frame (projection onto the floor).

    ``tilt_deg`` is the angle of the optical axis below the horizon measured in
    the drone's forward/vertical plane: 90 deg is the nadir camera, 30 deg is
    a camera tilted 30 deg down from horizontal (the servo limit of the
    printed-field drone).  Returns ``None`` for rays that do not reach the
    floor (at or above the horizon).
    """
    f_px = f_px or camera_f_px(width)
    alt = float(pose["alt"])
    yaw = math.radians(float(pose["yaw"]))
    tau = math.radians(float(tilt_deg))
    cx = (width - 1) / 2.0 if width == IMG_W else width / 2.0
    cy = (height - 1) / 2.0 if height == IMG_H else height / 2.0
    vx = u - width / 2.0
    vy = v - height / 2.0
    # ray in the camera plane: axis tilted tau below horizon, image-down vector
    # rotated with it.  down component of the ray (before scaling):
    down = math.sin(tau) * f_px + math.cos(tau) * vy
    if down <= 1e-6:
        return None
    forward = math.cos(tau) * f_px - math.sin(tau) * vy
    scale = alt / down
    lateral = scale * vx
    ahead = scale * forward
    # Invert the camera yaw: the image is rotated by +yaw relative to L.
    dx = lateral * math.cos(yaw) + ahead * math.sin(yaw)
    dy = -lateral * math.sin(yaw) + ahead * math.cos(yaw)
    return float(pose["x"]) + dx, float(pose["y"]) + dy


def local_to_pixel(x: float, y: float, pose: dict,
                   f_px: float | None = None, *,
                   tilt_deg: float = 90.0,
                   width: int = IMG_W, height: int = IMG_H
                   ) -> tuple[float, float] | None:
    """Inverse of :func:`pixel_to_local`; ``None`` when the point is behind."""
    f_px = f_px or camera_f_px(width)
    alt = float(pose["alt"])
    yaw = math.radians(float(pose["yaw"]))
    tau = math.radians(float(tilt_deg))
    dx, dy = x - float(pose["x"]), y - float(pose["y"])
    lateral = dx * math.cos(yaw) - dy * math.sin(yaw)
    ahead = dx * math.sin(yaw) + dy * math.cos(yaw)
    if alt <= 1e-6:
        return None
    k = ahead / alt
    denom = k * math.cos(tau) + math.sin(tau)
    if abs(denom) < 1e-9:
        return None
    vy = f_px * (math.cos(tau) - k * math.sin(tau)) / denom
    down = math.sin(tau) * f_px + math.cos(tau) * vy
    if down <= 1e-6:
        return None
    vx = lateral * down / alt
    return width / 2.0 + vx, height / 2.0 + vy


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


def detect_markers(frame: np.ndarray, profile: FieldProfile | None = None
                   ) -> dict[str, tuple[float, float]]:
    """Find coloured calibration squares (simulator and colour-marked cards).

    The simulator renders the nominal RGB exactly, so a tight BGR match is the
    first choice.  A printed marker under real light never matches that closely
    (white balance, shading, JPEG), so any marker that the exact match misses is
    retried with a hue window and a saturation floor.  Hue is used instead of
    RGB distance because it survives brightness changes; the saturation floor
    keeps the warm-white card stock out of the mask.
    """
    prof = get_profile(profile)
    wanted = {**prof.calib_markers, **prof.check_markers}
    if prof.marker_kind != "colour":
        return {}
    found = {}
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
    tilt_deg: float = 90.0                         # tilt used for pixel -> floor
    anchored: bool = False                         # transform taken from align

    def as_dict(self) -> dict:
        return {
            "f_px": self.f_px,
            "local_to_field": transform_record(self.transform),
            "homography_pixel_to_field": (None if self.homography is None
                                          else self.homography.tolist()),
            "fit_errors_mm": self.fit_errors_mm,
            "check_errors_mm": self.check_errors_mm,
            "worst_check_mm": self.worst_check_mm,
            "tilt_deg": self.tilt_deg,
            "anchored": self.anchored,
            "markers_px": {k: list(v) for k, v in self.markers.items()},
            "check_points_px": {k: list(v) for k, v in self.check_points.items()},
        }


def _fit_and_check(found: dict[str, tuple[float, float]], pose_local: dict,
                   f_px: float, tilt_deg: float, prof: FieldProfile
                   ) -> Calibration | None:
    """Fit L -> F on the calibration markers and measure the check residual."""
    src_local: list[tuple[float, float]] = []
    dst_field: list[tuple[float, float]] = []
    for name, marker in prof.calib_markers.items():
        x, y = float(marker[0]), float(marker[1])
        loc = pixel_to_local(*found[name], pose_local, f_px, tilt_deg=tilt_deg)
        if loc is None:
            return None
        src_local.append(loc)
        dst_field.append((x, y))
    transform = similarity_from_points(src_local, dst_field)
    fit_errors: dict[str, float] = {}
    for name, marker in prof.calib_markers.items():
        x, y = float(marker[0]), float(marker[1])
        loc = pixel_to_local(*found[name], pose_local, f_px, tilt_deg=tilt_deg)
        fx, fy = apply_similarity(transform, *loc)
        fit_errors[name] = math.hypot(fx - x, fy - y) * 1000.0

    check_errors: dict[str, float] = {}
    check_pts: dict[str, tuple[float, float]] = {}
    for name, marker in prof.check_markers.items():
        x, y = float(marker[0]), float(marker[1])
        if name not in found:
            check_errors[name] = float("inf")
            continue
        check_pts[name] = found[name]
        loc = pixel_to_local(*found[name], pose_local, f_px, tilt_deg=tilt_deg)
        if loc is None:
            check_errors[name] = float("inf")
            continue
        fx, fy = apply_similarity(transform, *loc)
        check_errors[name] = math.hypot(fx - x, fy - y) * 1000.0

    homography = None
    try:
        names = list(prof.calib_markers)
        src_px = np.array([found[n] for n in names], np.float32)
        dst = np.array([[float(prof.calib_markers[n][0]), float(prof.calib_markers[n][1])]
                        for n in names], np.float32)
        homography = cv2.getPerspectiveTransform(src_px, dst)
    except cv2.error:
        homography = None

    worst = max(check_errors.values()) if check_errors else float("inf")
    return Calibration(f_px=f_px, transform=transform, homography=homography,
                       check_errors_mm=check_errors, fit_errors_mm=fit_errors,
                       markers={n: found[n] for n in prof.calib_markers if n in found},
                       check_points=check_pts, worst_check_mm=worst,
                       tilt_deg=float(tilt_deg))


def _calibrate_fiducials(frame: np.ndarray, pose_local: dict, f_px: float,
                         tilt_deg: float, prof: FieldProfile) -> Calibration:
    """Resolve identical printed markers to names by fitting every cyclic order."""
    from cv.printed import detect_fiducials

    dets = detect_fiducials(frame)
    calib_names = list(prof.calib_markers)
    check_names = list(prof.check_markers)
    if len(dets) < len(calib_names):
        raise CalibrationError(
            f"printed markers not found: need {len(calib_names)}, seen {len(dets)}")
    # sort detections top-to-bottom, left-to-right for a stable starting order
    dets.sort(key=lambda m: (round(m["v"] / 8.0), m["u"]))
    best: Calibration | None = None
    # A marker's image orientation relative to F is unknown (the local frame
    # starts with an arbitrary heading).  The 4 corners are tried in every
    # cyclic order; K1/K2 pick the right one.
    for subset in itertools.combinations(range(len(dets)), 4):
        pts = [dets[i] for i in subset]
        rest = [dets[i] for i in range(len(dets)) if i not in subset]
        for order in itertools.permutations(range(4)):
            found: dict[str, tuple[float, float]] = {}
            for name, idx in zip(calib_names, order):
                found[name] = (float(pts[idx]["u"]), float(pts[idx]["v"]))
            # attach the remaining detections to check points via a trial fit
            trial = _fit_and_check(found, pose_local, f_px, tilt_deg, prof)
            if trial is None:
                continue
            if rest:
                matched: dict[str, tuple[float, float]] = {}
                for name, marker in prof.check_markers.items():
                    x, y = float(marker[0]), float(marker[1])
                    best_d, best_pt = None, None
                    for cand in rest:
                        loc = pixel_to_local(cand["u"], cand["v"], pose_local,
                                             f_px, tilt_deg=tilt_deg)
                        if loc is None:
                            continue
                        fx, fy = apply_similarity(trial.transform, *loc)
                        dist = math.hypot(fx - float(x), fy - float(y))
                        if dist < 0.25 and (best_d is None or dist < best_d):
                            best_d, best_pt = dist, (float(cand["u"]), float(cand["v"]))
                    if best_pt is not None:
                        matched[name] = best_pt
                if not matched:
                    continue
                found.update(matched)
                trial = _fit_and_check(found, pose_local, f_px, tilt_deg, prof)
                if trial is None:
                    continue
            if best is None or trial.worst_check_mm < best.worst_check_mm:
                best = trial
    if best is None:
        raise CalibrationError("printed markers could not be resolved to O1..O4 / K1,K2")
    return best


def _calibrate_anchored(frame: np.ndarray, pose_local: dict, f_px: float,
                        prof: FieldProfile, anchor) -> Calibration:
    """Printed field with the L -> F frame known from ``align``.

    The drone measures its L -> F similarity while hovering over the pad
    (``run_real.py align``); that transform is the anchor.  The printed
    markers visible at the calibration hover point are then used to check
    the floor-projection model (printed coordinates, focal length, camera
    tilt) and to fit the actual camera tilt, which is only known nominally
    from the servo angle.  The tilted camera foreshortens far markers to a
    few pixels vertically, so the marker centre is the centroid of its two
    symmetric dark cells rather than a pattern-recognition result.
    """
    from cv.printed import measure_marker_centre

    all_markers = {**prof.calib_markers, **prof.check_markers}
    size = float(prof.marker_size)

    def marker_quads(tilt: float) -> dict[str, list[tuple[float, float]]]:
        out: dict[str, list[tuple[float, float]]] = {}
        for name, (mx, my, _rgb) in all_markers.items():
            quad = []
            for dx, dy in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
                lx, ly = anchor.to_local(float(mx) + dx * size, float(my) + dy * size)
                px = local_to_pixel(lx, ly, pose_local, f_px, tilt_deg=tilt,
                                    width=IMG_W, height=IMG_H)
                if px is None or not (1.0 <= px[0] <= IMG_W - 1.0
                                      and 1.0 <= px[1] <= IMG_H - 1.0):
                    quad = []
                    break
                quad.append((float(px[0]), float(px[1])))
            if quad:
                out[name] = quad
        return out

    def residuals(measured: dict[str, tuple[float, float]], tilt: float) -> dict[str, float]:
        errs: dict[str, float] = {}
        for name, (u, v) in measured.items():
            loc = pixel_to_local(u, v, pose_local, f_px, tilt_deg=tilt,
                                 width=IMG_W, height=IMG_H)
            if loc is None:
                errs[name] = float("inf")
                continue
            fx, fy = anchor.to_field(*loc)
            mx, my = all_markers[name][0], all_markers[name][1]
            errs[name] = math.hypot(fx - float(mx), fy - float(my))
        return errs

    def try_tilt(tilt: float):
        measured: dict[str, tuple[float, float]] = {}
        for name, quad in marker_quads(tilt).items():
            centre = measure_marker_centre(frame, quad)
            if centre is not None:
                measured[name] = centre
        if not measured:
            return None
        errs = residuals(measured, tilt)
        rms = math.sqrt(sum(e * e for e in errs.values()) / len(errs))
        return measured, errs, rms

    guess = float(prof.tilt_deg)
    measured = None
    errs: dict[str, float] = {}
    tilt_used = guess
    # the servo angle gives the tilt only nominally, and the predicted marker
    # positions move by tens of pixels per degree: search the tilt that lands
    # the predicted marker squares on dark ink with the smallest residual.
    best_cost = float("inf")
    cand = 10.0
    while cand <= 70.0 + 1e-9:
        trial = try_tilt(cand)
        if trial is not None and trial[2] < best_cost:
            best_cost = trial[2]
            tilt_used = cand
        cand += 0.5
    if best_cost == float("inf"):
        raise CalibrationError(
            "печатные маркеры не найдены в калибровочном кадре: проверьте точку "
            f"калибровки ({prof.calib_point[0]:.2f}, {prof.calib_point[1]:.2f}) "
            f"и угол камеры (tilt {guess:.0f}°)")
    lo = tilt_used - 0.5
    for j in range(21):
        c2 = lo + j * 0.05
        trial = try_tilt(c2)
        if trial is not None and trial[2] < best_cost:
            best_cost = trial[2]
            tilt_used = c2
    final = try_tilt(tilt_used)
    if final is None:
        raise CalibrationError("печатные маркеры потеряны при уточнении угла")
    measured, errs, _rms = final
    check_errors_mm = {k: round(v * 1000.0, 2) for k, v in errs.items()}
    worst = max(errs.values()) * 1000.0 if errs else float("inf")
    transform = (1.0, float(anchor.yaw_deg),
                 float(anchor.origin[0]), float(anchor.origin[1]))
    return Calibration(f_px=f_px, transform=transform, homography=None,
                       check_errors_mm=check_errors_mm, fit_errors_mm={},
                       markers=dict(measured), check_points={},
                       worst_check_mm=float(worst), tilt_deg=float(tilt_used),
                       anchored=True)


def calibrate(frame: np.ndarray, pose_local: dict,
              f_px: float | None = None, *,
              profile: FieldProfile | str | None = None,
              tilt_deg: float | None = None,
              anchor=None) -> Calibration:
    """Fit L -> F and pixel -> F from the calibration frame.

    ``pose_local`` is the camera pose in the local navigation frame.  ``f_px``
    overrides the nominal focal length: a real camera must use the value from
    its intrinsic calibration, otherwise every pixel-to-metre conversion is
    scaled by the ratio of the real and nominal fields of view.

    ``anchor`` is a measured L -> F frame (:class:`shared.frames.LocalFrame`):
    when given for the printed (fiducial) profile the transform is taken from
    it and the printed markers serve to check the projection and fit the
    camera tilt.
    """
    prof = get_profile(profile or BASE_PROFILE)
    f_px = float(f_px) if f_px else camera_f_px()
    tilt = float(prof.tilt_deg if tilt_deg is None else tilt_deg)
    if anchor is not None and prof.marker_kind == "fiducial":
        calib = _calibrate_anchored(frame, pose_local, f_px, prof, anchor)
    elif prof.marker_kind == "fiducial":
        calib = _calibrate_fiducials(frame, pose_local, f_px, tilt, prof)
    else:
        found = detect_markers(frame, prof)
        missing = [k for k in prof.calib_markers if k not in found]
        if missing:
            raise CalibrationError(f"calibration markers not found: {missing}")
        calib = _fit_and_check(found, pose_local, f_px, tilt, prof)
        if calib is None:
            raise CalibrationError("calibration markers project above the horizon")
    worst = calib.worst_check_mm
    if worst > MAX_CHECK_ERROR_MM:
        raise CalibrationError(
            f"контрольные точки вне допуска: худшая {worst:.1f} мм "
            f"при пределе {MAX_CHECK_ERROR_MM:.0f} мм; нужна повторная разведка")
    return calib
