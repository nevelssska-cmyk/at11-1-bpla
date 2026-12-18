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
MAX_CHECK_ERROR_MM = 35.0


def calibration_quality_errors(calibration, profile) -> list[str]:
    """Reject a survey whose calibration cannot support target coordinates."""
    errors: list[str] = []
    worst = float(getattr(calibration, "worst_check_mm", float("inf")))
    if worst > MAX_CHECK_ERROR_MM:
        errors.append(f"calibration_check_error_too_large:{worst:.1f}mm")
    tilt = float(getattr(calibration, "tilt_deg", getattr(profile, "tilt_deg", 90.0)))
    nominal = float(getattr(profile, "tilt_deg", 90.0))
    if abs(tilt - nominal) > 15.0:
        errors.append(f"calibration_tilt_implausible:{tilt:.1f}deg vs nominal {nominal:.1f}deg")
    return errors


def camera_f_px(width: int = IMG_W, hfov_deg: float = HFOV) -> float:
    return (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)


def pixel_to_local(u: float, v: float, pose: dict,
                   f_px: float | None = None, *,
                   tilt_deg: float = 90.0,
                   width: int = IMG_W, height: int = IMG_H,
                   cx: float | None = None, cy: float | None = None
                   ) -> tuple[float, float] | None:
    """Pixel -> local horizontal frame (projection onto the floor).

    ``tilt_deg`` is the angle of the optical axis below the horizon measured in
    the drone's forward/vertical plane: 90 deg is the nadir camera, 30 deg is
    a camera tilted 30 deg down from horizontal (the servo limit of the
    printed-field drone).  ``cx``/``cy`` are the camera principal point in
    these image pixels; the image centre is used when they are omitted.
    Returns ``None`` for rays that do not reach the floor (at or above the
    horizon).
    """
    f_px = f_px or camera_f_px(width)
    alt = float(pose["alt"])
    yaw = math.radians(float(pose["yaw"]))
    tau = math.radians(float(tilt_deg))
    cx = width / 2.0 if cx is None else float(cx)
    cy = height / 2.0 if cy is None else float(cy)
    vx = u - cx
    vy = v - cy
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
                   width: int = IMG_W, height: int = IMG_H,
                   cx: float | None = None, cy: float | None = None
                   ) -> tuple[float, float] | None:
    """Inverse of :func:`pixel_to_local`; ``None`` when the point is behind."""
    f_px = f_px or camera_f_px(width)
    alt = float(pose["alt"])
    yaw = math.radians(float(pose["yaw"]))
    tau = math.radians(float(tilt_deg))
    cx = width / 2.0 if cx is None else float(cx)
    cy = height / 2.0 if cy is None else float(cy)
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
    return cx + vx, cy + vy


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
    cx: float | None = None                        # analysis principal point
    cy: float | None = None

    def as_dict(self) -> dict:
        return {
            "f_px": self.f_px,
            "cx_px": self.cx,
            "cy_px": self.cy,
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
                   f_px: float, tilt_deg: float, prof: FieldProfile,
                   cx: float | None = None, cy: float | None = None
                   ) -> Calibration | None:
    """Fit L -> F on the calibration markers and measure the check residual."""
    src_local: list[tuple[float, float]] = []
    dst_field: list[tuple[float, float]] = []
    for name, marker in prof.calib_markers.items():
        x, y = float(marker[0]), float(marker[1])
        loc = pixel_to_local(*found[name], pose_local, f_px, tilt_deg=tilt_deg,
                             cx=cx, cy=cy)
        if loc is None:
            return None
        src_local.append(loc)
        dst_field.append((x, y))
    transform = similarity_from_points(src_local, dst_field)
    fit_errors: dict[str, float] = {}
    for name, marker in prof.calib_markers.items():
        x, y = float(marker[0]), float(marker[1])
        loc = pixel_to_local(*found[name], pose_local, f_px, tilt_deg=tilt_deg,
                             cx=cx, cy=cy)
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
        loc = pixel_to_local(*found[name], pose_local, f_px, tilt_deg=tilt_deg,
                             cx=cx, cy=cy)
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
                       tilt_deg=float(tilt_deg), cx=cx, cy=cy)


def _calibrate_fiducials(frame: np.ndarray, pose_local: dict, f_px: float,
                         tilt_deg: float, prof: FieldProfile,
                         cx: float | None = None, cy: float | None = None
                         ) -> Calibration:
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
            trial = _fit_and_check(found, pose_local, f_px, tilt_deg, prof,
                                   cx=cx, cy=cy)
            if trial is None:
                continue
            if rest:
                matched: dict[str, tuple[float, float]] = {}
                for name, marker in prof.check_markers.items():
                    x, y = float(marker[0]), float(marker[1])
                    best_d, best_pt = None, None
                    for cand in rest:
                        loc = pixel_to_local(cand["u"], cand["v"], pose_local,
                                             f_px, tilt_deg=tilt_deg, cx=cx, cy=cy)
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
                trial = _fit_and_check(found, pose_local, f_px, tilt_deg, prof,
                                       cx=cx, cy=cy)
                if trial is None:
                    continue
            if best is None or trial.worst_check_mm < best.worst_check_mm:
                best = trial
    if best is None:
        raise CalibrationError("printed markers could not be resolved to O1..O4 / K1,K2")
    return best


def _calibrate_anchored(frame: np.ndarray, pose_local: dict, f_px: float,
                        prof: FieldProfile, anchor,
                        cx: float | None = None, cy: float | None = None
                        ) -> Calibration:
    """Printed field with the L -> F frame known from ``align``.

    Calibration is done on the printed black/white squares themselves: the
    square detector finds every marker independently, then each detection is
    matched to the marker whose field position projects nearest to it.  The
    camera tilt is fitted by minimising the spread of the marker residuals; a
    small residual translation of the anchor (the operator placed the pad a
    few centimetres off the nominal point) is absorbed by shifting the L -> F
    origin, never by distorting marker coordinates.  If only one square is in
    frame the nominal tilt is kept and only the small anchor translation is
    checked.
    """
    from cv.printed import detect_fiducials
    from shared.frames import LocalFrame

    dets = [d for d in detect_fiducials(frame) if float(d.get("size_px", 0.0)) >= 20.0]
    if not dets:
        # Synthetic calibration cards draw a single dark patch instead of the
        # printed 2x2 pattern; the quad sampler still measures those.
        return _calibrate_anchored_quads(frame, pose_local, f_px, prof, anchor,
                                         cx=cx, cy=cy)
    all_markers = {**prof.calib_markers, **prof.check_markers}
    max_shift = 0.45          # anchor origin correction guard, metres
    # Real marker centres carry ~1-2 px noise and the pose settles within a
    # few centimetres; 30 mm was too tight for two visibly clean squares
    # (observed 31 mm).  Keep the rejection of a genuinely shifted marker
    # (35 cm in the regression test gives ~175 mm spread).
    max_residual = 0.050

    def predicted(tilt: float) -> dict[str, tuple[float, float]]:
        out: dict[str, tuple[float, float]] = {}
        for name, (mx, my, _rgb) in all_markers.items():
            lx, ly = anchor.to_local(float(mx), float(my))
            px = local_to_pixel(lx, ly, pose_local, f_px, tilt_deg=tilt,
                                width=IMG_W, height=IMG_H, cx=cx, cy=cy)
            if px is not None and -140 <= px[0] <= IMG_W + 140 \
                    and -140 <= px[1] <= IMG_H + 140:
                out[name] = (float(px[0]), float(px[1]))
        return out

    def match(tilt: float):
        pred = predicted(tilt)
        if not pred:
            return []
        pairs = []
        for di, d in enumerate(dets):
            for name, (pu, pv) in pred.items():
                dist = math.hypot(d["u"] - pu, d["v"] - pv)
                if dist > 150.0:
                    continue
                pairs.append((dist, di, name))
        pairs.sort(key=lambda t: t[0])
        used_d: set[int] = set()
        used_n: set[str] = set()
        matched = []
        for dist, di, name in pairs:
            if di in used_d or name in used_n:
                continue
            used_d.add(di)
            used_n.add(name)
            matched.append((name, dets[di]))
        return matched

    def residuals(matched, tilt: float):
        errs: dict[str, tuple[float, float]] = {}
        for name, det in matched:
            loc = pixel_to_local(float(det["u"]), float(det["v"]), pose_local,
                                 f_px, tilt_deg=tilt, width=IMG_W, height=IMG_H,
                                 cx=cx, cy=cy)
            if loc is None:
                continue
            fx, fy = anchor.to_field(*loc)
            mx, my = all_markers[name][0], all_markers[name][1]
            errs[name] = (fx - float(mx), fy - float(my))
        return errs

    def evaluate(cand: float):
        matched = match(cand)
        if not matched:
            return None
        errs = residuals(matched, cand)
        if len(errs) < len(matched) or not errs:
            return None
        if len(errs) >= 2:
            dx = sum(e[0] for e in errs.values()) / len(errs)
            dy = sum(e[1] for e in errs.values()) / len(errs)
            spread = math.sqrt(sum((e[0] - dx) ** 2 + (e[1] - dy) ** 2
                                   for e in errs.values()) / len(errs))
            cost = spread
        else:
            dx, dy = next(iter(errs.values()))
            cost = 0.0
        return (cost, float(cand), matched, errs, dx, dy)

    # coarse tilt search: two or more visible squares determine the tilt.
    # With one square the profile's nominal tilt is the only honest estimate.
    best = None
    for i in range(160):
        cand = 10.0 + 0.5 * i
        res = evaluate(cand)
        if res is None:
            continue
        if len(res[2]) < 2:
            if abs(cand - float(prof.tilt_deg)) > 0.26:
                continue
        if best is None or res[0] < best[0]:
            best = res
    if best is not None and len(best[2]) >= 2:
        center = best[1]
        for j in range(-10, 11):
            cand = center + 0.05 * j
            res = evaluate(cand)
            if res is None or len(res[2]) < 2:
                continue
            if res[0] < best[0]:
                best = res

    if best is None:
        raise CalibrationError(
            "печатные маркеры не найдены в калибровочном кадре: проверьте точку "
            f"калибровки ({prof.calib_point[0]:.2f}, {prof.calib_point[1]:.2f}) "
            f"и угол камеры (tilt {float(prof.tilt_deg):.0f}°)")
    spread, tilt_used, matched, errs, dx, dy = best
    if len(matched) >= 2 and spread > max_residual:
        raise CalibrationError(
            f"калибровка по печатным маркерам не сходится: остаток "
            f"{spread * 1000.0:.1f} мм при пределе {max_residual * 1000.0:.0f} мм")
    if len(matched) == 1 and math.hypot(dx, dy) > max_shift:
        raise CalibrationError(
            f"одиночный печатный маркер даёт сдвиг привязки "
            f"{math.hypot(dx, dy):.2f} м — проверьте точку калибровки")
    if math.hypot(dx, dy) > max_shift:
        raise CalibrationError(
            f"сдвиг привязки по маркерам {math.hypot(dx, dy):.2f} м больше "
            f"допустимого {max_shift:.2f} м")
    if math.hypot(dx, dy) < 1e-6:
        dx = dy = 0.0
    # Residuals are (projected - true): if projected markers are shifted by
    # +dx, the anchor origin itself must move by -dx.
    corrected = LocalFrame(anchor.name,
                           (float(anchor.origin[0]) - dx,
                            float(anchor.origin[1]) - dy),
                           float(anchor.yaw_deg))
    transform = (1.0, float(corrected.yaw_deg),
                 float(corrected.origin[0]), float(corrected.origin[1]))

    fit_errors_mm: dict[str, float] = {}
    check_errors_mm: dict[str, float] = {}
    for name, det in matched:
        loc = pixel_to_local(float(det["u"]), float(det["v"]), pose_local,
                             f_px, tilt_deg=tilt_used, width=IMG_W, height=IMG_H,
                             cx=cx, cy=cy)
        if loc is None:
            fit_errors_mm[name] = float("inf")
            continue
        fx, fy = corrected.to_field(*loc)
        mx, my = all_markers[name][0], all_markers[name][1]
        err_mm = math.hypot(fx - float(mx), fy - float(my)) * 1000.0
        fit_errors_mm[name] = round(err_mm, 2)
        if name in prof.check_markers:
            check_errors_mm[name] = round(err_mm, 2)
    for name in prof.check_markers:
        if name not in check_errors_mm:
            check_errors_mm[name] = float("inf")
    finite = [v for v in check_errors_mm.values() if math.isfinite(v)]
    if finite:
        worst = max(finite)
    else:
        worst = max(fit_errors_mm.values()) if fit_errors_mm else float("inf")
    measured = {name: (float(det["u"]), float(det["v"]))
                for name, det in matched}
    return Calibration(f_px=f_px, transform=transform, homography=None,
                       check_errors_mm=check_errors_mm,
                       fit_errors_mm=fit_errors_mm,
                       markers=dict(measured), check_points={},
                       worst_check_mm=float(worst), tilt_deg=float(tilt_used),
                       anchored=True, cx=cx, cy=cy)

def _calibrate_anchored_quads(frame: np.ndarray, pose_local: dict, f_px: float,
                        prof: FieldProfile, anchor,
                        cx: float | None = None, cy: float | None = None
                        ) -> Calibration:
    """Printed field with the L -> F frame known from ``align``.

    The drone measures its L -> F similarity while hovering over the pad
    (``run_real.py align``); that transform is the anchor.  The printed
    markers visible at the calibration hover point are then used to check
    the floor-projection model (printed coordinates, focal length, camera
    tilt) and to fit the actual camera tilt, which is only known nominally
    from the servo angle.  The tilted camera foreshortens far markers to a
    few pixels vertically, so the marker centre is the centroid of its two
    symmetric dark cells rather than a pattern-recognition result.

    The tilt is fitted on all visible markers and then checked independently
    by leave-one-out: every marker is predicted from a tilt fitted without
    it (K1 predicts K2 and vice versa when only the two check markers are
    visible).  This catches a false dark blob that merely satisfies the fit
    used to choose the tilt.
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
                                    width=IMG_W, height=IMG_H, cx=cx, cy=cy)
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
                                 width=IMG_W, height=IMG_H, cx=cx, cy=cy)
            if loc is None:
                errs[name] = float("inf")
                continue
            fx, fy = anchor.to_field(*loc)
            mx, my = all_markers[name][0], all_markers[name][1]
            errs[name] = math.hypot(fx - float(mx), fy - float(my))
        return errs

    cache: dict[float, tuple[dict, dict]] = {}

    def evaluate(tilt: float) -> tuple[dict, dict]:
        key = round(float(tilt), 4)
        if key in cache:
            return cache[key]
        measured: dict[str, tuple[float, float]] = {}
        for name, quad in marker_quads(tilt).items():
            centre = measure_marker_centre(frame, quad)
            if centre is not None:
                measured[name] = centre
        errs = residuals(measured, tilt) if measured else {}
        cache[key] = (measured, errs)
        return cache[key]

    def _rms(errs: dict[str, float], names) -> float:
        vals = [errs[n] for n in names]
        return math.sqrt(sum(v * v for v in vals) / len(vals)) if vals else float("inf")

    def fit_subset(names: list[str]):
        """Tilt that best places ``names`` on the floor model."""
        if not names:
            return None
        best_t, best_cost = None, float("inf")

        def score(tilt: float) -> float:
            measured, errs = evaluate(tilt)
            if not all(n in measured for n in names):
                return float("inf")
            return _rms(errs, names)

        for i in range(157):
            cand = 10.0 + 0.5 * i
            cost = score(cand)
            if cost < best_cost:
                best_cost, best_t = cost, cand
        if best_t is None:
            return None
        lo = best_t - 0.5
        for j in range(21):
            cand = lo + 0.05 * j
            cost = score(cand)
            if cost < best_cost:
                best_cost, best_t = cost, cand
        measured, errs = evaluate(best_t)
        return float(best_t), float(best_cost), measured, errs

    def marker_set_ok(measured: dict) -> bool:
        # One coincidental dark blob is not a calibration: the old
        # ceiling-facing frame fitted a bogus 55 deg tilt from a single false
        # K1 hit.  Require K1 plus K2, or K1 plus a depth-separated O1/O2.
        has_depth_pair = bool({"O1", "O2"} & set(measured))
        has_check_pair = {"K1", "K2"} <= set(measured)
        return (len(measured) >= 2 and "K1" in measured
                and (has_depth_pair or has_check_pair))

    # The servo angle gives the tilt only nominally, and predicted marker
    # positions move by tens of pixels per degree: search the tilt that lands
    # the predicted marker squares on dark ink with the smallest residual.
    best_t, best_cost = None, float("inf")
    for i in range(157):
        cand = 10.0 + 0.5 * i
        measured, errs = evaluate(cand)
        if not marker_set_ok(measured):
            continue
        cost = _rms(errs, list(measured))
        if cost < best_cost:
            best_cost, best_t = cost, cand
    if best_t is None:
        raise CalibrationError(
            "╨┐╨╡╤З╨░╤В╨╜╤Л╨╡ ╨╝╨░╤А╨║╨╡╤А╤Л ╨╜╨╡ ╨╜╨░╨╣╨┤╨╡╨╜╤Л ╨▓ ╨║╨░╨╗╨╕╨▒╤А╨╛╨▓╨╛╤З╨╜╨╛╨╝ ╨║╨░╨┤╤А╨╡: ╨┐╤А╨╛╨▓╨╡╤А╤М╤В╨╡ ╤В╨╛╤З╨║╤Г "
            f"╨║╨░╨╗╨╕╨▒╤А╨╛╨▓╨║╨╕ ({prof.calib_point[0]:.2f}, {prof.calib_point[1]:.2f}) "
            f"╨╕ ╤Г╨│╨╛╨╗ ╨║╨░╨╝╨╡╤А╤Л (tilt {float(prof.tilt_deg):.0f}┬░)")
    lo = best_t - 0.5
    for j in range(21):
        cand = lo + 0.05 * j
        measured, errs = evaluate(cand)
        if not marker_set_ok(measured):
            continue
        cost = _rms(errs, list(measured))
        if cost < best_cost:
            best_cost, best_t = cost, cand
    measured, errs = evaluate(best_t)
    tilt_used = float(best_t)

    fit_errors_mm = {k: round(v * 1000.0, 2) for k, v in errs.items()}
    check_errors_m = {}
    for held in measured:
        others = [n for n in measured if n != held]
        fit = fit_subset(others)
        if fit is None:
            check_errors_m[held] = float("inf")
        else:
            _t, _c, _m, errs_fit = fit
            check_errors_m[held] = errs_fit.get(held, float("inf"))
    check_errors_mm = {k: (round(v * 1000.0, 2) if math.isfinite(v) else float("inf"))
                       for k, v in check_errors_m.items()}
    worst = max(check_errors_m.values()) * 1000.0 if check_errors_m else float("inf")
    transform = (1.0, float(anchor.yaw_deg),
                 float(anchor.origin[0]), float(anchor.origin[1]))
    return Calibration(f_px=f_px, transform=transform, homography=None,
                       check_errors_mm=check_errors_mm,
                       fit_errors_mm=fit_errors_mm,
                       markers=dict(measured), check_points={},
                       worst_check_mm=float(worst), tilt_deg=tilt_used,
                       anchored=True, cx=cx, cy=cy)



def calibrate(frame: np.ndarray, pose_local: dict,
              f_px: float | None = None, *,
              profile: FieldProfile | str | None = None,
              tilt_deg: float | None = None,
              anchor=None,
              cx: float | None = None, cy: float | None = None) -> Calibration:
    """Fit L -> F and pixel -> F from the calibration frame.

    ``pose_local`` is the camera pose in the local navigation frame.  ``f_px``
    overrides the nominal focal length: a real camera must use the value from
    its intrinsic calibration, otherwise every pixel-to-metre conversion is
    scaled by the ratio of the real and nominal fields of view.  ``cx``/``cy``
    are the principal point in analysis pixels; the image centre is assumed
    when omitted.

    ``anchor`` is a measured L -> F frame (:class:`shared.frames.LocalFrame`):
    when given for the printed (fiducial) profile the transform is taken from
    it and the printed markers serve to check the projection and fit the
    camera tilt.
    """
    prof = get_profile(profile or BASE_PROFILE)
    f_px = float(f_px) if f_px else camera_f_px()
    cx = IMG_W / 2.0 if cx is None else float(cx)
    cy = IMG_H / 2.0 if cy is None else float(cy)
    tilt = float(prof.tilt_deg if tilt_deg is None else tilt_deg)
    if anchor is not None and prof.marker_kind == "fiducial":
        calib = _calibrate_anchored(frame, pose_local, f_px, prof, anchor,
                                    cx=cx, cy=cy)
    elif prof.marker_kind == "fiducial":
        calib = _calibrate_fiducials(frame, pose_local, f_px, tilt, prof,
                                     cx=cx, cy=cy)
    else:
        found = detect_markers(frame, prof)
        missing = [k for k in prof.calib_markers if k not in found]
        if missing:
            raise CalibrationError(f"calibration markers not found: {missing}")
        calib = _fit_and_check(found, pose_local, f_px, tilt, prof, cx=cx, cy=cy)
        if calib is None:
            raise CalibrationError("calibration markers project above the horizon")
    worst = calib.worst_check_mm
    if worst > MAX_CHECK_ERROR_MM:
        raise CalibrationError(
            f"контрольные точки вне допуска: худшая {worst:.1f} мм "
            f"при пределе {MAX_CHECK_ERROR_MM:.0f} мм; нужна повторная разведка")
    return calib
