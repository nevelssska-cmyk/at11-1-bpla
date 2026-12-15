"""Vision helpers for the printed 3x3 m field.

The printed field differs from the simulated cards: the markers are identical
black/white square fiducials, the plots are sage-green rectangles with plant
artwork, and the class is given by a mark placed on the plot: a 3 cm cube
(red = A, blue = B, green = U).

Everything here works on the 640x480 analysis frame, exactly like the rest of
``cv``.  Colours/thresholds are deliberately grouped at the top and can be
overridden from the field profile JSON.
"""
from __future__ import annotations

from dataclasses import asdict

import cv2
import numpy as np

from cv.detect import Detection
from shared.world import IMG_H, IMG_W

# --- fiducial square: white square with a 2x2 pattern (black cells TL and BR)
FIDUCIAL_MIN_AREA = 12          # px, one black cell
FIDUCIAL_MAX_AREA_FRAC = 0.05   # of the frame, one black cell
FIDUCIAL_DARK_V = 90
FIDUCIAL_MAX_SAT = 75           # black ink is neutral; printed leaves are green

# --- plot rectangles: light sage-green fill of the printed plots
PLOT_HUE = (24, 48)             # OpenCV hue (0..179), yellow-green
PLOT_SAT = (20, 120)
PLOT_VAL = (110, 230)
PLOT_MIN_AREA_FRAC = 0.004      # of the frame
PLOT_MAX_AREA_FRAC = 0.35

# --- class marks: 3 cm cubes placed on a plot.  A red, B blue, U green.
MARK_HUE_TOL = 12.0             # OpenCV units (deg/2)
MARK_MIN_SAT = 90
MARK_MIN_VAL = 60
MARK_MIN_AREA = 25
# A green cube sits on green plant artwork: the printed leaves span hue 45..70
# (OpenCV) but stay below saturation ~110 and value ~150, so only a saturated
# bright cube passes these stricter thresholds.
GREEN_HUE_RANGE = (35.0, 78.0)
GREEN_MIN_SAT = 150
GREEN_MIN_VAL = 130


def _quads(mask: np.ndarray, min_area: float, max_area: float) -> list[tuple[np.ndarray, float, np.ndarray]]:
    """Return (corners4x2, area, contour) for square-ish outer contours of ``mask``."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        area = float(cv2.contourArea(c))
        if area < min_area or area > max_area:
            continue
        hull = cv2.convexHull(c)
        peri = cv2.arcLength(hull, True)
        if peri <= 0:
            continue
        approx = cv2.approxPolyDP(hull, 0.06 * peri, True)
        if len(approx) != 4:
            continue
        pts = approx.reshape(4, 2).astype(np.float32)
        # squareness: all sides similar
        sides = [float(np.linalg.norm(pts[i] - pts[(i + 1) % 4])) for i in range(4)]
        if min(sides) <= 0 or max(sides) / min(sides) > 2.2:
            continue
        out.append((pts, area, c))
    return out


def _centre(pts: np.ndarray) -> tuple[float, float]:
    return float(pts[:, 0].mean()), float(pts[:, 1].mean())


def detect_fiducials(frame: np.ndarray) -> list[dict]:
    """Find the printed 2x2 black/white square fiducials.

    Each marker is a white square with two dark cells in the top-left and
    bottom-right quarters.  The two cells touch at a corner, so in the image
    they form one dark blob: a square bounding box filled to about a half.
    That signature (square bbox + half fill) is what the detector looks for;
    the marker centre is the blob centroid and the marker side is the bbox
    side divided by 0.8 (cells span 10%..90% of the marker).
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dark = (gray < FIDUCIAL_DARK_V).astype(np.uint8) * 255
    h, w = gray.shape[:2]
    max_area = FIDUCIAL_MAX_AREA_FRAC * (w * h) * 2.0
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    markers: list[dict] = []
    for c in contours:
        area = float(cv2.contourArea(c))
        if area < FIDUCIAL_MIN_AREA:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if bw < 4 or bh < 4 or bw * bh > max_area:
            continue
        aspect = bw / float(bh)
        if not 0.72 <= aspect <= 1.40:
            continue
        fill = area / float(bw * bh)
        if not 0.36 <= fill <= 0.66:
            continue
        # the two dark cells sit on the anti-diagonal; check the two diagonal
        # quadrants carry most of the ink and the other two are nearly empty
        sub = dark[y:y + bh, x:x + bw] > 0
        m00 = cv2.moments(c)
        if m00["m00"] <= 0:
            continue
        # contour coordinates are already in image pixels
        u = m00["m10"] / m00["m00"]
        v = m00["m01"] / m00["m00"]
        hb, wb = bh // 2, bw // 2
        if hb < 2 or wb < 2:
            continue
        tl = sub[:hb, :wb].mean()
        br = sub[hb:, wb:].mean()
        tr = sub[:hb, wb:].mean()
        bl = sub[hb:, :wb].mean()
        if min(tl, br) < 0.55 or max(tr, bl) > 0.35:
            continue
        size_px = max(bw, bh) / 0.8
        markers.append({"u": float(u), "v": float(v),
                        "cell_px": 0.4 * size_px, "size_px": float(size_px),
                        "bbox": [int(x), int(y), int(bw), int(bh)]})
    # de-duplicate (a nested contour could repeat a marker)
    unique: list[dict] = []
    for m in sorted(markers, key=lambda m: -m["size_px"]):
        if all((m["u"] - o["u"]) ** 2 + (m["v"] - o["v"]) ** 2
               > (0.4 * o["size_px"]) ** 2 for o in unique):
            unique.append(m)
    return unique


def measure_marker_centre(frame: np.ndarray, quad, *,
                           dark_v: int = FIDUCIAL_DARK_V,
                           max_sat: int = FIDUCIAL_MAX_SAT):
    """Centroid of the dark 2x2 cells inside a predicted marker quad.

    The two black cells are symmetric about the marker centre, so their
    centroid is the marker centre: no pattern recognition is needed and the
    estimate survives the strong perspective foreshortening of the tilted
    camera.  Returns ``(u, v)`` or ``None`` when the quad is not dark enough.
    """
    pts = np.asarray(quad, dtype=np.float32).reshape(-1, 2)
    if len(pts) < 3:
        return None
    h, w = frame.shape[:2]
    x0 = int(max(0, np.floor(pts[:, 0].min()) - 1))
    y0 = int(max(0, np.floor(pts[:, 1].min()) - 1))
    x1 = int(min(w, np.ceil(pts[:, 0].max()) + 1))
    y1 = int(min(h, np.ceil(pts[:, 1].max()) + 1))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    roi = frame[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 1]
    dark = ((gray < dark_v) & (sat < max_sat)).astype(np.uint8)
    poly = (pts - np.array([x0, y0], np.float32)).round().astype(np.int32)
    inside = np.zeros(dark.shape, np.uint8)
    cv2.fillPoly(inside, [poly], 1)
    dark &= inside
    ys, xs = np.nonzero(dark)
    marker_area = float(cv2.contourArea(pts))
    if len(xs) < 4 or (marker_area > 0 and len(xs) < 0.08 * marker_area):
        return None
    return x0 + float(xs.mean()), y0 + float(ys.mean())


def detect_plot_rects(frame: np.ndarray, *, hue: tuple[int, int] = PLOT_HUE,
                      sat: tuple[int, int] = PLOT_SAT, val: tuple[int, int] = PLOT_VAL
                      ) -> list[dict]:
    """Find the sage-green plot rectangles; return centre and corner points."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (int(hue[0]), int(sat[0]), int(val[0])),
                       (int(hue[1]), int(sat[1]), int(val[1])))
    k = max(3, int(round(min(frame.shape[:2]) / 90)))
    kernel = np.ones((k, k), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    h, w = frame.shape[:2]
    min_area = PLOT_MIN_AREA_FRAC * w * h
    max_area = PLOT_MAX_AREA_FRAC * w * h
    quads = _quads(mask, min_area, max_area)
    out = []
    for pts, area, _c in quads:
        u, v = _centre(pts)
        if not (2 <= u < w - 2 and 2 <= v < h - 2):
            continue
        out.append({"u": u, "v": v, "area": area, "quad": pts})
    return out


def _hsv_distance_mask(hsv: np.ndarray, rgb: tuple[int, int, int],
                       grey: bool = False) -> np.ndarray:
    import colorsys

    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    r, g, b = (c / 255.0 for c in rgb)
    hh, ss, vv = colorsys.rgb_to_hsv(r, g, b)
    if ss < 0.25:
        # neutral mark (grey): low saturation, middle value
        return ((s < 45) & (v > 90) & (v < 230)).astype(np.uint8)
    hue = hh * 180.0
    tol = MARK_HUE_TOL
    lo, hi = hue - tol, hue + tol
    s_min, v_min = MARK_MIN_SAT, MARK_MIN_VAL
    if GREEN_HUE_RANGE[0] <= hue <= GREEN_HUE_RANGE[1]:
        s_min, v_min = GREEN_MIN_SAT, GREEN_MIN_VAL
    if lo < 0:
        m = (cv2.inRange(hsv, (0, s_min, v_min), (int(hi), 255, 255))
             | cv2.inRange(hsv, (int(180 + lo), s_min, v_min), (179, 255, 255)))
    elif hi > 179:
        m = (cv2.inRange(hsv, (int(lo), s_min, v_min), (179, 255, 255))
             | cv2.inRange(hsv, (0, s_min, v_min), (int(hi - 180), 255, 255)))
    else:
        m = cv2.inRange(hsv, (int(lo), s_min, v_min), (int(hi), 255, 255))
    return (m > 0).astype(np.uint8)


def classify_mark(frame: np.ndarray, rect: dict,
                  mark_classes: dict[str, tuple[int, int, int]]) -> tuple[str | None, float, dict]:
    """Read the class mark inside a plot rectangle.

    The mark is any compact blob of a class colour inside the inner 86% of the
    plot rectangle; the plant artwork (greens and yellow flowers) is ignored by
    the hue windows and by the area/aspect filter.
    """
    pts = rect["quad"]
    x0, y0 = pts[:, 0].min(), pts[:, 1].min()
    x1, y1 = pts[:, 0].max(), pts[:, 1].max()
    mx, my = (x1 - x0) * 0.07, (y1 - y0) * 0.07
    xa, xb = int(max(0, np.floor(x0 + mx))), int(min(frame.shape[1], np.ceil(x1 - mx)))
    ya, yb = int(max(0, np.floor(y0 + my))), int(min(frame.shape[0], np.ceil(y1 - my)))
    if xb - xa < 6 or yb - ya < 6:
        return None, 0.0, {}
    roi = frame[ya:yb, xa:xb]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    best: tuple[float, str] | None = None
    details: dict = {}
    for klass, rgb in mark_classes.items():
        mask = _hsv_distance_mask(hsv, tuple(int(c) for c in rgb))
        n, _lab, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < MARK_MIN_AREA:
                continue
            ww, hh = int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
            if ww <= 0 or hh <= 0 or not (0.2 <= ww / hh <= 5.0):
                continue
            frac = area / float(roi.shape[0] * roi.shape[1])
            if frac > 0.5:
                continue        # a whole coloured field, not a mark
            details[klass] = round(frac, 4)
            if best is None or frac > best[0]:
                best = (frac, klass)
    if best is None:
        return None, 0.0, details
    return best[1], float(best[0]), details


def detect_printed_plots(frame: np.ndarray, frame_id: str = "",
                         mark_classes: dict[str, tuple[int, int, int]] | None = None
                         ) -> list[Detection]:
    """Find plotted rectangles and their class marks in one analysis frame."""
    from shared.profile import DEFAULT_MARK_CLASSES

    marks = dict(mark_classes or DEFAULT_MARK_CLASSES)
    out: list[Detection] = []
    for rect in detect_plot_rects(frame):
        klass, score, details = classify_mark(frame, rect, marks)
        if klass is None:
            continue
        out.append(Detection(klass=klass, u=float(rect["u"]), v=float(rect["v"]),
                             score=float(score), color_fraction=float(score),
                             shape_score=1.0, frame_id=frame_id,
                             details={"source": "printed_plot",
                                      "quad_px": rect["quad"].round(2).tolist(),
                                      "marks": details}))
    out.sort(key=lambda d: d.score, reverse=True)
    unique: list[Detection] = []
    for d in out:
        if all((d.u - o.u) ** 2 + (d.v - o.v) ** 2 > 18 ** 2 for o in unique):
            unique.append(d)
    return unique


__all__ = ["detect_fiducials", "measure_marker_centre", "detect_plot_rects",
           "classify_mark", "detect_printed_plots"]
