"""Vision helpers for the printed 3x3 m field.

The printed field differs from the simulated cards: the markers are identical
black/white square fiducials, the plots are sage-green rectangles with plant
artwork, and the class is the printed pattern on the plot itself: yellow
dots (flowers) = A, plain green = B.  No physical class cubes are used.

Everything here works on the 640x480 analysis frame, exactly like the rest of
``cv``.  Colours/thresholds are deliberately grouped at the top and can be
overridden from the field profile JSON.
"""
from __future__ import annotations

from dataclasses import asdict
from math import hypot as math_hypot, sqrt as math_sqrt

import cv2
import numpy as np

from cv.detect import Detection
from shared.world import IMG_H, IMG_W

# --- fiducial square: white square with a 2x2 pattern (black cells TL and BR)
FIDUCIAL_MIN_AREA = 12          # px, one black cell
FIDUCIAL_MAX_AREA_FRAC = 0.05   # of the frame, one black cell
FIDUCIAL_DARK_V = 155           # legacy upper bound; the frame threshold is adaptive
FIDUCIAL_MAX_SAT = 255          # ink is bluish and can be saturated under LED light
FIDUCIAL_MAX_EXG = 30           # green foliage has strong excess-green; ink does not
FIDUCIAL_OTSU_SCALE = 0.90      # dark ink threshold relative to frame Otsu
FIDUCIAL_DARK_MIN = 75
FIDUCIAL_DARK_MAX = 112


def _dark_threshold(gray: np.ndarray) -> float:
    """Adaptive dark-ink threshold for one frame.

    The printed field is shot under very different exposures: the calibration
    hover frame is dim (paper ~120, ink ~25) while the scan frames are bright
    (paper ~160+).  A fixed threshold either misses the dim ink or merges the
    dark plots/paper into one blob.  Otsu scaled down lands between ink and
    paper on both; the clamp keeps very dark frames from thresholding noise.
    """
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(min(FIDUCIAL_DARK_MAX,
                     max(FIDUCIAL_DARK_MIN, float(otsu) * FIDUCIAL_OTSU_SCALE)))


def _dark_bool(frame: np.ndarray, gray: np.ndarray, threshold: float) -> np.ndarray:
    """Black ink mask: dark and not green.

    HSV saturation is not usable here: the bluish-black ink under the field
    LED has saturation 150..190, above the old 115 cut, while the beige paper
    is only 50..90.  The excess-green term separates dark green plant artwork
    from ink.
    """
    b, g, r = [c.astype(np.int16) for c in cv2.split(frame)]
    exg = 2 * g - r - b
    return (gray < threshold) & (exg < FIDUCIAL_MAX_EXG)

# --- plot rectangles: light sage-green fill of the printed plots.
# Real white balance shifts the fill hue from ~40 to ~90 and lowers saturation;
# paper stays below saturation 20 with excess-green < 15.
PLOT_HUE = (24, 115)            # OpenCV hue (0..179), yellow-green to blue-green
PLOT_SAT = (20, 165)
PLOT_VAL = (70, 240)
PLOT_EXG_MIN = 16               # 2*G - R - B: separates plots from beige paper
PLOT_MIN_AREA_FRAC = 0.004      # of the frame
PLOT_MAX_AREA_FRAC = 0.35

# --- class patterns of the printed plots: A has yellow dots (flowers),
# B is plain green.  On real footage the light shifts the hue/saturation a
# lot, so the yellow layer uses a broad low-saturation threshold; the
# pipeline additionally resolves each detected rectangle against the known
# fixed plot layout (profile.plot_classes), including the operator's choice
# of R2C3 as B.
YELLOW_HUE = (15, 45)
YELLOW_MIN_SAT = 75
YELLOW_MIN_VAL = 130
YELLOW_DOT_FRAC = 0.004     # fraction of the plot area covered by yellow dots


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
        if min(sides) <= 0 or max(sides) / min(sides) > 3.2:
            continue
        out.append((pts, area, c))
    return out


def _centre(pts: np.ndarray) -> tuple[float, float]:
    return float(pts[:, 0].mean()), float(pts[:, 1].mean())


def detect_fiducials(frame: np.ndarray) -> list[dict]:
    """Find the printed 2x2 black/white square fiducials.

    A marker is a white square with two dark cells in opposite corners
    (top-left and bottom-right on the sheet).  Depending on blur, sharpness
    and subpixel alignment the cells are either one merged dark component or
    two separate dark squares.  The detector handles both:

    * a merged component with a diagonal ink pattern and a bright surround;
    * a pair of compact dark cells of similar size on a diagonal, with the
      other two cells of the marker bright.

    The returned centre is the marker centre (centroid of the two symmetric
    dark cells) and ``size_px`` is the marker side.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    threshold = _dark_threshold(gray)
    dark_bool = _dark_bool(frame, gray, threshold)
    dark = dark_bool.astype(np.uint8)
    h, w = gray.shape[:2]
    max_area = min(0.03 * w * h, FIDUCIAL_MAX_AREA_FRAC * (w * h) * 2.0)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(dark, 8)
    markers: list[dict] = []
    cells: list[dict] = []
    bright_v = threshold + 20.0

    def bright_fraction(x0: int, y0: int, x1: int, y1: int) -> float:
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        if x1 <= x0 or y1 <= y0:
            return 0.0
        return float((gray[y0:y1, x0:x1] > bright_v).mean())

    # ---- merged dark blob (the two cells touch at a corner) -------------
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if area < FIDUCIAL_MIN_AREA or area > max_area:
            continue
        if bw < 4 or bh < 4 or max(bw, bh) > 0.35 * max(w, h):
            continue
        aspect = bw / float(bh)
        fill = area / float(bw * bh)
        if not (0.45 <= aspect <= 2.8 and 0.22 <= fill <= 0.75):
            continue
        hb, wb = bh // 2, bw // 2
        if hb < 2 or wb < 2:
            continue
        sub = (labels[y:y + bh, x:x + bw] == i)
        tl = float(sub[:hb, :wb].mean())
        br = float(sub[hb:, wb:].mean())
        tr = float(sub[:hb, wb:].mean())
        bl = float(sub[hb:, :wb].mean())
        diag1 = min(tl, br) >= 0.40 and max(tr, bl) <= 0.35
        diag2 = min(tr, bl) >= 0.40 and max(tl, br) <= 0.35
        if not (diag1 or diag2):
            continue
        if bright_fraction(x - max(2, bw // 5), y - max(2, bh // 5),
                           x + bw + max(2, bw // 5),
                           y + bh + max(2, bh // 5)) < 0.25:
            continue
        u, v = float(cents[i][0]), float(cents[i][1])
        size_px = math_sqrt(max(1.0, area / 0.32))
        markers.append({"u": u, "v": v,
                        "cell_px": 0.4 * size_px, "size_px": float(size_px),
                        "bbox": [x, y, bw, bh], "kind": "merged"})
        # keep as possible individual cell too (for split-pair matches)
        fill_cell = fill
        if fill_cell >= 0.45:
            cells.append({"u": u, "v": v, "area": float(area),
                          "w": bw, "h": bh, "size": math_sqrt(float(area))})

    # ---- individual compact dark cells ----------------------------------
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if area < FIDUCIAL_MIN_AREA or area > max_area / 2:
            continue
        if bw < 3 or bh < 3:
            continue
        aspect = bw / float(bh)
        if not 0.30 <= aspect <= 3.2:
            continue
        fill = area / float(bw * bh)
        if fill < 0.45 or fill > 1.0:
            continue
        cell_size = math_sqrt(float(area))
        if cell_size < 3.0 or cell_size > 0.18 * max(w, h):
            continue
        cells.append({"u": float(cents[i][0]), "v": float(cents[i][1]),
                      "area": float(area), "w": bw, "h": bh,
                      "size": cell_size})

    # ---- pair of separate cells on a diagonal ---------------------------
    for i in range(len(cells)):
        a = cells[i]
        for j in range(i + 1, len(cells)):
            b = cells[j]
            if not (0.35 <= a["area"] / max(1.0, b["area"]) <= 2.8):
                continue
            dx, dy = b["u"] - a["u"], b["v"] - a["v"]
            dist = math_hypot(dx, dy)
            avg_size = 0.5 * (a["size"] + b["size"])
            if not (0.75 * avg_size <= dist <= 2.8 * avg_size):
                continue
            cu, cv = 0.5 * (a["u"] + b["u"]), 0.5 * (a["v"] + b["v"])
            size_px = dist / 0.566
            if size_px < 7.0:
                continue
            # The other two corners of the white square must be bright.
            # For an axis-aligned marker under anisotropic perspective the
            # white-cell diagonal is (dx, -dy) from the dark diagonal.
            candidates = [
                ((cu + dx / 2.0, cv - dy / 2.0),
                 (cu - dx / 2.0, cv + dy / 2.0)),
                ((cu + dy / 2.0, cv - dx / 2.0),
                 (cu - dy / 2.0, cv + dx / 2.0)),
            ]
            white_ok = False
            for (u1, v1), (u2, v2) in candidates:
                pts = []
                ok = True
                for uu, vv in ((u1, v1), (u2, v2)):
                    iu, iv = int(round(uu)), int(round(vv))
                    if not (1 <= iu < w - 1 and 1 <= iv < h - 1):
                        ok = False
                        break
                    pts.append(float(gray[iv - 1:iv + 2, iu - 1:iu + 2].mean()))
                if ok and min(pts) > bright_v:
                    white_ok = True
                    break
            if not white_ok:
                continue
            # surrounding paper must be bright, not another dark structure
            if bright_fraction(int(cu - size_px * 0.8), int(cv - size_px * 0.8),
                               int(cu + size_px * 0.8),
                               int(cv + size_px * 0.8)) < 0.35:
                continue
            x0 = min(int(a["u"]), int(b["u"]))
            y0 = min(int(a["v"]), int(b["v"]))
            x1 = max(int(a["u"]), int(b["u"]))
            y1 = max(int(a["v"]), int(b["v"]))
            markers.append({"u": cu, "v": cv,
                            "cell_px": 0.4 * size_px, "size_px": float(size_px),
                            "bbox": [x0, y0, max(1, x1 - x0), max(1, y1 - y0)],
                            "kind": "split"})

    # de-duplicate (a nested contour or a split/merged duplicate)
    unique: list[dict] = []
    for m in sorted(markers, key=lambda m: -m["size_px"]):
        if all((m["u"] - o["u"]) ** 2 + (m["v"] - o["v"]) ** 2
               > (0.45 * max(o["size_px"], m["size_px"])) ** 2 for o in unique):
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
    threshold = min(float(dark_v), _dark_threshold(gray))
    dark = _dark_bool(roi, gray, threshold).astype(np.uint8)
    poly = (pts - np.array([x0, y0], np.float32)).round().astype(np.int32)
    inside = np.zeros(dark.shape, np.uint8)
    cv2.fillPoly(inside, [poly], 1)
    dark &= inside
    ys, xs = np.nonzero(dark)
    marker_area = float(cv2.contourArea(pts))
    if len(xs) < 4 or (marker_area > 0 and not (0.06 <= len(xs) / marker_area <= 0.68)):
        return None
    return x0 + float(xs.mean()), y0 + float(ys.mean())


def detect_plot_rects(frame: np.ndarray, *, hue: tuple[int, int] = PLOT_HUE,
                      sat: tuple[int, int] = PLOT_SAT, val: tuple[int, int] = PLOT_VAL
                      ) -> list[dict]:
    """Find the sage-green plot rectangles; return centre and corner points.

    Real footage under the field lights has a much wider hue range than the
    synthetic renderer; the excess-green term separates the plots from the
    beige sheet independently of white balance.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    b, g, r = cv2.split(frame.astype(np.int16))
    exg = 2 * g - r - b
    mask = cv2.inRange(hsv, (int(hue[0]), int(sat[0]), int(val[0])),
                       (int(hue[1]), int(sat[1]), int(val[1])))
    if PLOT_EXG_MIN > 0:
        mask = cv2.bitwise_and(mask, (exg >= PLOT_EXG_MIN).astype(np.uint8) * 255)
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


def classify_plot(frame: np.ndarray, rect: dict,
                  *, yellow_frac_min: float = YELLOW_DOT_FRAC
                  ) -> tuple[str, float, dict]:
    """Classify a printed plot from its dots: yellow -> A, plain green -> B."""
    pts = np.asarray(rect["quad"], dtype=np.float32).reshape(-1, 2)
    if len(pts) < 3:
        return "B", 0.0, {}
    centre = pts.mean(axis=0)
    inner = centre + (pts - centre) * 0.82
    x0 = int(max(0, np.floor(inner[:, 0].min())))
    x1 = int(min(frame.shape[1], np.ceil(inner[:, 0].max())))
    y0 = int(max(0, np.floor(inner[:, 1].min())))
    y1 = int(min(frame.shape[0], np.ceil(inner[:, 1].max())))
    if x1 - x0 < 6 or y1 - y0 < 6:
        return "B", 0.0, {}
    roi = frame[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv,
                       (YELLOW_HUE[0], YELLOW_MIN_SAT, YELLOW_MIN_VAL),
                       (YELLOW_HUE[1], 255, 255))
    poly = (inner - np.array([x0, y0], np.float32)).round().astype(np.int32)
    inside = np.zeros(mask.shape, np.uint8)
    cv2.fillPoly(inside, [poly], 1)
    area = int(inside.sum())
    if area <= 0:
        return "B", 0.0, {}
    yellow_frac = float((mask.astype(bool) & inside.astype(bool)).sum()) / float(area)
    klass = "A" if yellow_frac >= float(yellow_frac_min) else "B"
    return klass, float(yellow_frac), {"yellow_frac": round(float(yellow_frac), 4),
                                       "source": "plot_pattern"}


def detect_printed_plots(frame: np.ndarray, frame_id: str = "",
                         mark_classes: dict | None = None
                         ) -> list[Detection]:
    """Find printed plots and their class pattern (yellow dots = A, plain = B).

    ``mark_classes`` is accepted only for backwards compatibility with older
    callers; printed-field classes come from the plot pattern, never cubes.
    """
    out: list[Detection] = []
    for rect in detect_plot_rects(frame):
        klass, score, details = classify_plot(frame, rect)
        out.append(Detection(klass=klass, u=float(rect["u"]), v=float(rect["v"]),
                             score=float(score), color_fraction=float(score),
                             shape_score=1.0, frame_id=frame_id,
                             details={"source": "printed_plot",
                                      "quad_px": rect["quad"].round(2).tolist(),
                                      **details}))
    out.sort(key=lambda d: d.score, reverse=True)
    unique: list[Detection] = []
    for d in out:
        if all((d.u - o.u) ** 2 + (d.v - o.v) ** 2 > 18 ** 2 for o in unique):
            unique.append(d)
    return unique
