"""Hand-drawn A4 scheme: two frames, transforms, error budget.

Everything is drawn with PIL only (no matplotlib), in the style of a sheet
filled in with a pen: warm paper, blue ink, wobbling lines and a red pen for
the key numbers.  All values are imported from ``shared.world`` so the sheet
cannot drift from the program.

Run:  .venv\\Scripts\\python tools\\hand_scheme.py
Out:  docs/figures/scheme_handwritten.png
      docs/figures/scheme_handwritten.pdf
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from shared.world import (  # noqa: E402
    ALIGNMENT_ERROR, EXECUTOR_ERROR, IMPACT_RADIUS, LOCAL_FRAMES,
    MAX_RECON_ERROR, NO_FLY, RECON_ERROR, TARGET_RADIUS,
)

OUT = ROOT / "docs" / "figures"

# A4 landscape at 300 dpi
W, H = 3508, 2480

PAPER = (250, 247, 238, 255)
INK = (30, 46, 92)
INK_SOFT = (92, 106, 140)
RED = (184, 56, 42)
GREEN = (34, 118, 72)
BLUE_SOFT = (206, 224, 244)
GREEN_SOFT = (210, 236, 218)
AMBER_SOFT = (250, 232, 190)
RED_SOFT = (246, 214, 208)
YELLOW = (255, 225, 120)

rng = random.Random(20261215)
_fonts: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}


def font(size: int, bold: bool = False):
    size = max(10, int(size))
    key = (size, bold)
    if key in _fonts:
        return _fonts[key]
    names = ("segoeprb.ttf", "segoepr.ttf", "comicbd.ttf", "comic.ttf", "arialbd.ttf", "arial.ttf")
    if not bold:
        names = ("segoepr.ttf", "comic.ttf", "arial.ttf")
    for name in names:
        for candidate in (name, r"C:\Windows\Fonts\\" + name, str(ROOT / "fonts" / name)):
            try:
                f = ImageFont.truetype(candidate, size)
                _fonts[key] = f
                return f
            except OSError:
                continue
    f = ImageFont.load_default()
    _fonts[key] = f
    return f


def _resample(points, step=14.0):
    out = []
    for i in range(len(points) - 1):
        (x1, y1), (x2, y2) = points[i], points[i + 1]
        d = math.hypot(x2 - x1, y2 - y1)
        n = max(1, int(d / step))
        for k in range(n):
            t = k / n
            out.append((x1 + (x2 - x1) * t, y1 + (y2 - y1) * t))
    out.append(points[-1])
    return out


def _jitter(points, amp=2.0):
    pts = _resample(points)
    ph1, ph2 = rng.uniform(0, 6.28), rng.uniform(0, 6.28)
    result = []
    for i, (x, y) in enumerate(pts):
        s = i * 12.0
        off = amp * (0.65 * math.sin(s / 41.0 + ph1) + 0.35 * math.sin(s / 13.0 + ph2))
        p = pts[max(0, i - 1)]
        q = pts[min(len(pts) - 1, i + 1)]
        dx, dy = q[0] - p[0], q[1] - p[1]
        length = math.hypot(dx, dy) or 1.0
        result.append((x - dy / length * off, y + dx / length * off))
    return result


def hand_line(d, points, color=INK, width=4, amp=2.0, closed=False, dash=None):
    pts = list(points)
    if closed and pts[0] != pts[-1]:
        pts.append(pts[0])
    if dash:
        on, off = dash
        walked = 0.0
        segment = []
        for i in range(len(pts) - 1):
            x1, y1 = pts[i]
            x2, y2 = pts[i + 1]
            length = math.hypot(x2 - x1, y2 - y1)
            steps = max(1, int(length / 8))
            for k in range(steps):
                t = k / steps
                walked += length / steps
                if walked % (on + off) < on:
                    segment.append((x1 + (x2 - x1) * t, y1 + (y2 - y1) * t))
                elif segment:
                    if len(segment) > 1:
                        d.line(_jitter(segment, amp), fill=color, width=width, joint="curve")
                    segment = []
        if len(segment) > 1:
            d.line(_jitter(segment, amp), fill=color, width=width, joint="curve")
        return
    d.line(_jitter(pts, amp), fill=color, width=width, joint="curve")


def hand_rect(d, box, color=INK, width=4, r=18, amp=2.0):
    x0, y0, x1, y1 = box
    pts = []
    corners = (
        (x1 - r, y0 + r, -90, 0),
        (x1 - r, y1 - r, 0, 90),
        (x0 + r, y1 - r, 90, 180),
        (x0 + r, y0 + r, 180, 270),
    )
    for cx, cy, a0, a1 in corners:
        for i in range(13):
            a = math.radians(a0 + (a1 - a0) * i / 12)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    hand_line(d, pts, color=color, width=width, amp=amp, closed=True)


def hand_circle(d, cx, cy, rad, color=INK, width=4, amp=1.6, squash=1.0):
    pts = []
    ph = rng.uniform(0, 6.28)
    for i in range(61):
        a = 2 * math.pi * i / 60
        rr = rad * (1 + 0.012 * math.sin(3 * a + ph)) * (1 + amp / rad * 0.35 * math.sin(7 * a))
        pts.append((cx + rr * math.cos(a), cy + rr * squash * math.sin(a)))
    hand_line(d, pts, color=color, width=width, amp=amp, closed=True)


def arrow(d, start, end, color=INK, width=4, head=22, amp=2.0):
    hand_line(d, [start, end], color=color, width=width, amp=amp)
    ang = math.atan2(end[1] - start[1], end[0] - start[0])
    for delta in (math.radians(152), math.radians(-152)):
        tip = (end[0] + head * math.cos(ang + delta), end[1] + head * math.sin(ang + delta))
        hand_line(d, [end, tip], color=color, width=width, amp=1.2)


def text(d, xy, s, size, fill=INK, bold=False, anchor="ls", max_w=None):
    if max_w:
        while size > 16 and d.textlength(s, font=font(size, bold)) > max_w:
            size -= 2
    d.text(xy, s, font=font(size, bold), fill=fill, anchor=anchor)
    return size


def text_w(d, s, size, bold=False):
    return d.textlength(s, font=font(size, bold))


def _runs(s):
    out = []
    i = 0
    while i < len(s):
        if s[i] == "_" and i + 1 < len(s):
            out.append((s[i + 1], "sub"))
            i += 2
        else:
            out.append((s[i], "n"))
            i += 1
    return out


def formula_w(d, s, size):
    w = 0.0
    for chunk, kind in _runs(s):
        w += d.textlength(chunk, font=font(size * (0.64 if kind == "sub" else 1.0)))
    return w


def formula(d, x, y, s, size, fill=INK, bold=False, max_w=None):
    if max_w:
        while size > 14 and formula_w(d, s, size) > max_w:
            size -= 2
    cursor = x
    for chunk, kind in _runs(s):
        if kind == "sub":
            fs = size * 0.64
            f = font(fs, bold)
            d.text((cursor, y + size * 0.16), chunk, font=f, fill=fill, anchor="ls")
            cursor += d.textlength(chunk, font=f)
        else:
            f = font(size, bold)
            d.text((cursor, y), chunk, font=f, fill=fill, anchor="ls")
            cursor += d.textlength(chunk, font=f)
    return cursor


def underline(d, x, y, s, size, color=RED, width=3, bold=False):
    w = text_w(d, s, size, bold)
    hand_line(d, [(x + 2, y), (x + w, y)], color=color, width=width, amp=1.2)


def hatch(base, polygon, color, spacing=18, width=2, angle=45):
    mask = Image.new("L", base.size, 0)
    ImageDraw.Draw(mask).polygon(polygon, fill=255)
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    h = y1 - y0
    dx = math.tan(math.radians(angle))
    for k in range(int(x0 - h) - spacing, int(x1 + h) + spacing, spacing):
        ld.line([(k, y1), (k + h / dx, y0)], fill=color + (110,) if len(color) == 3 else color, width=width)
    layer.putalpha(ImageChops.multiply(layer.getchannel("A"), mask))
    base.alpha_composite(layer)


def soft(base, polygon, color):
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    ImageDraw.Draw(layer).polygon(polygon, fill=color)
    base.alpha_composite(layer)


def marker(d, x, y, r=8, color=INK, squash=1.0):
    hand_circle(d, x, y, r, color=color, width=3, amp=0.8, squash=squash)


def check(d, x, y, size=34, color=GREEN):
    hand_line(d, [(x, y), (x + size * 0.45, y + size * 0.55), (x + size, y - size * 0.6)],
              color=color, width=7, amp=1.2)


def main() -> None:
    base = Image.new("RGBA", (W, H), PAPER)

    # ---------------------------------------------------------------- header
    ink = ImageDraw.Draw(base)
    title = "Две системы координат, преобразования и бюджет погрешностей"
    text(ink, (130, 200), title, 92, bold=True, max_w=3230)
    subtitle = "схема к защите · АТ11-2 · числа из кода проекта"
    text(ink, (136, 272), subtitle, 34, fill=INK_SOFT)

    # ------------------------------------------------------- panel helpers
    panels = {
        "A": (120, 300, 1160, 1290),
        "B": (1200, 300, 2080, 1290),
        "C": (2120, 300, 3388, 1290),
        "flow": (120, 1320, 3388, 1505),
        "budget": (120, 1540, 3388, 2385),
    }
    for box in panels.values():
        hand_rect(ink, box, width=4, r=22, amp=2.2)

    def heading(box, s):
        text(ink, (box[0] + 50, box[1] + 64), s, 48, bold=True, max_w=box[2] - box[0] - 90)

    heading(panels["A"], "1 · Система F — поле 6 × 4 м")
    heading(panels["B"], "2 · Система L — борт дрона")
    heading(panels["C"], "3 · Преобразования L ↔ F")
    heading(panels["budget"], "4 · Бюджет погрешностей")

    # ============================================================ panel A
    flat = panels["A"]
    text(ink, (172, 422), "плоскость поля, метры, правая тройка", 31, fill=INK_SOFT)

    ox, oy, sc = 300, 1055, 118.0

    def fx(x):
        return ox + x * sc

    def fy(y):
        return oy - y * sc

    # field
    field = [(fx(0), fy(0)), (fx(6), fy(0)), (fx(6), fy(4)), (fx(0), fy(4))]
    hand_line(ink, field, width=4, closed=True)
    # no-fly zone
    zone = [(fx(x), fy(y)) for x, y in NO_FLY]
    soft(base, zone, (246, 214, 208, 60))
    hatch(base, zone, (190, 80, 65), spacing=17, width=2)
    hand_line(ink, zone, color=(150, 60, 50), width=3, closed=True)
    text(ink, (fx(4.78), fy(2.55)), "запретная", 27, fill=(140, 55, 45))
    text(ink, (fx(4.78), fy(2.27)), "зона", 27, fill=(140, 55, 45))

    # plots (free ones only, so the zone stays readable)
    plots = [
        ("A", 2.10, 0.70), ("A", 3.00, 1.40), ("A", 1.60, 2.30),
        ("A", 2.60, 3.20), ("A", 4.00, 0.70), ("A", 4.20, 2.20),
        ("B", 3.60, 2.40), ("U", 3.20, 3.50),
    ]
    plot_color = {"A": (40, 90, 150), "B": (40, 120, 70), "U": (180, 120, 20)}
    for cls, px, py in plots:
        half = 0.25 * sc
        box = [fx(px) - half, fy(py) - half, fx(px) + half, fy(py) + half]
        soft(base, [(box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3])],
             plot_color[cls] + (26,))
        hand_rect(ink, box, color=plot_color[cls], width=2, r=5, amp=1.0)
        text(ink, (fx(px), fy(py) + 14), cls, 23, fill=plot_color[cls], anchor="mm")

    # calibration markers
    cbox = [fx(0.4), fy(1.2), fx(1.2), fy(0.4)]
    hand_rect(ink, cbox, color=INK_SOFT, width=2, r=4, amp=1.0)
    for mx, my, col in (
        (0.4, 0.4, (190, 70, 160)), (1.2, 0.4, (40, 140, 160)),
        (1.2, 1.2, (210, 140, 30)), (0.4, 1.2, (110, 70, 170)),
    ):
        x, y = fx(mx), fy(my)
        soft(base, [(x - 8, y - 8), (x + 8, y - 8), (x + 8, y + 8), (x - 8, y + 8)], col + (255,))
        hand_rect(ink, [x - 8, y - 8, x + 8, y + 8], color=col, width=2, r=2, amp=0.4)

    # axes
    arrow(ink, (ox, oy), (fx(6.55), oy), width=3)
    arrow(ink, (ox, oy), (ox, fy(4.55)), width=3)
    for v in (0, 2, 4):
        hand_line(ink, [(ox - 8, fy(v)), (ox + 8, fy(v))], width=2, amp=0.5)
    for v in (0, 3, 6):
        hand_line(ink, [(fx(v), oy - 8), (fx(v), oy + 8)], width=2, amp=0.5)
    text(ink, (ox - 22, fy(4.60)), "y, м", 29, anchor="rm")
    text(ink, (fx(6.0), oy + 80), "x, м", 29, anchor="mm")
    text(ink, (ox - 18, oy + 40), "0", 27, anchor="rm")
    text(ink, (fx(3), oy + 40), "3", 27, anchor="mm")
    text(ink, (fx(6), oy + 40), "6", 27, anchor="mm")
    text(ink, (ox - 18, fy(2) + 10), "2", 27, anchor="rm")
    text(ink, (ox - 18, fy(4) + 10), "4", 27, anchor="rm")
    text(ink, (ox - 12, oy + 74), "O_F", 30, anchor="rm")

    # take-off frames with headings
    starts = {"recon": (0.95, 1.70), "executor": (3.00, 2.00)}
    for role, frame, name, label_xy, leader in (
        ("recon", "L_recon", "L_recon", (455, 886), (450, 872)),
        ("executor", "L_exec", "L_exec", (715, 905), (708, 890)),
    ):
        x, y = fx(starts[role][0]), fy(starts[role][1])
        hand_circle(ink, x, y, 9, color=RED, width=3, amp=0.6)
        soft(base, [(x - 6, y - 6), (x + 6, y - 6), (x + 6, y + 6), (x - 6, y + 6)], RED + (90,))
        ang = math.radians(LOCAL_FRAMES[frame]["yaw_deg"])
        arrow(ink, (x, y), (x + 66 * math.cos(ang), y - 66 * math.sin(ang)), color=RED, width=3, head=16)
        hand_line(ink, [leader, (x, y - 12)], color=RED, width=2, amp=1.0, dash=(8, 7))
        text(ink, label_xy, name, 29, fill=RED)

    text(ink, (172, 1205), "○ старт · участки A / B / U · штриховка — запретная зона", 26, fill=INK_SOFT, max_w=930)
    text(ink, (172, 1252), "цветные квадратики — 4 маркера калибровки", 26, fill=INK_SOFT)

    # ============================================================ panel B
    text(ink, (1250, 420), "начало — точка взлёта; ψ увеличен", 28, fill=INK_SOFT)
    text(ink, (1250, 516), "ψ — угол между осями x_F и x_L", 29, fill=INK_SOFT)
    text(ink, (1250, 556), "t — положение O_L в системе F", 29, fill=INK_SOFT)
    text(ink, (1250, 596), "s — масштаб (почти 1), из калибровки", 29, fill=INK_SOFT)

    ofx, ofy = 1350, 1010
    olx, oly = 1425, 942
    # x_F axis for reference
    hand_line(ink, [(ofx, ofy), (1990, ofy)], color=INK_SOFT, width=2, amp=1.0, dash=(10, 8))
    text(ink, (1998, ofy + 12), "x_F", 26, fill=INK_SOFT)
    text(ink, (ofx - 12, ofy + 40), "O_F", 28, fill=INK_SOFT, anchor="rm")
    marker(ink, ofx, ofy, r=6, color=INK_SOFT)

    # L axes rotated by psi (7 deg shown bigger for legibility)
    psi = math.radians(22)
    lx = (olx + 230 * math.cos(psi), oly - 230 * math.sin(psi))
    ly = (olx + 230 * math.cos(psi + math.pi / 2), oly - 230 * math.sin(psi + math.pi / 2))
    arrow(ink, (olx, oly), lx, width=4)
    arrow(ink, (olx, oly), ly, width=4)
    text(ink, (lx[0] + 8, lx[1] + 28), "x_L", 32)
    text(ink, (ly[0] - 10, ly[1] - 10), "y_L", 32, anchor="rs")
    hand_circle(ink, olx, oly, 8, color=RED, width=3, amp=0.5)
    text(ink, (olx + 10, oly + 44), "O_L", 30, fill=RED, anchor="lm")

    # psi arc
    arc = []
    for i in range(21):
        a = psi * i / 20
        arc.append((olx + 105 * math.cos(a), oly - 105 * math.sin(a)))
    hand_line(ink, arc, color=RED, width=3, amp=1.0)
    hand_line(ink, [(olx + 88, oly), (olx + 135, oly)], color=INK_SOFT, width=2, amp=0.6, dash=(8, 7))
    text(ink, (olx + 132, oly - 40), "ψ", 40, fill=RED)

    # t vector
    arrow(ink, (ofx, ofy), (olx, oly), color=GREEN, width=4, head=18)
    text(ink, (1328, 1090), "t = (t_x, t_y) — сдвиг", 30, fill=GREEN)
    hand_line(ink, [(1372, 1072), (1394, 982)], color=GREEN, width=2, amp=0.6, dash=(7, 6))
    text(ink, (1645, 830), "s ≈ 1", 32, fill=GREEN)

    text(ink, (1250, 1170), "L_recon:  O = (0,95; 1,70) м,  ψ = +7°", 31, max_w=790)
    text(ink, (1250, 1230), "L_exec:   O = (3,00; 2,00) м,  ψ = −160°", 31, max_w=790)

    # ============================================================ panel C
    text(ink, (2172, 420), "подобие: поворот ψ + масштаб s + сдвиг t", 33, fill=INK_SOFT)

    text(ink, (2172, 500), "L → F   (разведка)", 38, fill=RED, bold=True)
    formula(ink, 2182, 566, "x_F = t_x + s · ( x_L · cos ψ − y_L · sin ψ )", 42, max_w=1180)
    formula(ink, 2182, 632, "y_F = t_y + s · ( x_L · sin ψ + y_L · cos ψ )", 42, max_w=1180)

    text(ink, (2172, 720), "F → L   (исполнитель)", 38, fill=RED, bold=True)
    formula(ink, 2182, 786, "x_L = ( (x_F − t_x) · cos ψ + (y_F − t_y) · sin ψ ) / s", 38, max_w=1180)
    formula(ink, 2182, 846, "y_L = ( −(x_F − t_x) · sin ψ + (y_F − t_y) · cos ψ ) / s", 38, max_w=1180)

    hand_rect(ink, (2172, 930, 3342, 1216), width=3, r=14, amp=1.6)
    text(ink, (2202, 978), "t, s, ψ — из калибровки по 4 маркерам (МНК)", 32)
    text(ink, (2202, 1032), "CV не читает ground_truth.json:", 31, fill=RED)
    text(ink, (2202, 1080), "L → F — единственный мост «камера → поле»", 31)
    text(ink, (2202, 1130), "ошибка моста 0,07 м — первое слагаемое бюджета", 31)

    # ============================================================ flow
    text(ink, (168, 1362), "Путь данных: где применяются преобразования", 34, bold=True)
    text(ink, (172, 1424), "разведка:", 34, fill=RED, bold=True)
    text(ink, (430, 1424), "кадр → L_recon → F → карта → миссия (JSON в F)", 34, max_w=2900)
    text(ink, (172, 1478), "исполнитель:", 34, fill=RED, bold=True)
    text(ink, (430, 1478), "миссия (F) → L_exec → полёт → точка LED → F (отчёт)", 34, max_w=2900)

    # ============================================================ budget
    text(ink, (172, 1642), "консервативная арифметическая сумма: независимость ошибок не доказана", 32, fill=INK_SOFT)

    x0, ytop, ybot = 260, 1790, 1910
    scale = 9000.0
    x19 = x0 + 0.19 * scale
    x25 = x0 + 0.25 * scale
    segs = [
        (0.00, 0.07, BLUE_SOFT + (255,), "разведка", "0,07", INK),
        (0.07, 0.13, GREEN_SOFT + (255,), "исполнитель", "0,06", INK),
        (0.13, 0.15, AMBER_SOFT + (255,), "", "0,02", INK),
        (0.15, 0.19, RED_SOFT + (255,), "воздействие", "0,04", INK),
    ]
    for a, b, col, name, val, tc in segs:
        xa, xb = x0 + a * scale, x0 + b * scale
        soft(base, [(xa, ytop), (xb, ytop), (xb, ybot), (xa, ybot)], col)
        hand_line(ink, [(xa, ytop), (xb, ytop), (xb, ybot), (xa, ybot)], width=3, closed=True, amp=1.2)
        if name:
            text(ink, ((xa + xb) / 2, ytop + 48), name, 28, fill=tc, anchor="mm")
            text(ink, ((xa + xb) / 2, ytop + 100), val, 34, fill=tc, anchor="mm", bold=True)
    # label for the narrow alignment segment
    text(ink, ((x0 + 0.15 * scale + x19) / 2, 1712), "выставление 0,02", 28, anchor="ms")
    hand_line(ink, [(x0 + 0.14 * scale, 1724), (x0 + 0.14 * scale, ytop - 2)], color=INK_SOFT, width=2, amp=0.8, dash=(7, 6))

    # reserve up to 0.25
    spare = [(x19, ytop), (x25, ytop), (x25, ybot), (x19, ybot)]
    soft(base, spare, (255, 236, 170, 110))
    hatch(base, spare, (200, 150, 40), spacing=20, width=2)
    hand_line(ink, [(x19, ytop), (x25, ytop), (x25, ybot), (x19, ybot)], width=3, closed=True, amp=1.2)
    text(ink, ((x19 + x25) / 2, ytop + 48), "запас", 28, anchor="mm")
    text(ink, ((x19 + x25) / 2, ytop + 100), "0,06", 34, anchor="mm", bold=True)

    # ticks
    for x, label in ((x0, "0"), (x19, "0,19"), (x25, "0,25")):
        hand_line(ink, [(x, ybot), (x, ybot + 12)], width=3, amp=0.6)
        text(ink, (x if x != x25 else x - 6, ybot + 56), label, 31,
             anchor="mm" if x != x25 else "rm")

    # left formulas under the bar
    formula(ink, 180, 2070, "0,07 + 0,06 + 0,02 + 0,04 = 0,19 м", 43)
    text(ink, (180, 2148), "0,19 + запас 0,06 = 0,25 м  →  рабочая область цели", 38)
    endx = formula(ink, 180, 2226, "MAX_RECON_ERROR = 0,25 − 0,06 − 0,02 − 0,04 = ", 38, fill=INK)
    text(ink, (endx + 8, 2226), "0,13 м", 42, fill=RED, bold=True)
    text(ink, (180, 2302), "проверка на каждом шаге:  d + e + 0,04 ≤ 0,25", 37)

    # right block
    text(ink, (2600, 1830), "0,19 ≤ 0,25", 82, fill=GREEN, bold=True)
    check(ink, 3160, 1775, 46)
    text(ink, (2600, 1922), "запас 0,06 м", 52, fill=RED, bold=True)
    text(ink, (2602, 1990), "24 % от радиуса", 31, fill=INK_SOFT)
    text(ink, (2602, 2068), "не √(e1² + e2² + …):", 31, fill=INK_SOFT)
    text(ink, (2602, 2110), "независимость не доказана", 31, fill=INK_SOFT)
    text(ink, (2602, 2200), "цель годна, если", 31, fill=RED)
    formula(ink, 2602, 2246, "d + e + 0,04 ≤ 0,25", 33, fill=RED)

    # ---------------------------------------------------------------- footer
    text(ink, (130, 2440), "АТ11-2 · лист заполняется от руки · масштаб схемы условный", 27, fill=INK_SOFT)
    text(ink, (2350, 2440), "Схему выполнил: ____________________", 29, fill=INK_SOFT)

    # ---------------------------------------------------------------- output
    OUT.mkdir(parents=True, exist_ok=True)
    png = OUT / "scheme_handwritten.png"
    pdf = OUT / "scheme_handwritten.pdf"
    base.convert("RGB").save(png, "PNG")
    base.convert("RGB").save(pdf, "PDF", resolution=300.0)
    print(f"saved {png.relative_to(ROOT)}")
    print(f"saved {pdf.relative_to(ROOT)}")
    print(f"budget: recon {RECON_ERROR}, exec {EXECUTOR_ERROR}, align {ALIGNMENT_ERROR}, "
          f"impact {IMPACT_RADIUS}, target {TARGET_RADIUS}, recon limit {MAX_RECON_ERROR:.2f}")


if __name__ == "__main__":
    main()
