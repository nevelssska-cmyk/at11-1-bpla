"""Assets for the AT11-1 deck: the CV route map and six step icons.

Only data produced by the application is used: the observation map, the plan
and the same world constants.  Run:

    .venv\\Scripts\\python tools\\deck_figures.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from shared.world import HOME, NO_FLY, PLOT_SIZE, expand_polygon  # noqa: E402

OUT = ROOT / "docs" / "figures"
RUN = ROOT / "runs" / "recon_20261118_124259_299619"

INK = (22, 40, 52)
NAVY = (49, 68, 135)
PINK = (224, 60, 139)
MUTED = (109, 105, 132)
CREAM = (251, 248, 241)
GRID = (231, 223, 207)
BORDER = (185, 173, 147)
A_RED = (211, 79, 74)
B_BLUE = (74, 111, 191)
U_GREY = (166, 166, 166)
GREEN = (45, 112, 83)
AMBER = (201, 138, 46)
NFZ_FILL = (247, 205, 205)
NFZ_EDGE = (217, 162, 27)
ROUTE = (47, 95, 168)


def font(size: int, bold: bool = False):
    name = "arialbd.ttf" if bold else "arial.ttf"
    for candidate in (name, r"C:\Windows\Fonts\\" + name):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def textlength(d, text, fnt):
    return d.textlength(text, font=fnt)


# --------------------------------------------------------------------------
# Route map
# --------------------------------------------------------------------------
def draw_map():
    ss = 2
    W, H = 1620 * ss, 940 * ss
    x0, y0 = 118 * ss, 62 * ss
    scale = 200 * ss
    img = Image.new("RGBA", (W, H), (255, 255, 255, 0))
    d = ImageDraw.Draw(img, "RGBA")

    fw, fh = 6.0, 4.0
    fx0, fy0 = x0, y0
    fx1, fy1 = x0 + fw * scale, y0 + fh * scale

    # field
    d.rounded_rectangle([fx0, fy0, fx1, fy1], radius=8 * ss, fill=CREAM,
                        outline=BORDER, width=3 * ss)

    def P(x, y):
        return fx0 + x * scale, fy1 - y * scale

    # grid and axis labels (metres)
    fgrid = font(38 * ss)
    for i in range(7):
        px = fx0 + i * scale
        d.line([px, fy0, px, fy1], fill=GRID, width=2 * ss)
        d.text((px, fy1 + 10 * ss), str(i), font=fgrid, fill=MUTED, anchor="ma")
    for j in range(5):
        py = fy1 - j * scale
        d.line([fx0, py, fx1, py], fill=GRID, width=2 * ss)
        d.text((fx0 - 14 * ss, py), str(j), font=fgrid, fill=MUTED, anchor="rm")
    faxis = font(36 * ss)
    d.text((fx0, 26 * ss), "y, м", font=faxis, fill=MUTED, anchor="lm")
    d.text((fx1 + 44 * ss, fy1 + 28 * ss), "x, м", font=faxis, fill=MUTED,
           anchor="lm")

    # NFZ and its expanded safety contour
    nfz = [(x, y) for x, y in NO_FLY]
    exp = expand_polygon(nfz, 0.23)
    d.polygon([P(x, y) for x, y in exp], outline=AMBER, width=5 * ss)
    d.polygon([P(x, y) for x, y in nfz], fill=NFZ_FILL, outline=NFZ_EDGE)

    # objects from the run
    obs = json.loads((RUN / "observation_map.json").read_text(encoding="utf-8"))["objects"]
    plan = json.loads((RUN / "plan.json").read_text(encoding="utf-8"))
    order = plan["order"]
    tpoint = {t["target_id"]: (t["point"]["x"], t["point"]["y"]) for t in plan["targets"]}
    num = {tid: i + 1 for i, tid in enumerate(order)}
    num_by_obs = {}
    for tid, (tx, ty) in tpoint.items():
        for o in obs:
            if math.hypot(o["x"] - tx, o["y"] - ty) < 0.05:
                num_by_obs[o["id"]] = num[tid]

    # route
    route = [(q["x"], q["y"]) for q in plan["route"]]
    d.line([P(x, y) for x, y in route], fill=ROUTE, width=7 * ss, joint="curve")

    # cards at the real plot size
    half = PLOT_SIZE / 2
    fcard = font(40 * ss, bold=True)
    for o in obs:
        x, y = P(o["x"], o["y"])
        x1, y1 = P(o["x"] - half, o["y"] + half)
        x2, y2 = P(o["x"] + half, o["y"] - half)
        fill = {"A": A_RED, "B": B_BLUE, "U": U_GREY}[o["class"]]
        d.rounded_rectangle([x1, y1, x2, y2], radius=3 * ss, fill=fill,
                            outline=(58, 58, 58), width=3 * ss)
        if o["id"] in num_by_obs:
            # order badge over the card, like a route pin
            r = 25 * ss
            d.ellipse([x - r, y - r, x + r, y + r], fill="white",
                      outline=ROUTE, width=4 * ss)
            d.text((x, y - 1 * ss), str(num_by_obs[o["id"]]),
                   font=font(32 * ss, bold=True), fill=ROUTE, anchor="mm")
        else:
            d.text((x, y - 1 * ss), o["class"], font=fcard, fill="white", anchor="mm")

    # A targets inside the NFZ are detected but excluded from the mission
    for o in obs:
        if o["class"] == "A" and o["id"] not in num_by_obs:
            x, y = P(o["x"], o["y"])
            r = 30 * ss
            d.line([x - r, y - r, x + r, y + r], fill="white", width=13 * ss)
            d.line([x - r, y + r, x + r, y - r], fill="white", width=13 * ss)
            d.line([x - r, y - r, x + r, y + r], fill=(125, 26, 26), width=7 * ss)
            d.line([x - r, y + r, x + r, y - r], fill=(125, 26, 26), width=7 * ss)

    # start / home
    hx, hy = P(*HOME)
    r = 26 * ss
    d.rounded_rectangle([hx - r, hy - r, hx + r, hy + r], radius=3 * ss,
                        fill=GREEN, outline=(22, 70, 50), width=3 * ss)
    d.text((hx, hy - 1 * ss), "H", font=font(32 * ss, bold=True), fill="white", anchor="mm")

    img = img.resize((W // ss, H // ss), Image.LANCZOS)
    img.save(OUT / "deck_map.png")


# --------------------------------------------------------------------------
# Step icons
# --------------------------------------------------------------------------
def icon_canvas():
    ss = 2
    img = Image.new("RGBA", (640 * ss, 460 * ss), (0, 0, 0, 0))
    return img, ImageDraw.Draw(img, "RGBA"), ss


def save_icon(img, name):
    img = img.resize((640, 460), Image.LANCZOS)
    img.save(OUT / name)


def icon_frame():
    img, d, s = icon_canvas()
    lw = 11 * s
    d.rounded_rectangle([50 * s, 90 * s, 590 * s, 390 * s], radius=22 * s,
                        outline=NAVY, width=lw)
    # corner marks
    for cx, cy, dx, dy in ((50, 90, 1, 1), (590, 90, -1, 1), (50, 390, 1, -1), (590, 390, -1, -1)):
        d.line([(cx * s, (cy + dy * 55) * s), (cx * s, cy * s), ((cx + dx * 55) * s, cy * s)],
               fill=NAVY, width=lw)
    # tiny card
    d.rounded_rectangle([250 * s, 205 * s, 390 * s, 345 * s], radius=6 * s,
                        fill="white", outline=(60, 60, 60), width=5 * s)
    d.polygon([(275 * s, 315 * s), (275 * s, 235 * s), (365 * s, 275 * s)], fill=PINK)
    # pose arrows
    d.line([(210 * s, 350 * s), (210 * s, 265 * s)], fill=MUTED, width=6 * s)
    d.polygon([(210 * s, 245 * s), (200 * s, 268 * s), (220 * s, 268 * s)], fill=MUTED)
    d.line([(210 * s, 350 * s), (295 * s, 350 * s)], fill=MUTED, width=6 * s)
    d.polygon([(315 * s, 350 * s), (292 * s, 340 * s), (292 * s, 360 * s)], fill=MUTED)
    save_icon(img, "deck_icon_frame.png")


def icon_calib():
    img, d, s = icon_canvas()
    # field outline
    d.rounded_rectangle([60 * s, 70 * s, 580 * s, 400 * s], radius=14 * s,
                        outline=(210, 205, 195), width=5 * s)
    cols = [(40, 200, 220), (220, 40, 210), (40, 190, 70), (245, 150, 20)]
    pts = [(150, 160), (490, 160), (150, 330), (490, 330)]
    for (px, py), col in zip(pts, cols):
        d.rounded_rectangle([(px - 34) * s, (py - 34) * s, (px + 34) * s, (py + 34) * s],
                            radius=5 * s, fill=col + (255,))
    # check points
    for px, py in ((320, 235), (320, 285)):
        r = 10
        d.ellipse([(px - r) * s, (py - r) * s, (px + r) * s, (py + r) * s], outline=NAVY, width=5 * s)
        d.line([(px - 22) * s, py * s, (px + 22) * s, py * s], fill=NAVY, width=4 * s)
        d.line([px * s, (py - 22) * s, px * s, (py + 22) * s], fill=NAVY, width=4 * s)
    save_icon(img, "deck_icon_calib.png")


def icon_card():
    img, d, s = icon_canvas()
    # slightly rotated white card
    pts = [(210, 115), (500, 165), (440, 365), (150, 315)]
    d.polygon([(x * s, y * s) for x, y in pts], fill="white", outline=(50, 50, 50))
    d.line([(x * s, y * s) for x, y in pts + [pts[0]]], fill=(50, 50, 50), width=7 * s)
    # corners
    for x, y in pts:
        d.ellipse([(x - 12) * s, (y - 12) * s, (x + 12) * s, (y + 12) * s], fill=PINK)
    # inner triangle
    d.polygon([(270 * s, 280 * s), (270 * s, 190 * s), (390 * s, 245 * s)], fill=A_RED)
    save_icon(img, "deck_icon_card.png")


def icon_class():
    img, d, s = icon_canvas()
    d.rounded_rectangle([55 * s, 95 * s, 300 * s, 365 * s], radius=16 * s,
                        fill="white", outline=(70, 70, 70), width=5 * s)
    d.polygon([(105 * s, 315 * s), (105 * s, 175 * s), (245 * s, 245 * s)], fill=A_RED)
    d.rounded_rectangle([340 * s, 95 * s, 585 * s, 365 * s], radius=16 * s,
                        fill="white", outline=(70, 70, 70), width=5 * s)
    d.ellipse([385 * s, 165 * s, 540 * s, 320 * s], fill=B_BLUE)
    save_icon(img, "deck_icon_class.png")


def icon_merge():
    img, d, s = icon_canvas()
    cx, cy = 320 * s, 230 * s
    r = 118 * s
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(198, 198, 205), width=4 * s)
    for ang in (25, 115, 205, 295):
        px = cx + int(92 * s * math.cos(math.radians(ang)))
        py = cy + int(92 * s * math.sin(math.radians(ang)))
        d.line([px, py, cx, cy], fill=(232, 170, 198), width=4 * s)
        d.ellipse([px - 14 * s, py - 14 * s, px + 14 * s, py + 14 * s],
                  fill=PINK + (255,))
    d.ellipse([cx - 30 * s, cy - 30 * s, cx + 30 * s, cy + 30 * s], fill=NAVY)
    save_icon(img, "deck_icon_merge.png")


def icon_route():
    img, d, s = icon_canvas()
    # small NFZ
    d.polygon([(470 * s, 100 * s), (585 * s, 125 * s), (585 * s, 330 * s), (470 * s, 300 * s)],
              fill=NFZ_FILL, outline=NFZ_EDGE)
    pts = [(95, 335), (175, 170), (330, 285), (290, 105), (420, 215)]
    d.line([(x * s, y * s) for x, y in pts], fill=ROUTE, width=9 * s, joint="curve")
    for i, (x, y) in enumerate(pts):
        r = 19
        d.ellipse([(x - r) * s, (y - r) * s, (x + r) * s, (y + r) * s],
                  fill="white", outline=ROUTE, width=5 * s)
        if i:
            d.text((x * s, y * s - 1 * s), str(i), font=font(24 * s, bold=True),
                   fill=ROUTE, anchor="mm")
    save_icon(img, "deck_icon_route.png")


def icon_drone():
    img, d, s = icon_canvas()
    cx, cy = 320, 240
    rotors = [(200, 155), (440, 155), (200, 325), (440, 325)]
    for x, y in rotors:
        d.line([(cx * s, cy * s), (x * s, y * s)], fill=NAVY, width=9 * s)
        d.ellipse([(x - 52) * s, (y - 13) * s, (x + 52) * s, (y + 13) * s],
                  outline=NAVY, width=7 * s)
    d.rounded_rectangle([(cx - 40) * s, (cy - 25) * s, (cx + 40) * s, (cy + 25) * s],
                        radius=12 * s, fill=NAVY)
    d.rounded_rectangle([(cx - 14) * s, (cy - 12) * s, (cx + 14) * s, (cy + 12) * s],
                        radius=6 * s, fill=PINK)
    save_icon(img, "deck_icon_drone.png")


if __name__ == "__main__":
    draw_map()
    icon_frame()
    icon_calib()
    icon_card()
    icon_class()
    icon_merge()
    icon_route()
    icon_drone()
    print("written to", OUT)
