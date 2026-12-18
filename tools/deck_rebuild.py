"""Rebuild the CV slide (9) and fix the conclusions slide (12) of AT11-1.

The deck keeps its own theme, header art, vertical section marker and slide
number.  Everything else on slide 9 is replaced by a six-step visual pipeline,
a route map and a "next step: the drone" callout.

Run:
    .venv\\Scripts\\python tools\\deck_rebuild.py [in.pptx] [out.pptx]
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "docs" / "figures"

INK = RGBColor(0x16, 0x28, 0x34)
NAVY = RGBColor(0x25, 0x33, 0x6B)
BLUE = RGBColor(0x31, 0x44, 0x87)
PINK = RGBColor(0xE0, 0x3C, 0x8B)
MUTED = RGBColor(0x6D, 0x69, 0x84)
GREEN = RGBColor(0x2D, 0x70, 0x53)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CARD = RGBColor(0xED, 0xF2, 0xFB)
CARD_EDGE = RGBColor(0xDC, 0xE6, 0xF7)
PANEL = RGBColor(0xFB, 0xFC, 0xFE)
PANEL_EDGE = RGBColor(0xE4, 0xEB, 0xF8)
PINK_PANEL = RGBColor(0xFD, 0xF0, 0xF6)
PINK_EDGE = RGBColor(0xF7, 0xD3, 0xE4)
FONT = "Segoe UI"
FONT_SEMI = "Segoe UI Semibold"

STEPS = [
    ("1", "Кадр + поза", "deck_icon_frame.png",
     "24 кадра «змейкой» + калибровочный. У каждого — поза камеры."),
    ("2", "Привязка к полю", "deck_icon_calib.png",
     "4 маркера: поворот, масштаб, сдвиг. 2 контрольные точки, допуск 30 мм."),
    ("3", "Поиск карточки", "deck_icon_card.png",
     "Белая карточка: контур, 4 угла, выравнивание в квадрат."),
    ("4", "Класс A / B / U", "deck_icon_class.png",
     "Красный треугольник — A, синий круг — B, серый — U."),
    ("5", "Склейка дублей", "deck_icon_merge.png",
     "Точки ближе 0,20 м — один объект; класс по голосам."),
    ("6", "План и миссия", "deck_icon_route.png",
     "6 целей из 10 объектов; обход NFZ +0,23 м; mission.json."),
]


def _no_shadow(shape):
    shape.shadow.inherit = False


def textbox(slide, x, y, w, h, runs, *, size=14, color=INK, bold=False,
            font=FONT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
            line=1.0, space_after=0, margins=(0, 0, 0, 0)):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left, tf.margin_right, tf.margin_top, tf.margin_bottom = [Inches(m) for m in margins]
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line
    p.space_after = Pt(space_after)
    if isinstance(runs, str):
        runs = [(runs, {})]
    for text, opts in runs:
        r = p.add_run()
        r.text = text
        f = r.font
        f.name = opts.get("font", font)
        f.size = Pt(opts.get("size", size))
        f.bold = opts.get("bold", bold)
        f.color.rgb = opts.get("color", color)
    return box


def round_rect(slide, x, y, w, h, fill, edge, *, radius=0.10, line=1.0):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y),
                                 Inches(w), Inches(h))
    shp.adjustments[0] = min(0.5, radius / min(w, h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.color.rgb = edge
    shp.line.width = Pt(line)
    _no_shadow(shp)
    return shp


def badge(slide, x, y, number):
    d = Inches(0.30)
    shp = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), d, d)
    shp.fill.solid()
    shp.fill.fore_color.rgb = PINK
    shp.line.fill.background()
    _no_shadow(shp)
    tf = shp.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = number
    r.font.name = FONT
    r.font.size = Pt(11)
    r.font.bold = True
    r.font.color.rgb = WHITE


def pill(slide, x, y, w, h, text, *, fill=WHITE, edge=PINK_EDGE, color=NAVY, size=9):
    shp = round_rect(slide, x, y, w, h, fill, edge, radius=h / 2, line=0.9)
    tf = shp.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.04)
    tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = True
    r.font.color.rgb = color
    return shp


def amber(slide, x, y, w, text, size=8.5, color=PINK, bold=True, align=PP_ALIGN.LEFT):
    textbox(slide, x, y, w, 0.25, text, size=size, color=color, bold=bold, align=align)


def build_slide9(prs):
    slide = prs.slides[8]
    keep = {"Рисунок 9", "Рисунок 13", "Рисунок 10", "TextBox 11"}
    qr_blob = None
    for sh in list(slide.shapes):
        # the repository QR code: a square 888x888 JPEG
        if sh.shape_type == 13 and tuple(sh.image.size) == (888, 888):
            qr_blob = sh.image.blob
    for sh in list(slide.shapes):
        if sh.name in keep:
            continue
        if sh.name == "TextBox 1":
            continue
        sh._element.getparent().remove(sh._element)

    # Title and subtitle
    title = None
    for sh in slide.shapes:
        if sh.name == "TextBox 1":
            title = sh
            break
    if title is None:
        title = slide.shapes.add_textbox(Inches(1.20), Inches(0.62), Inches(11.2), Inches(0.56))
    title.left, title.top = Inches(1.20), Inches(0.62)
    title.width, title.height = Inches(11.2), Inches(0.56)
    tf = title.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    for r in list(p.runs):
        r._r.getparent().remove(r._r)
    r = p.add_run()
    r.text = "OpenCV: как 25 кадров превращаются в маршрут"
    r.font.name = FONT
    r.font.size = Pt(26)
    r.font.bold = True
    r.font.color.rgb = PINK

    textbox(slide, 1.22, 1.24, 11.4, 0.30, [
        ("Классическое зрение ", {}),
        ("без нейросети", {"color": PINK}),
        (": цвет и форма карточки  →  координаты  →  маршрут", {}),
    ], size=12.5, color=NAVY, bold=True, font=FONT_SEMI, anchor=MSO_ANCHOR.MIDDLE)

    # Six steps
    x0, y0, w, h, gap = 1.16, 1.62, 1.79, 1.72, 0.11
    for i, (num, name, icon, body) in enumerate(STEPS):
        x = x0 + i * (w + gap)
        round_rect(slide, x, y0, w, h, CARD, CARD_EDGE, radius=0.10, line=0.9)
        badge(slide, x + 0.10, y0 + 0.10, num)
        pic = slide.shapes.add_picture(str(FIG / icon), Inches(x + 0.96), Inches(y0 + 0.05),
                                       Inches(0.70), Inches(0.50))
        _no_shadow(pic)
        textbox(slide, x + 0.12, y0 + 0.58, w - 0.24, 0.36, name,
                size=11.5, color=NAVY, bold=True, line=0.92)
        textbox(slide, x + 0.12, y0 + 1.00, w - 0.24, 0.66, body,
                size=9.8, color=INK, bold=False, line=0.95)

    # Bottom left: observation map
    px, py, pw, ph = 1.16, 3.46, 5.96, 3.08
    round_rect(slide, px, py, pw, ph, PANEL, PANEL_EDGE, radius=0.12, line=0.9)
    textbox(slide, px + 0.16, py + 0.09, 4.1, 0.30, [
        ("25 кадров", {"color": PINK}),
        ("  →  10 объектов  →  ", {}),
        ("6 целей", {"color": PINK}),
    ], size=11.5, color=NAVY, bold=True, font=FONT_SEMI)
    textbox(slide, px + 4.18, py + 0.10, 1.62, 0.28, "9,3 м · 44 с · NFZ +0,23 м",
            size=8.3, color=MUTED, bold=False, align=PP_ALIGN.RIGHT)

    slide.shapes.add_picture(str(FIG / "deck_map.png"), Inches(px + 0.13), Inches(py + 0.46),
                             Inches(4.16), Inches(2.414))

    # map legend, right of the map
    lx = px + 4.40
    ly = py + 0.50
    step = 0.395

    def legend_text(row, text, size=8.2, color=MUTED, width=1.06):
        textbox(slide, lx + 0.44, ly + row * step - 0.02, width, 0.36, text,
                size=size, color=color, bold=False, line=0.9)

    # 1. order badge
    bx, by = lx + 0.09, ly + 0.10
    c = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(bx), Inches(by), Inches(0.20), Inches(0.20))
    c.fill.solid()
    c.fill.fore_color.rgb = WHITE
    c.line.color.rgb = RGBColor(0x2F, 0x5F, 0xA8)
    c.line.width = Pt(1.1)
    _no_shadow(c)
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    pr = tf.paragraphs[0]
    pr.alignment = PP_ALIGN.CENTER
    rr = pr.add_run()
    rr.text = "1"
    rr.font.name = FONT
    rr.font.size = Pt(7.5)
    rr.font.bold = True
    rr.font.color.rgb = RGBColor(0x2F, 0x5F, 0xA8)
    legend_text(0, "порядок облёта")

    # 2. route sample
    d = slide.shapes.add_connector(1, Inches(lx + 0.02), Inches(ly + step + 0.12),
                                   Inches(lx + 0.32), Inches(ly + step + 0.12))
    d.line.color.rgb = RGBColor(0x2F, 0x5F, 0xA8)
    d.line.width = Pt(2.4)
    legend_text(1, "маршрут 9,3 м")

    # 3. class A chip
    chip = round_rect(slide, lx + 0.06, ly + 2 * step + 0.02, 0.18, 0.18,
                      RGBColor(0xD3, 0x4F, 0x4A), RGBColor(0x3A, 0x3A, 0x3A), radius=0.02)
    chip.text_frame.text = ""
    textbox(slide, lx + 0.06, ly + 2 * step + 0.02, 0.18, 0.18, "A", size=7, color=WHITE,
            bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    legend_text(2, "A — цель миссии")

    # 4. class B / U chips
    for i, (letter, col) in enumerate((("B", RGBColor(0x4A, 0x6F, 0xBF)),
                                       ("U", RGBColor(0xA6, 0xA6, 0xA6)))):
        cx = lx + 0.02 + i * 0.20
        cc = round_rect(slide, cx, ly + 3 * step + 0.02, 0.18, 0.18, col,
                        RGBColor(0x3A, 0x3A, 0x3A), radius=0.02)
        cc.text_frame.text = ""
        textbox(slide, cx, ly + 3 * step + 0.02, 0.18, 0.18, letter, size=7, color=WHITE,
                bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    legend_text(3, "B / U — наблюдение", width=1.02)

    # 5. excluded A
    cx, cy = lx + 0.15, ly + 4 * step + 0.12
    for a, b in (((cx - 0.07, cy - 0.07), (cx + 0.07, cy + 0.07)),
                 ((cx - 0.07, cy + 0.07), (cx + 0.07, cy - 0.07))):
        x1 = slide.shapes.add_connector(1, Inches(a[0]), Inches(a[1]), Inches(b[0]), Inches(b[1]))
        x1.line.color.rgb = RGBColor(0x7D, 0x1A, 0x1A)
        x1.line.width = Pt(1.8)
    legend_text(4, "A в NFZ — исключена", width=1.04)

    # 6. home
    h = round_rect(slide, lx + 0.06, ly + 5 * step + 0.02, 0.18, 0.18, GREEN, GREEN, radius=0.02)
    h.text_frame.text = ""
    textbox(slide, lx + 0.06, ly + 5 * step + 0.02, 0.18, 0.18, "H", size=7, color=WHITE,
            bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    legend_text(5, "старт и посадка")

    # Bottom right: next step
    nx, ny, nw, nh = 7.33, 3.46, 5.12, 3.08
    round_rect(slide, nx, ny, nw, nh, PINK_PANEL, PINK_EDGE, radius=0.12, line=0.9)
    textbox(slide, nx + 0.22, ny + 0.12, 3.4, 0.22, "СЛЕДУЮЩИЙ ШАГ",
            size=9, color=PINK, bold=True, font=FONT_SEMI)
    textbox(slide, nx + 0.22, ny + 0.33, 3.62, 0.32, "Перенести алгоритм на дрон",
            size=16, color=NAVY, bold=True)
    textbox(slide, nx + 0.22, ny + 0.72, 3.55, 0.60,
            "Камера и автопилот дают кадры и позу. Логика и mission.json не меняются.",
            size=10, color=INK, bold=False, line=0.98)

    # what has to be integrated
    rows = [
        "камера вниз + стабилизация",
        "команды взлёта, полёта, посадки",
        "управление LED-подсветкой",
    ]
    for i, line in enumerate(rows):
        ry = ny + 1.38 + i * 0.29
        textbox(slide, nx + 0.22, ry, 0.16, 0.24, "•", size=10, color=PINK, bold=True)
        textbox(slide, nx + 0.40, ry, 3.30, 0.24, line, size=9.6, color=NAVY, bold=True)

    # flow: input -> six steps -> mission file
    fy = ny + 2.24
    pill(slide, nx + 0.22, fy, 1.30, 0.34, "кадр + поза")
    amber(slide, nx + 1.54, fy + 0.045, 0.20, "→", size=12, color=PINK, bold=True,
          align=PP_ALIGN.CENTER)
    pill(slide, nx + 1.75, fy, 0.92, 0.34, "6 шагов")
    amber(slide, nx + 2.69, fy + 0.045, 0.20, "→", size=12, color=PINK, bold=True,
          align=PP_ALIGN.CENTER)
    pill(slide, nx + 2.90, fy, 1.42, 0.34, "mission.json")
    textbox(slide, nx + 0.22, ny + 2.68, 4.4, 0.26,
            "Меняется источник данных, а не алгоритм.",
            size=9.2, color=PINK, bold=True, font=FONT_SEMI)

    # QR to the repository
    if qr_blob:
        import io
        qr = slide.shapes.add_picture(io.BytesIO(qr_blob), Inches(nx + 3.98), Inches(ny + 0.14),
                                      Inches(0.86), Inches(0.86))
        textbox(slide, nx + 3.74, ny + 1.04, 1.34, 0.34, "код проекта\nна GitHub",
                size=7.6, color=MUTED, bold=False, align=PP_ALIGN.CENTER, line=0.85)

    # Speaker notes: a plain-language script for the slide
    notes = slide.notes_slide.notes_text_frame
    notes.text = (
        "Слайд отвечает на вопрос «как работает зрение». "
        "1. Разведчик летит змейкой и сохраняет 24 кадра 640×480; у каждого кадра есть поза: "
        "x, y, высота и курс. Плюс отдельный калибровочный кадр.\n"
        "2. На калибровочном кадре четыре цветных маркера. По ним строится преобразование "
        "из локальной системы L в общее поле F: поворот, масштаб и сдвиг. Две независимые "
        "контрольные точки проверяют привязку; если худшая ошибка больше 30 мм, координаты "
        "не используются.\n"
        "3. На кадре ищется белая карточка с чёрной рамкой: контур, четыре угла, "
        "перспективное выравнивание в квадрат 128×128. Так наклон камеры перестаёт мешать.\n"
        "4. Класс определяется по цвету и форме, без нейросети: красный треугольник — A, "
        "синий круг — B, серая карточка — U. Цвет проверяется в HSV, форма — по числу вершин "
        "и заполнению. Score — эвристическая уверенность, а не вероятность.\n"
        "5. Одна и та же карточка видна в нескольких кадрах. Наблюдения ближе 0,20 м "
        "объединяются в один объект; класс решается голосами, при конфликте ставится U.\n"
        "6. Валидатор оставляет 6 целей из 10: две A внутри запретной зоны, B и U не "
        "исполняются. Планировщик сравнивает жадный порядок и полный перебор, обходит NFZ "
        "с запасом 0,23 м и пишет mission.json с checksum. Исполнитель читает только этот файл.\n"
        "Следующий шаг: на дроне источником кадров и позы станут камера и автопилот. "
        "Алгоритм и формат mission.json при этом не меняются — нужна интеграция с конкретным "
        "аппаратом: подвес, команды взлёта и посадки, управление LED."
    )


def fix_slide12(prs):
    slide = prs.slides[11]
    for sh in slide.shapes:
        if sh.name != "TextBox 13":
            continue
        p = sh.text_frame.paragraphs[2]
        runs = list(p.runs)
        for r in runs[1:]:
            r._r.getparent().remove(r._r)
        r = p.add_run()
        r.text = ("Для реального применения нужна разработка интеграции с конкретным дроном, "
                  "а не только тестирование в симуляторе.")
        r.font.name = FONT
        r.font.size = Pt(13)
        r.font.bold = True
        r.font.color.rgb = NAVY


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "АТ11-1 д.pptx"
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "tools" / "_deck_work.pptx"
    prs = Presentation(src)
    build_slide9(prs)
    fix_slide12(prs)
    prs.save(dst)
    print("saved", dst)


if __name__ == "__main__":
    main()
