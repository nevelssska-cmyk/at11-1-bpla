# -*- coding: utf-8 -*-
"""Sync the defence deck with the 6-minute speech.

The deck is edited in place after a timestamped backup is written next to it.
Only text boxes that carry the argument are touched; layout, charts, pictures
and the two duplicate closing slides are left alone.

Run from the repository root:

    python tools/deck_sync_speech.py
"""
from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

from pptx import Presentation
from pptx.oxml.ns import qn

DECK = Path("новая презент 11-1.pptx")


def _shape(slide, name: str):
    for shape in slide.shapes:
        if shape.name == name:
            return shape
    raise KeyError(f"shape {name!r} not found on slide")


def _drop_extra_runs(paragraph, keep: int) -> None:
    for run in list(paragraph.runs)[keep:]:
        run._r.getparent().remove(run._r)


def _drop_extra_breaks(paragraph, keep: int) -> None:
    breaks = paragraph._p.findall(qn("a:br"))
    for br in breaks[keep:]:
        paragraph._p.remove(br)


def set_one_line(shape, text: str) -> None:
    """Replace a single-line text box, keeping the first run's formatting."""
    paragraph = shape.text_frame.paragraphs[0]
    if not paragraph.runs:
        paragraph.text = text
        return
    paragraph.runs[0].text = text
    _drop_extra_runs(paragraph, 1)
    _drop_extra_breaks(paragraph, 0)


def set_two_lines(shape, head: str, body: str) -> None:
    """Replace a heading + body text box, keeping the <a:br/> between them."""
    paragraph = shape.text_frame.paragraphs[0]
    runs = paragraph.runs
    if len(runs) < 2:
        raise ValueError(f"{shape.name!r}: expected two runs, got {len(runs)}")
    runs[0].text = head
    runs[1].text = body
    _drop_extra_runs(paragraph, 2)
    _drop_extra_breaks(paragraph, 1)


def set_run(shape, index: int, text: str) -> None:
    shape.text_frame.paragraphs[0].runs[index].text = text


def main() -> None:
    if not DECK.exists():
        raise SystemExit(f"deck not found: {DECK}")

    backup = DECK.with_name(f"{DECK.stem}_backup_{datetime.now():%Y%m%d_%H%M%S}{DECK.suffix}")
    shutil.copy2(DECK, backup)
    print(f"backup: {backup.name}")

    prs = Presentation(DECK)
    slides = prs.slides

    # --- Slide 3: problem -------------------------------------------------
    set_one_line(
        _shape(slides[2], "Заголовок 1"),
        "Проблематика: два дрона, разные координаты, устаревшая карта",
    )
    set_two_lines(
        _shape(slides[2], "TextBox 6"),
        "Большие площади",
        "Сплошная обработка: препараты, топливо, время, уплотнение почвы",
    )
    set_two_lines(
        _shape(slides[2], "TextBox 7"),
        "Два БПЛА — разные координаты",
        "Одна площадка, разные системы отсчёта — до 0,15 м ошибки",
    )
    set_two_lines(
        _shape(slides[2], "TextBox 8"),
        "Карта-задание, повторы, границы",
        "JSON: 15 минут после последнего кадра; повторы и залёты запрещены",
    )

    # --- Slide 4: goal and solution --------------------------------------
    set_two_lines(
        _shape(slides[3], "TextBox 7"),
        "Единая система и точность",
        "Общая сетка поля F; погрешности заложены в бюджет",
    )
    set_two_lines(
        _shape(slides[3], "TextBox 9"),
        "Валидатор и защита от дублей",
        "Проверяем единицы, систему координат, калибровку, срок 15 мин и повторы",
    )
    set_two_lines(
        _shape(slides[3], "TextBox 11"),
        "Безопасный маршрут",
        "Запретные зоны +0,23 м; сомнительные цели пропускаем",
    )

    # --- Slide 5: economics and architecture -----------------------------
    set_one_line(
        _shape(slides[4], "TextBox 5"),
        "Экономия 118 200 ₽ на 120 га: 24 га целей (97 800 ₽ против 216 000 ₽)",
    )
    set_one_line(
        _shape(slides[4], "TextBox 7"),
        "Порог выгоды: разделение дешевле при доле целей ниже 64,8 %",
    )
    set_one_line(
        _shape(slides[4], "TextBox 9"),
        "По условию кейса — последовательно: разведчик → валидатор → планировщик → исполнитель → отчёт",
    )

    # --- Slide 6: accuracy and safety ------------------------------------
    set_one_line(
        _shape(slides[5], "TextBox 4"),
        "Точность: суммарная ошибка 0,15 м укладывается в радиус цели 0,25 м",
    )
    set_one_line(
        _shape(slides[5], "TextBox 7"),
        "Безопасные отступы: 0,15 м габарит с запасом + 0,08 м ошибки = 0,23 м",
    )
    set_one_line(
        _shape(slides[5], "TextBox 9"),
        "Правила ТЗ: карта 15 мин, отмена при сбое связи, пропуск сомнительных целей",
    )

    # --- Slide 8: what is built ------------------------------------------
    set_one_line(
        _shape(slides[7], "TextBox 27"),
        "единицы, срок 15 мин, запретные зоны, маршрут и бюджет",
    )
    set_one_line(
        _shape(slides[7], "TextBox 1186586271"),
        "файл, checksum, шлюз 7 условий, LED 2 с, возврат",
    )

    # --- Slide 11: markers and classes -----------------------------------
    set_one_line(
        _shape(slides[10], "TextBox 2005012829"),
        "4 маркера: поворот, масштаб, сдвиг. 2 контрольные точки, допуск 30 мм. "
        "Это калибровочные метки, не цели.",
    )
    set_one_line(
        _shape(slides[10], "TextBox 2005012839"),
        "Красный треугольник A — цель, синий круг B — наблюдение, "
        "серый U — неопределено.",
    )

    # --- Slide 13: C5/C6 wording -----------------------------------------
    set_run(_shape(slides[12], "TextBox 12"), 2, "UNCERTAIN")
    set_run(
        _shape(slides[13 - 1], "TextBox 13"),
        1,
        "отказ навигации — аварийная посадка",
    )

    # --- Slide 17: conclusions -------------------------------------------
    set_run(
        _shape(slides[16], "TextBox 9"),
        1,
        "Разделение миссий экономит 118 200 ₽ на 120 га и выгодно "
        "при доле целей ниже 64,8 %",
    )

    prs.save(DECK)
    print(f"saved: {DECK.name}")
    print("edited slides: 3, 4, 5, 6, 8, 11, 13, 17")


if __name__ == "__main__":
    main()
