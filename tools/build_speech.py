"""Build the six-minute defence speech DOCX for the AT11-2 project.

The text is deliberately kept as data at the top of the file: one entry per
deck slide, with the number of seconds planned for that block.  Timecodes in
the document are computed from those seconds, so the timing table and the
slide markers can never drift apart.

Run:  .venv\\Scripts\\python.exe -X utf8 tools\\build_speech.py
Out:  docs\\Речь_Агрокидсы_АТ11-2.docx
"""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "docs" / "Речь_Агрокидсы_АТ11-2.docx"

BODY_FONT = "Times New Roman"
BODY_SIZE = 14

INK = RGBColor(0x16, 0x28, 0x34)
NAVY = RGBColor(0x31, 0x44, 0x87)
PINK = RGBColor(0xE0, 0x3C, 0x8B)
MUTED = RGBColor(0x6D, 0x69, 0x84)
CARD = "EDF2FB"
BORDER = "DCE6F7"

# --------------------------------------------------------------------------- #
# speech data: (slide, section title for the marker, seconds, paragraphs)
# --------------------------------------------------------------------------- #
SPEECH: list[tuple[int, str, int, list[str]]] = [
    (
        1,
        "Зацепка и заявка",
        31,
        [
            "120 гектаров. Реально обрабатывать нужно только 20 % участков. "
            "Сплошная обработка — 216 000 рублей за цикл. Адресная — 97 800. "
            "Разница — **118 200 рублей**, и это один цикл.",
            "Вопрос не в том, есть ли у нас дроны. Вопрос в том, знает ли система, "
            "куда именно лететь — и может ли доказать, что это действие безопасно.",
            "Мы — команда «Агрокидсы». Мы собрали такую систему.",
        ],
    ),
    (
        3,
        "Проблема: три разрыва",
        34,
        [
            "В чём проблема. Дронов два, и они решают разные задачи. Но у каждого "
            "своё локальное начало координат, общей привязки к полю нет.",
            "Карта устаревает за 15 минут. При сбое возможна повторная обработка "
            "того же участка. Сплошная обработка невыгодна: целей всего 20 %. "
            "А точечная требует жёсткого контроля границ — иначе дрон залетает "
            "в запретную зону.",
            "Получается не одна задача, а три: общая система координат, защита "
            "от дублей и безопасный маршрут.",
        ],
    ),
    (
        4,
        "Цель и решение",
        25,
        [
            "Наша цель — единая цепочка взаимодействия при разделении ролей. "
            "Оба дрона привязаны к общей сетке поля F, а погрешности заложены "
            "в бюджет.",
            "Валидатор сам проверяет срок карты и блокирует повторные срабатывания. "
            "Планировщик расширяет запретные зоны и пропускает сомнительные цели.",
            "Ключевая идея: дрон должен не просто долететь, а **доказать**, что "
            "действие допустимо.",
        ],
    ),
    (
        5,
        "Экономика и архитектура",
        46,
        [
            "Теперь экономика — и она определяет архитектуру. Сплошная обработка: "
            "1800 рублей за гектар, 120 гектаров — **216 000 рублей**.",
            "Наша схема: разведка 250 рублей за гектар, 15 000 на цикл и локальная "
            "обработка 2200 рублей за гектар только на целях. При доле целей 20 % "
            "это **97 800 рублей**. Экономия — **118 200 рублей**, или 54,7 %.",
            "Точка безубыточности — 64,8 %: ниже неё адресная работа дешевле, выше — "
            "дешевле обработать всё поле. Это расчётная модель, а не фактическая "
            "выручка. Но она задаёт правило: цикл идёт без ручного ввода координат — "
            "разведчик, валидатор, исполнитель, отчёт.",
        ],
    ),
    (
        6,
        "Бюджет погрешностей и безопасность",
        31,
        [
            "Следующий слой — безопасность, и здесь всё решают числа. Суммарная "
            "ошибка — **0,15 метра**, радиус цели — 0,25 метра. Габарит дрона учитываем "
            "с запасом 0,15 метра, запретные зоны расширяем ещё на 0,08.",
            "Карта живёт 15 минут: просроченная — отказ до взлёта. При потере связи — "
            "отмена и возврат. Сомнительная цель не обрабатывается.",
            "Это не перестраховка, а бюджет погрешностей: каждый запас посчитан "
            "и проверен отдельным сценарием.",
        ],
    ),
    (
        7,
        "Что собрано: прототип",
        26,
        [
            "Что собрано. Работающий программный прототип: симулятор поля и полёта "
            "плюс конвейер компьютерного зрения.",
            "Сразу честно: физического дрона нет, все испытания — в симуляторе. "
            "В приложении три режима: F1 — свободный полёт, F2 — конструктор поля, "
            "где координаты целей не вводятся вручную, и F3 — рабочий сценарий. "
            "Стенд C1–C8 — это F9: сервисный оверлей, а не четвёртый режим.",
        ],
    ),
    (
        8,
        "Зачем симулятор",
        20,
        [
            "Почему симулятор? Это не замена полевым испытаниям, а независимый стенд. "
            "Он создаёт поле, камеру 640 на 480, полёт и кадры.",
            "Зрение получает только кадры и позу и ничего не знает об автопилоте. "
            "Поэтому код можно перенести на реальный борт без переписывания логики.",
        ],
    ),
    (
        9,
        "25 кадров → маршрут",
        66,
        [
            "Теперь главное: как 25 кадров превращаются в маршрут. Шесть шагов.",
            "**Первый — кадр и поза.** 24 кадра «змейкой» плюс калибровочный, "
            "у каждого известна поза камеры.",
            "**Второй — привязка к полю.** Четыре маркера дают поворот, масштаб "
            "и сдвиг. Две независимые контрольные точки проверяют качество: "
            "хуже 30 миллиметров — отказ.",
            "**Третий — поиск карточки.** Белый контур, четыре угла, выравнивание "
            "в квадрат.",
            "**Четвёртый — класс.** Красный треугольник — A, синий круг — B, "
            "серый — U.",
            "**Пятый — склейка.** Точки ближе 0,20 метра — один объект, класс — "
            "по голосам кадров.",
            "**Шестой — план.** Из 10 объектов — 6 целей. Запретные зоны обходим "
            "с запасом 0,23 метра, на выходе — mission.json. Маршрут — 9,3 метра, "
            "44 секунды.",
            "Дальше — перенос на дрон: камера и автопилот дают кадры и позу, логика "
            "и mission.json не меняются. **Меняется источник данных, а не алгоритм.**",
        ],
    ),
    (
        10,
        "Испытания C1–C8",
        21,
        [
            "Проверяли не «летает ли», а «правильно ли отказывает». Восемь сценариев "
            "C1–C8: два локальных начала, единицы и калибровка, просрочка карты, "
            "запретная зона, повтор и неопределённая цель, потеря связи, противоречия, "
            "нехватка времени.",
            "Все восемь — **PASS**. Две цели в запретной зоне исключены, маршрут "
            "её не пересекает.",
        ],
    ),
    (
        11,
        "Результаты",
        25,
        [
            "Результаты прогона. Найдены **6 из 6** допустимых целей, подтверждены "
            "**6 из 6** операций, ошибочных назначений — ноль.",
            "Средняя ошибка координат — **10,7 миллиметра**, максимальная — "
            "18,1 миллиметра при лимите 70. Ошибка на контрольных точках — "
            "0,05 миллиметра.",
            "Обработка карты — 0,69 секунды, весь цикл — **98,7 секунды**. "
            "Отклонение включения подсветки — 18 миллиметров.",
        ],
    ),
    (
        12,
        "Выводы и границы",
        25,
        [
            "Выводы. Цепочка «разведка → зрение → миссия → исполнитель» собрана "
            "и прошла **8 из 8** сценариев. Недопустимые миссии отклоняются, повторы "
            "блокируются, при сбое подсветка выключается.",
            "Границы: это симулятор, экономика — модель, а для реального применения "
            "нужна интеграция с конкретным дроном.",
            "Главный принцип: выполнять только проверенные действия и безопасно "
            "отказываться от сомнительных.",
        ],
    ),
    (
        14,
        "Спасибо",
        4,
        ["Спасибо за внимание. Готовы ответить на вопросы."],
    ),
]

QA: list[tuple[str, str]] = [
    (
        "Почему без нейросети?",
        "Цвет и форма карточки дают проверяемое решение без обучающей выборки. "
        "Мы можем объяснить каждый класс и не зависим от датасета. Нейросеть "
        "добавила бы неопределённость, которую на этом этапе нечем подтвердить.",
    ),
    (
        "Откуда взяты числа?",
        "Из протокола конкретного прогона: карта наблюдений, журнал исполнителя, "
        "protocol.json. Методика и ограничения описаны в технической записке. "
        "Время в разных прогонах отличается на десятые доли секунды — это "
        "нормальная вариативность; содержательные метрики совпадают.",
    ),
    (
        "Почему порог калибровки 30 мм?",
        "Он выведен из бюджета ошибок и подтверждён на модели. На железе его нужно "
        "уточнить: шумы камеры, вибрация и точность разметки маркеров дадут другую "
        "картину. Это прямо записано в границах работы.",
    ),
    (
        "Зачем два дрона, а не один?",
        "Выбранная схема — разведчик + исполнитель: адресная операция, проверяемая "
        "карта, отдельные калибровки и понятная ответственность. Один аппарат "
        "в двух ролях оставлен как резерв для малых площадей: ему всё равно "
        "нужны два последовательных вылета и смена калибровки.",
    ),
    (
        "Что происходит при потере связи?",
        "Сценарий C6: подсветка выключается, исполнитель возвращается на базу. "
        "При потере локализации — аварийная посадка. Просроченная карта или потеря "
        "связи не продолжают миссию «на удаче».",
    ),
    (
        "Экономия 118 200 ₽ — это реальные деньги?",
        "Нет, это расчётная модель кейса при заданных ставках и доле целей 20 %. "
        "Она не включает капитальные затраты, труд оператора, погоду и качество "
        "результата. Но модель показывает границу: ниже 64,8 % целей адресная "
        "схема дешевле сплошной.",
    ),
    (
        "Симулятор вообще что-то доказывает?",
        "Он доказывает логику, отказы и целостность цепочки, а не поведение на поле. "
        "Зрение не зависит от автопилота, поэтому код готов к переносу на борт. "
        "Физические полёты — следующий этап, и мы это не выдаём за сделанное.",
    ),
    (
        "Что дальше?",
        "Интеграция с конкретным дроном: камера вниз со стабилизацией, команды "
        "взлёта, полёта и посадки, управление LED. Затем — уточнение порога 30 мм "
        "на железе, натурные отказы связи и более сложные раскладки целей.",
    ),
]

NUMBERS: list[tuple[str, str]] = [
    ("Полнота", "6 из 6 допустимых целей; 6 из 6 подтверждено; 0 ошибочных назначений"),
    ("Точность", "10,7 мм в среднем, 18,1 мм максимум при лимите 70 мм"),
    ("Калибровка", "0,05 мм на независимых контрольных точках; порог 30 мм"),
    ("Время", "разведка 54,6 с, CV 0,69 с, исполнитель 43,4 с, цикл 98,7 с"),
    ("Маршрут", "9,3 м, 44 с, обход запретной зоны с запасом 0,23 м"),
    ("Подсветка", "6 включений, максимальное отклонение 18 мм"),
    ("Экономика", "216 000 → 97 800 ₽; экономия 118 200 ₽ (54,7 %); порог 64,8 %"),
    ("Стенд", "8 из 8 сценариев C1–C8 — PASS"),
]


# --------------------------------------------------------------------------- #
# low level helpers
# --------------------------------------------------------------------------- #
def set_run_font(run, size: int = BODY_SIZE, bold: bool | None = None,
                 italic: bool | None = None, color: RGBColor | None = None):
    run.font.name = BODY_FONT
    run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if color is not None:
        run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), BODY_FONT)
    lang = rpr.find(qn("w:lang"))
    if lang is None:
        lang = OxmlElement("w:lang")
        rpr.append(lang)
    lang.set(qn("w:val"), "ru-RU")
    lang.set(qn("w:cs"), "ru-RU")


def shade_cell(cell, fill: str):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def left_border(paragraph, color: str = "E03C8B", size: int = 12,
                space: int = 8):
    p_pr = paragraph._p.get_or_add_pPr()
    p_bdr = OxmlElement("w:pBdr")
    left = OxmlElement("w:left")
    left.set(qn("w:val"), "single")
    left.set(qn("w:sz"), str(size))
    left.set(qn("w:space"), str(space))
    left.set(qn("w:color"), color)
    p_bdr.append(left)
    p_pr.insert_element_before(
        p_bdr, "w:shd", "w:tabs", "w:suppressAutoHyphens", "w:kinsoku",
        "w:wordWrap", "w:overflowPunct", "w:topLinePunct", "w:autoSpaceDE",
        "w:autoSpaceDN", "w:bidi", "w:adjustRightInd", "w:snapToGrid",
        "w:spacing", "w:ind", "w:contextualSpacing", "w:mirrorIndents",
        "w:suppressOverlap", "w:jc", "w:textDirection", "w:textAlignment",
        "w:textboxTightWrap", "w:outlineLvl", "w:divId", "w:cnfStyle",
        "w:rPr", "w:sectPr", "w:pPrChange")


def repeat_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:tblHeader")
    el.set(qn("w:val"), "true")
    tr_pr.append(el)


def no_split(row):
    tr_pr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:cantSplit")
    el.set(qn("w:val"), "true")
    tr_pr.append(el)


def cell_margins(table, top=60, bottom=60, left=110, right=110):
    tbl_pr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for side, value in (("top", top), ("left", left),
                        ("bottom", bottom), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")
        mar.append(node)
    look = tbl_pr.find(qn("w:tblLook"))
    if look is not None:
        look.addprevious(mar)
    else:
        tbl_pr.append(mar)


def set_table_width(table, widths: list[float]):
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.insert(0, tbl_w)
    total = int(round(sum(widths) * 567))
    tbl_w.set(qn("w:type"), "dxa")
    tbl_w.set(qn("w:w"), str(total))
    for index, width in enumerate(widths):
        table.columns[index].width = Cm(width)


def add_field(paragraph, instruction: str, placeholder: str = "", size: int = 9):
    run = paragraph.add_run()
    set_run_font(run, size=size)
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = instruction
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instr)
    run._r.append(sep)
    if placeholder:
        text_run = paragraph.add_run(placeholder)
        set_run_font(text_run, size=size)
    tail = paragraph.add_run()
    set_run_font(tail, size=size)
    tail._r.append(end)


def nbsp_digits(text: str) -> str:
    """Keep digit groups such as ``216 000`` on one line."""
    return re.sub(r"(?<=\d) (?=\d{3}(?!\d))", "\u00a0", text)


# --------------------------------------------------------------------------- #
# document setup
# --------------------------------------------------------------------------- #
def setup(document: Document):
    section = document.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(1.5)

    normal = document.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(BODY_SIZE)
    rpr = normal.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), BODY_FONT)
    pf = normal.paragraph_format
    pf.line_spacing = 1.5
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.first_line_indent = Cm(1.25)
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.widow_control = True

    for name, size, before, after in (("Heading 1", 16, 6, 12),
                                      ("Heading 2", 14, 12, 6)):
        style = document.styles[name]
        style.font.name = BODY_FONT
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = INK
        s_rpr = style.element.get_or_add_rPr()
        s_rfonts = s_rpr.find(qn("w:rFonts"))
        if s_rfonts is None:
            s_rfonts = OxmlElement("w:rFonts")
            s_rpr.append(s_rfonts)
        for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            s_rfonts.set(qn(attr), BODY_FONT)
        s_pf = style.paragraph_format
        s_pf.first_line_indent = Cm(0)
        s_pf.space_before = Pt(before)
        s_pf.space_after = Pt(after)
        s_pf.line_spacing = 1.5
        s_pf.keep_with_next = True
        s_pf.alignment = WD_ALIGN_PARAGRAPH.LEFT

    footer = section.footer
    paragraph = footer.paragraphs[0]
    paragraph.paragraph_format.first_line_indent = Cm(0)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    left = paragraph.add_run("Агрокидсы · АТ11-2 · речь на защиту · стр. ")
    set_run_font(left, size=9, color=MUTED)
    add_field(paragraph, " PAGE ", "1", size=9)

    settings = document.settings.element
    update = OxmlElement("w:updateFields")
    update.set(qn("w:val"), "true")
    settings.append(update)


# --------------------------------------------------------------------------- #
# text helpers
# --------------------------------------------------------------------------- #
INLINE = re.compile(r"(\*\*[^*]+\*\*)")


def add_inline(paragraph, text: str, size: int = BODY_SIZE,
               color: RGBColor | None = None, base_bold: bool = False):
    text = nbsp_digits(text)
    for chunk in INLINE.split(text):
        if not chunk:
            continue
        if chunk.startswith("**") and chunk.endswith("**") and len(chunk) > 4:
            run = paragraph.add_run(chunk[2:-2])
            set_run_font(run, size=size, bold=True, color=color)
        else:
            run = paragraph.add_run(chunk)
            set_run_font(run, size=size, bold=base_bold, color=color)


def add_body(document: Document, text: str, space_before: int = 0):
    paragraph = document.add_paragraph()
    pf = paragraph.paragraph_format
    pf.first_line_indent = Cm(1.25)
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(4)
    pf.line_spacing = 1.5
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.keep_together = True
    add_inline(paragraph, text)
    return paragraph


def add_heading(document: Document, text: str, level: int = 1):
    paragraph = document.add_paragraph(style=f"Heading {level}")
    run = paragraph.add_run(text)
    set_run_font(run, size={1: 16, 2: 14}[level], bold=True, color=INK)
    return paragraph


def add_marker(document: Document, slide: int, title: str,
               timecode: str, first: bool = False):
    paragraph = document.add_paragraph()
    pf = paragraph.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.left_indent = Cm(0.32)
    pf.space_before = Pt(0 if first else 14)
    pf.space_after = Pt(6)
    pf.line_spacing = 1.0
    pf.keep_with_next = True
    pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = paragraph.add_run(f"СЛАЙД {slide}  ·  {timecode}  ·  {title}")
    set_run_font(run, size=10, bold=True, color=NAVY)
    left_border(paragraph)


def build_table(document: Document, header: list[str], rows: list[list[str]],
                widths: list[float], size: int = 12, zebra: bool = True,
                first_col_bold: bool = False, padding: int = 60):
    table = document.add_table(rows=1, cols=len(header))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    cell_margins(table, top=padding, bottom=padding)
    set_table_width(table, widths)

    head = table.rows[0]
    repeat_header(head)
    no_split(head)
    for index, text in enumerate(header):
        cell = head.cells[index]
        cell.width = Cm(widths[index])
        paragraph = cell.paragraphs[0]
        pf = paragraph.paragraph_format
        pf.first_line_indent = Cm(0)
        pf.line_spacing = 1.0
        pf.space_before = Pt(2)
        pf.space_after = Pt(2)
        pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
        add_inline(paragraph, text, size=size, color=NAVY, base_bold=True)
        shade_cell(cell, CARD)

    for row_index, values in enumerate(rows):
        row = table.add_row()
        no_split(row)
        for index, text in enumerate(values):
            cell = row.cells[index]
            cell.width = Cm(widths[index])
            paragraph = cell.paragraphs[0]
            pf = paragraph.paragraph_format
            pf.first_line_indent = Cm(0)
            pf.line_spacing = 1.0
            pf.space_before = Pt(2)
            pf.space_after = Pt(2)
            pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
            add_inline(paragraph, text, size=size,
                       base_bold=(first_col_bold and index == 0))
            if zebra and row_index % 2 == 1:
                shade_cell(cell, "F7F9FD")
    return table


def fmt_time(seconds: int) -> str:
    return f"{seconds // 60}:{seconds % 60:02d}"


def word_count(text: str) -> int:
    return len(re.sub(r"\*\*", "", text).split())


def plural_words(number: int) -> str:
    tail = number % 100
    if 11 <= tail <= 14:
        return "слов"
    last = number % 10
    if last == 1:
        return "слово"
    if last in (2, 3, 4):
        return "слова"
    return "слов"


# --------------------------------------------------------------------------- #
# document content
# --------------------------------------------------------------------------- #
def build():
    document = Document()
    setup(document)
    document.core_properties.title = "Речь на защиту: Агрокидсы, АТ11-2"
    document.core_properties.author = "Команда «Агрокидсы»"
    document.core_properties.subject = "Шестиминутная речь по проекту"
    document.core_properties.comments = (
        "Текст согласован с презентацией «АТ11-1 д.pptx» и технической запиской.")

    total_words = sum(word_count(p) for _, _, _, paras in SPEECH for p in paras)
    speech_seconds = sum(item[2] for item in SPEECH)

    # ---- title block -------------------------------------------------------
    label = document.add_paragraph()
    label.paragraph_format.first_line_indent = Cm(0)
    label.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    label.paragraph_format.space_before = Pt(8)
    label.paragraph_format.space_after = Pt(4)
    run = label.add_run("РЕЧЬ НА ЗАЩИТУ  ·  6 МИНУТ")
    set_run_font(run, size=11, bold=True, color=PINK)

    title = document.add_paragraph()
    title.paragraph_format.first_line_indent = Cm(0)
    title.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(4)
    title.paragraph_format.line_spacing = 1.15
    run = title.add_run("Разведка → карта → адресная операция")
    set_run_font(run, size=20, bold=True, color=NAVY)

    subtitle = document.add_paragraph()
    subtitle.paragraph_format.first_line_indent = Cm(0)
    subtitle.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_after = Pt(12)
    run = subtitle.add_run("Единая цепочка взаимодействия двух БПЛА")
    set_run_font(run, size=14, italic=True, color=INK)

    meta = document.add_paragraph()
    meta.paragraph_format.first_line_indent = Cm(0)
    meta.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta.paragraph_format.space_after = Pt(2)
    run = meta.add_run("Команда «Агрокидсы»  ·  АТ11-2  ·  2026")
    set_run_font(run, size=12, color=MUTED)

    volume = document.add_paragraph()
    volume.paragraph_format.first_line_indent = Cm(0)
    volume.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    volume.paragraph_format.space_after = Pt(10)
    run = volume.add_run(
        f"{total_words} {plural_words(total_words)}  ·  темп 120–130 слов/мин  ·  "
        "12 слайдов из 14")
    set_run_font(run, size=11, color=MUTED)

    # ---- timing ------------------------------------------------------------
    add_heading(document, "Тайминг", 1)

    intro = document.add_paragraph()
    intro.paragraph_format.first_line_indent = Cm(0)
    intro.paragraph_format.space_after = Pt(8)
    intro.paragraph_format.line_spacing = 1.3
    add_inline(
        intro,
        "Время в таблице — ориентир для темпа 120–130 слов в минуту. "
        "Маркеры в тексте повторяют эти же границы, поэтому на репетиции "
        "достаточно сверяться со слайдом, а не с часами.",
        size=12, color=INK)

    rows = []
    cursor = 0
    for slide, title_text, seconds, _ in SPEECH:
        rows.append([str(slide), f"{fmt_time(cursor)}–{fmt_time(cursor + seconds)}",
                     title_text, str(seconds)])
        cursor += seconds
    reserve = 360 - speech_seconds
    if reserve > 0:
        rows.append(["—", f"{fmt_time(cursor)}–6:00", "Резерв на паузы и переходы",
                     str(reserve)])
    build_table(document, ["Слайд", "Время", "Блок речи", "Сек."],
                rows, [1.6, 3.0, 10.4, 1.8], size=11,
                first_col_bold=True, padding=30)

    # ---- delivery rules ----------------------------------------------------
    add_heading(document, "Три правила подачи", 2)
    rules = [
        "**Числа — с паузой.** После «216 000», «97 800» и «118 200» держите "
        "секунду: это главный контраст выступления.",
        "**Слайд — доказательство, речь — смысл.** Не пересказывайте подписи; "
        "называйте вывод, который из них следует.",
        "**Отстали — сокращайте, не ускоряйтесь.** На слайде 5 оставьте только "
        "«216 000 → 97 800 → 118 200», на слайде 9 назовите шаги без пояснений, "
        "на слайде 10 — три сценария вместо восьми.",
    ]
    for text in rules:
        paragraph = document.add_paragraph(style="List Bullet")
        paragraph.paragraph_format.first_line_indent = Cm(0)
        paragraph.paragraph_format.left_indent = Cm(0.9)
        paragraph.paragraph_format.space_after = Pt(4)
        paragraph.paragraph_format.line_spacing = 1.2
        paragraph.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
        add_inline(paragraph, text, size=11, color=INK)

    document.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # ---- speech ------------------------------------------------------------
    add_heading(document, "Текст речи", 1)

    cursor = 0
    first = True
    for slide, title_text, seconds, paragraphs in SPEECH:
        timecode = f"{fmt_time(cursor)}–{fmt_time(cursor + seconds)}"
        add_marker(document, slide, title_text, timecode, first=first)
        first = False
        for paragraph_text in paragraphs:
            add_body(document, paragraph_text)
        cursor += seconds

    document.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # ---- Q&A ---------------------------------------------------------------
    add_heading(document, "Если спросят: короткие ответы", 1)
    hint = document.add_paragraph()
    hint.paragraph_format.first_line_indent = Cm(0)
    hint.paragraph_format.space_after = Pt(8)
    hint.paragraph_format.line_spacing = 1.3
    hint.paragraph_format.keep_with_next = True
    add_inline(hint, "Отвечайте одним тезисом и одним подтверждением. Если вопрос "
                     "выходит за рамки работы — так и скажите: «это следующий этап, "
                     "в текущих испытаниях не проверялось».",
               size=12, color=INK)
    build_table(document, ["Вопрос", "Ответ"], [list(row) for row in QA],
                [5.4, 11.6], size=11, first_col_bold=True)

    document.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # ---- numbers cheat sheet ----------------------------------------------
    add_heading(document, "Шпаргалка по числам", 1)
    hint = document.add_paragraph()
    hint.paragraph_format.first_line_indent = Cm(0)
    hint.paragraph_format.space_after = Pt(8)
    hint.paragraph_format.line_spacing = 1.3
    add_inline(hint, "Если число не вспоминается — назовите порядок и вывод, "
                     "а точное значение оставьте на слайде. Не исправляйте себя "
                     "вслух: одна оговорка дешевле, чем потеря темпа.",
               size=12, color=INK)
    build_table(document, ["Что", "Как звучит"], [list(row) for row in NUMBERS],
                [3.4, 13.6], size=11, first_col_bold=True)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    document.save(OUTPUT)

    print(f"saved: {OUTPUT}")
    print(f"words: {total_words}, speech: {fmt_time(speech_seconds)}, "
          f"reserve: {reserve} s, slides: {len(SPEECH)}")
    for slide, title_text, seconds, paragraphs in SPEECH:
        count = sum(word_count(p) for p in paragraphs)
        print(f"  slide {slide:>2}: {count:>3} words, {seconds:>2} s, "
              f"{count / max(seconds, 1) * 60:>5.1f} wpm")


if __name__ == "__main__":
    build()
