#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Сделать DOCX-версии документов папки «финал документы» и папку «00_Для_жюри».

Использует тот же рендерер markdown → DOCX, что и остальные документы
проекта (``tools/build_note.py``): Times New Roman 14 pt, таблицы, кодовые
блоки, титульные страницы, номера страниц.

Запуск (обычно вызывается из tools/build_delivery_folder.py):
    .venv\\Scripts\\python.exe tools\\build_delivery_docx.py
"""
from __future__ import annotations

import io
import math
import re
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docx.shared import Cm, Pt  # noqa: E402

from tools import build_note as note  # noqa: E402


# --------------------------------------------------------------------------- #
# Вспомогательные функции
# --------------------------------------------------------------------------- #
def _add_code_adaptive(document, lines: list[str]) -> None:
    widest = max((len(line) for line in lines), default=0)
    size = 11 if widest <= 80 else (9 if widest <= 120 else 7.5)
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.first_line_indent = Cm(0)
    paragraph.paragraph_format.left_indent = Cm(0.6)
    paragraph.paragraph_format.line_spacing = 1.0
    paragraph.paragraph_format.space_before = Pt(6)
    paragraph.paragraph_format.space_after = Pt(6)
    note.shade(paragraph, "F4F4F4")
    for index, line in enumerate(lines):
        run = paragraph.add_run(line)
        note.set_run_font(run, name=note.CODE_FONT, size=size)
        if index < len(lines) - 1:
            run.add_break()


def _clean_markdown(text: str) -> str:
    """Подготовить markdown к рендереру build_note."""
    out: list[str] = []
    in_code = False
    for raw in text.splitlines():
        line = raw.rstrip("\n")
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            out.append(stripped)
            continue
        if in_code:
            out.append(line)
            continue
        if re.fullmatch(r"\s*-{3,}\s*", line) or re.fullmatch(r"\s*\*{3,}\s*", line):
            out.append("")
            continue
        s = line.lstrip()
        if s.startswith("> "):
            line = line[:len(line) - len(s)] + s[2:]
        elif s == ">":
            line = ""
        line = line.replace("- [ ] ", "- ☐ ").replace("- [x] ", "- ☑ ")
        line = line.replace("[x] **", "☑ **").replace("[ ] **", "☐ **")
        # В заголовках рендерер не разбирает inline-разметку — снимаем её.
        if re.match(r"^\s*#{1,6}\s", line):
            line = line.replace("`", "").replace("**", "")
        # Внутри **...** рендерер не разбирает `...` — убираем обратные кавычки.
        line = re.sub(r"\*\*(.+?)\*\*",
                      lambda m: "**" + m.group(1).replace("`", "") + "**", line)
        out.append(line)
    return "\n".join(out) + "\n"


def _max_table_cols(text: str) -> int:
    best = 0
    in_code = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code or not line.strip().startswith("|"):
            continue
        cells = line.strip().strip("|").split("|")
        if all(re.fullmatch(r"\s*:?-{2,}:?\s*", c) for c in cells):
            continue
        best = max(best, len(cells))
    return best


_ORIGINAL_ADD_INLINE = note.add_inline


def _add_inline(paragraph, text: str, size: int = note.BODY_SIZE,
                base_bold: bool = False, base_italic: bool = False):
    text = re.sub(r"\*\*(.+?)\*\*",
                  lambda m: "**" + m.group(1).replace("`", "") + "**", text)
    return _ORIGINAL_ADD_INLINE(paragraph, text, size=size,
                                base_bold=base_bold, base_italic=base_italic)


def _reset_note() -> None:
    note.figure_counter = 0
    note.table_counter = 0
    note.FIGURES = {}
    note.TABLES = {}
    note.PROTOCOL_INFO = ""
    note.add_code = _add_code_adaptive
    note.add_inline = _add_inline


def render_markdown(text: str, out_path: Path, table_size: float | None = None) -> Path:
    text = _clean_markdown(text)
    _reset_note()
    if table_size is None:
        cols = _max_table_cols(text)
        if cols >= 10:
            table_size = 8.5
        elif cols >= 8:
            table_size = 9.5
        elif cols >= 6:
            table_size = 10.5
        else:
            table_size = note.TABLE_SIZE
    note.TABLE_SIZE = table_size
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="bpla_docx_") as td:
        src = Path(td) / "document.md"
        src.write_text(text, encoding="utf-8")
        note.SOURCE = src
        note.OUTPUT = out_path
        with redirect_stdout(io.StringIO()):
            note.build()
    return out_path


def cover(title: str, subtitle: str, lines: list[str] | None = None) -> str:
    lines = lines or []
    parts = ["[COVER]", f"@BIG: {title}", f"@MID: {subtitle}", "@SPACE"]
    for line in lines:
        parts.append(f"@SMALL: {line}")
    parts.append("@SMALL: Агрокидсы · 17 декабря 2026")
    parts.extend(["[/COVER]", "[PAGEBREAK]"])
    return "\n".join(parts) + "\n"


# --------------------------------------------------------------------------- #
# Контактный лист кадров
# --------------------------------------------------------------------------- #
def _font(size: int):
    for candidate in (ROOT / "fonts" / "arial.ttf", Path(r"C:\Windows\Fonts\arial.ttf")):
        if candidate.is_file():
            try:
                return ImageFont.truetype(str(candidate), size)
            except OSError:
                pass
    return ImageFont.load_default()


def make_frames_contact_sheet(out_path: Path) -> Path | None:
    frames_dir = (out_path.parent.parent / "01_Материалы_поля" / "Кадры"
                  / "Реальный_полёт_2026-12-17_14-09")
    if not frames_dir.is_dir():
        return None
    names = ["calib"] + [f"f{i:03d}" for i in range(1, 10)]
    images = [(name, frames_dir / f"{name}.png") for name in names
              if (frames_dir / f"{name}.png").is_file()]
    if not images:
        return None
    cols = 3
    rows = math.ceil(len(images) / cols)
    thumb_w, thumb_h = 360, 270
    cap_h = 34
    pad = 22
    header_h = 58
    width = pad + cols * (thumb_w + pad)
    height = header_h + rows * (thumb_h + cap_h + pad) + pad
    canvas = Image.new("RGB", (width, height), "#ffffff")
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 16),
              "Реальная разведка 17.12.2026 (14:09 UTC): calib + f001…f009",
              fill="#111111", font=_font(27))
    for idx, (name, path) in enumerate(images):
        row, col = divmod(idx, cols)
        x = pad + col * (thumb_w + pad)
        y = header_h + row * (thumb_h + cap_h + pad)
        try:
            im = Image.open(path).convert("RGB")
            im.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
            canvas.paste(im, (x + (thumb_w - im.width) // 2, y + (thumb_h - im.height) // 2))
        except Exception:
            draw.rectangle([x, y, x + thumb_w, y + thumb_h], outline="#c62828", width=2)
        draw.rectangle([x, y, x + thumb_w, y + thumb_h], outline="#555555", width=1)
        caption = "калибровка (1.50; 1.00), h=1.25 м" if name == "calib" else f"кадр {name}.png"
        draw.text((x + 4, y + thumb_h + 6), caption, fill="#222222", font=_font(18))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


# --------------------------------------------------------------------------- #
# Специальный объединённый документ по реальному полёту
# --------------------------------------------------------------------------- #
def build_real_flight_doc(out_dir: Path) -> Path:
    pkg = out_dir.parent
    field = pkg / "01_Материалы_поля"
    maps = field / "Карты"
    routes = field / "Маршруты"
    contact = out_dir / "Кадры_реального_полёта_контактный_лист.png"

    def abs_posix(p: Path | None) -> str:
        return p.resolve().as_posix() if p is not None else ""

    md = f"""# Материалы реального полёта (17.12.2026)

Здесь собраны материалы технических полётов на печатном поле 3 × 3 м
(профиль `final_3x3`): кадры, обе карты, маршруты, параметры привязки и
журналы операций. Полные исходные файлы лежат в `01_Материалы_поля/`.

## 1. Основной прогон

| Этап | Идентификатор | Результат |
|---|---|---|
| Разведка | `real_recon_20261217_140933_198428` | 10 кадров (`calib` + `f001…f009`), 10 объектов, 41.9 с |
| Миссия | `mission_20261217_141039_360934` | 8 целей (`T01…T08`), 2 отклонено по NFZ (`O09`, `O10`) |
| Исполнение | `real_exec_20261217_141259_441060` | статус `done`: 5 подтверждено, 3 прервано `spot_outside_working_area`, 0 `UNCERTAIN` |

Дополнительно сохранены журналы двух предыдущих прогонов исполнителя:
12:39 — 6/6 подтверждено, затем посадка на месте `stale_localization` (без RTL);
11:46 — 4 подтверждено, 2 заблокировано.

## 2. Кадры реальной разведки

![Контактный лист 10 кадров: калибровочный кадр и кадры f001…f009]({abs_posix(contact if contact.is_file() else None)}, 16.4)

Каждый кадр сопровождается JSON-метаданными (локальная поза, время, sha256).
Полный набор лежит в `01_Материалы_поля/Кадры/Реальный_полёт_2026-12-17_14-09/`.

## 3. Карта наблюдений

![Карта наблюдений: 10 объектов, O09 и O10 в запретной зоне]({abs_posix(maps / 'Карта_наблюдений_2026-12-17_14-09.png')}, 15.5)

## 4. Карта миссии и маршрут исполнителя

![Карта миссии: 8 целей, 2 отклонённых объекта NFZ, маршрут 7.799 м]({abs_posix(maps / 'Карта_миссии_2026-12-17_14-09.png')}, 15.5)

## 5. Маршрут разведки

![Маршрут разведки: 9 точек висения 3 × 3, калибровочная точка, yaw = 0]({abs_posix(routes / 'Маршрут_разведки_9_точек.png')}, 15.5)

## 6. Привязка и калибровка

| Параметр | Разведчик `mini2-7` | Исполнитель `mini-5` |
|---|---|---|
| Точка привязки F | `(0.475; 1.000)` | `(1.500; 1.000)` |
| Origin L→F | `(0.486; 0.973)` | `(1.487; 0.994)` |
| Курс, ° | 0 | 0 |
| `boot_count` | 117 | 50 |
| Остаток после возврата, м | 0.0292 | 0.0143 |
| `saved_at` | 2026-12-17T14:06:38Z | 2026-12-17T14:12:28Z |

Камера разведчика: `fx=897.61`, `fy=899.81`, `cx=539.5`, `cy=359.5`,
`rms=0.339 px`, модель `pinhole_centered_zero_dist`.
Калибровка CV последнего прогона: `tilt_deg=70.0`, `anchored=True`.
Привязка действительна только для текущей загрузки автопилота (`boot_count`);
после выключения или замены батареи её нужно измерять заново.

## 7. Журналы операций

| Прогон | Статус | Итог |
|---|---|---|
| `real_exec_20261217_141259_441060` | `done` | подтверждено 5: T03, T06, T05, T08, T01; прервано 3: T02, T07, T04 (`spot_outside_working_area`); `UNCERTAIN` нет |
| `real_exec_20261217_123938_112978` | `aborted` | подтверждено 6/6 (T01…T06); после миссии `stale_localization`, `abort_mode=land`, без RTL |
| `real_exec_20261217_114643_314195` | `done` | подтверждено 4 (T03, T01, T06, T05); заблокировано 2 (T02, T04) |

"""
    summary = (field / "Сводка_реального_полёта.md").read_text(encoding="utf-8")
    plan_fact = (routes / "План_исполнителя_и_факт_маршрут.md").read_text(encoding="utf-8")
    logs_readme = (field / "Журналы_операций" / "README.md").read_text(encoding="utf-8")
    md = md + summary + "\n\n" + plan_fact + "\n\n" + logs_readme
    md = cover("Материалы реального полёта",
               "Кадры · обе карты · маршруты · привязка · журналы (17.12.2026)",
               ["Технические прогоны Geoscan Pioneer Mini 2",
                "Поле 3 × 3 м, профиль final_3x3"]) + md
    out = out_dir / "01_Материалы_реального_полёта.docx"
    return render_markdown(md, out, table_size=10.5)


# --------------------------------------------------------------------------- #
# Основная сборка DOCX
# --------------------------------------------------------------------------- #
def _readme_name(md: Path, pkg: Path) -> str:
    rel = md.relative_to(pkg)
    parts = rel.parts
    if md.name != "README.md":
        if md.name == "README_репозитория.md":
            return "README_репозитория.docx"
        if md.name == "09_Лист_заказчика.md" and parts[0].startswith("04_"):
            return "Лист_заказчика_АТ11-2.docx"
        return md.with_suffix(".docx").name
    if len(parts) == 1:
        return "Финал_документы_обзор.docx"
    parent = parts[-2]
    if parent.startswith("01_"):
        return "01_Материалы_поля.docx"
    if parent.startswith("02_"):
        return "02_Протокол_и_проверка.docx"
    if parent.startswith("03_"):
        return "03_Код_и_запуск.docx"
    if parent.startswith("04_"):
        return "04_Сравнение_и_заказчик.docx"
    return f"{parent}.docx"


def generate_all(out_dir: Path) -> list[Path]:
    """Создать DOCX рядом со всеми md и папку 00_Для_жюри."""
    out_dir = Path(out_dir)
    pkg = out_dir
    created: list[Path] = []

    # 1. Все markdown-файлы комплекта -> DOCX рядом с исходником
    skip_dirs = {".pytest_cache", "__pycache__", "00_Для_жюри"}
    md_files = []
    for md in sorted(pkg.rglob("*.md")):
        rel_parts = md.relative_to(pkg).parts
        if any(part in skip_dirs for part in rel_parts):
            continue
        md_files.append(md)
    for md in md_files:
        target = md.parent / _readme_name(md, pkg)
        text = md.read_text(encoding="utf-8")
        render_markdown(text, target)
        created.append(target)

    # 2. Папка для жюри
    jury = pkg / "00_Для_жюри"
    jury.mkdir(parents=True, exist_ok=True)
    contact = make_frames_contact_sheet(jury / "Кадры_реального_полёта_контактный_лист.png")

    core = {
        "00_Обзор_комплекта_и_чек-лист.docx": (
            pkg / "README.md",
            cover("Финал документы · АТ11-2",
                  "Состав комплекта и чек-лист для жюри",
                  ["Протокол Ф1–Ф6 · реальный полёт · код · сравнение до/после"]),
            None,
        ),
        "02_Протокол_Ф1-Ф6.docx": (
            pkg / "02_Протокол_и_проверка" / "01_Протокол_Ф1-Ф6.md",
            cover("Протокол Ф1–Ф6",
                  "Стендовые испытания на трёх полях A/B/C",
                  ["6 сценариев · 3 попытки Ф1 · 3 поля"]),
            None,
        ),
        "02_Независимое_подтверждение.docx": (
            pkg / "02_Протокол_и_проверка" / "02_Независимое_подтверждение.md",
            cover("Независимое подтверждение",
                  "Пересчёт по сырым JSON и автономная проверка",
                  ["1780/1780 проверок · без импорта кода симулятора"]),
            None,
        ),
        "03_Таблица_ошибок.docx": (
            pkg / "02_Протокол_и_проверка" / "03_Таблица_ошибок.md",
            cover("Таблица ошибок и бюджет",
                  "Ошибки по участкам, попыткам и полям",
                  ["Бюджет 0.19 м ≤ 0.25 м · запас 0.06 м"]),
            8.5,
        ),
        "03_Инструкция_запуска.docx": (
            pkg / "03_Код_и_запуск" / "05_Инструкция_запуска.md",
            cover("Инструкция запуска",
                  "Симулятор · проверка комплекта · реальный борт",
                  ["Воспроизводимые команды PowerShell"]),
            None,
        ),
        "04_Сравнение_до_после.docx": (
            pkg / "04_Сравнение_и_заказчик" / "04_Сравнение_до_после.md",
            cover("Сравнение «до / после»",
                  "Эксперимент 3.3: 8 → 9 колонок разведки",
                  ["Одна раскладка · Ф2 3/4 → 4/4 · цена +6.4 с"]),
            None,
        ),
        "04_Лист_заказчика.docx": (
            pkg / "04_Сравнение_и_заказчик" / "09_Лист_заказчика.md",
            cover("Лист заказчика · АТ11-2",
                  "Что гарантируется, что не гарантируется, приёмка",
                  ["Стендовый профиль Ф1–Ф6 · поле 6 × 4 м"]),
            None,
        ),
    }
    for name, (src, cov, table_size) in core.items():
        text = cov + src.read_text(encoding="utf-8")
        p = render_markdown(text, jury / name, table_size=table_size)
        created.append(p)

    # 01 — отдельный документ с картинками и вставками
    p = build_real_flight_doc(jury)
    created.append(p)

    # 05 — поле 3×3 + инструкция оператора
    docs_dir = pkg / "03_Код_и_запуск" / "Код" / "docs"
    if (docs_dir / "15_final_field_3x3.md").is_file():
        text15 = (docs_dir / "15_final_field_3x3.md").read_text(encoding="utf-8")
        text16 = (docs_dir / "16_field_manual.md").read_text(encoding="utf-8")
        merged = cover("Поле 3×3 и инструкция оператора",
                       "Геометрия final_3x3 · пошаговый запуск на поле",
                       ["Печатное поле 3 × 3 м · два борта Pioneer Mini 2"]) + \
            text15 + "\n\n" + text16
        p = render_markdown(merged, jury / "05_Поле_3x3_и_оператор.docx")
        created.append(p)

    # Приложение: полная редакция протокола Ф1–Ф6 из docs/08_final_protocol.md
    if (docs_dir / "08_final_protocol.md").is_file():
        text = (docs_dir / "08_final_protocol.md").read_text(encoding="utf-8")
        full = cover("Протокол Ф1–Ф6 · полная редакция",
                     "Очный профиль, критерии, доказательства и границы",
                     ["Приложение к краткому протоколу"]) + text
        p = render_markdown(full, jury / "Приложение_Полный_протокол_Ф1-Ф6.docx")
        created.append(p)
    # Заодно обновим одноимённый DOCX в разделе 02
    full02 = pkg / "02_Протокол_и_проверка" / "Протокол_финальных_испытаний_Ф1-Ф6_АТ11-2.docx"
    if (docs_dir / "08_final_protocol.md").is_file():
        text = (docs_dir / "08_final_protocol.md").read_text(encoding="utf-8")
        render_markdown(text, full02)
        created.append(full02)

    return created


if __name__ == "__main__":
    out = ROOT / "финал документы"
    made = generate_all(out)
    print(f"DOCX создано/обновлено: {len(made)}")
    for p in made:
        print(" ", p.relative_to(out))
