"""Build the three Task 3 DOCX documents from their markdown sources.

Reuses the typography of ``tools/build_note.py`` (the same renderer as the
technical note and the Part B protocol).  Wide ASCII diagrams are set in 9 pt
so they stay inside the page.

Run:  .venv\\Scripts\\python tools\\build_final_docs.py
Out:  docs\\Протокол_финальных_испытаний_Ф1-Ф6_АТ11-2.docx
      docs\\Лист_заказчика_АТ11-2.docx
      docs\\Схема_координаты_и_бюджет_АТ11-2.docx
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docx import Document
from docx.shared import Cm, Pt

from tools import build_note as note

DOCUMENTS = [
    {
        "source": ROOT / "docs" / "08_final_protocol.md",
        "output": ROOT / "docs" / "Протокол_финальных_испытаний_Ф1-Ф6_АТ11-2.docx",
        "title": "Финальные испытания Ф1–Ф6 АТ11-2",
        "subject": ("Очный профиль: три попытки, безопасность при потере "
                    "связи и позиции, доказательства LED и бюджет ошибки"),
    },
    {
        "source": ROOT / "docs" / "09_customer_sheet.md",
        "output": ROOT / "docs" / "Лист_заказчика_АТ11-2.docx",
        "title": "Лист заказчика АТ11-2",
        "subject": "Что гарантируется, что не гарантируется, приёмка",
    },
    {
        "source": ROOT / "docs" / "10_scheme_template.md",
        "output": ROOT / "docs" / "Схема_координаты_и_бюджет_АТ11-2.docx",
        "title": "Схема: две системы координат и бюджет ошибки АТ11-2",
        "subject": "Шаблон рукописной схемы для очной защиты",
    },
]


def add_code(document, lines: list[str]) -> None:
    widest = max((len(line) for line in lines), default=0)
    size = 11 if widest <= 80 else 9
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


def main() -> None:
    note.add_code = add_code
    for item in DOCUMENTS:
        note.SOURCE = item["source"]
        note.OUTPUT = item["output"]
        note.build()

        document = Document(item["output"])
        document.core_properties.title = item["title"]
        document.core_properties.author = "Агрокидсы"
        document.core_properties.subject = item["subject"]
        document.save(item["output"])
        print("saved:", item["output"])


if __name__ == "__main__":
    main()
