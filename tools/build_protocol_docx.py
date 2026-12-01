"""Build the Part B protocol DOCX from ``docs/06_test_protocol.md``.

The markdown renderer is reused from ``tools/build_note.py`` so the protocol
keeps the same typography as the technical note.  The only difference is the
monospace block size: the ASCII interface diagram is wider than a normal code
line, so wide blocks are set in 9 pt to stay inside the page.

Run:  .venv\\Scripts\\python tools\\build_protocol_docx.py
Out:  docs\\Протокол_испытаний_Часть_Б_АТ11-2.docx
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

SOURCE = ROOT / "docs" / "06_test_protocol.md"
OUTPUT = ROOT / "docs" / "Протокол_испытаний_Часть_Б_АТ11-2.docx"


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
    note.SOURCE = SOURCE
    note.OUTPUT = OUTPUT
    note.add_code = add_code
    note.build()

    document = Document(OUTPUT)
    document.core_properties.title = "Часть Б. Протокол испытаний АТ11-2"
    document.core_properties.author = "Агрокидсы"
    document.core_properties.subject = (
        "Запуск, версии библиотек, интерфейсы, калибровка, "
        "предполётные проверки и действия оператора"
    )
    document.save(OUTPUT)
    print("saved:", OUTPUT)


if __name__ == "__main__":
    main()
