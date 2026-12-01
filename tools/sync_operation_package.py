# -*- coding: utf-8 -*-
"""Refresh the standalone operations package ``Часть_Б_эксплуатация``.

Copies the current protocol documents, DOCX builds, layout fixtures and the
final-profile code/tests into the package so it can be submitted or printed on
its own.  The root repository stays the working source.

Run:  .venv\\Scripts\\python tools\\sync_operation_package.py
"""
from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "Часть_Б_эксплуатация"

FILES = [
    "docs/06_test_protocol.md",
    "docs/08_final_protocol.md",
    "docs/09_customer_sheet.md",
    "docs/10_scheme_template.md",
    "docs/Протокол_испытаний_Часть_Б_АТ11-2.docx",
    "docs/Протокол_финальных_испытаний_Ф1-Ф6_АТ11-2.docx",
    "docs/Лист_заказчика_АТ11-2.docx",
    "docs/Схема_координаты_и_бюджет_АТ11-2.docx",
    "docs/Техническая_записка_Агрокидсы_АТ11-2.docx",
    "sim/recon.py",
    "sim/executor.py",
    "sim/app.py",
    "sim/scenario.py",
    "tests/final_cases.py",
    "tests/bench.py",
    "tests/cases.py",
    "tests/report.py",
    "tests/test_final_profile.py",
    "tools/build_final_docs.py",
]


def main() -> None:
    for rel in FILES:
        source = ROOT / rel
        if not source.exists():
            print("MISSING:", rel)
            continue
        target = PKG / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        print("copied:", rel)
    layouts = ROOT / "data" / "layouts"
    target_layouts = PKG / "data" / "layouts"
    target_layouts.mkdir(parents=True, exist_ok=True)
    for source in sorted(layouts.glob("*.json")):
        shutil.copy2(source, target_layouts / source.name)
        print("copied:", source.name)


if __name__ == "__main__":
    main()
