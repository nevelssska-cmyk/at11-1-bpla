"""Render a PPTX to PNG through R7-Office (x2t) for visual QA.

The deck's Aptos/Segoe UI text is replaced by Arial only in the temporary
preview copy, because the converter's font map does not know Aptos.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import pypdfium2 as pdfium

X2T = Path(r"C:\Program Files\R7-Office\Editors-2026.1.2\converter\x2t.exe")
FONTS = Path(r"C:\Users\nevel\AppData\Local\R7-Office\Editors\data\fonts")


def make_preview(src: Path, dst: Path):
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename.startswith(("ppt/slides/", "ppt/slideLayouts/",
                                         "ppt/slideMasters/", "ppt/theme/")) and item.filename.endswith(".xml"):
                text = data.decode("utf-8")
                text = re.sub(r'typeface="(?!\+)[^"]*"', 'typeface="Arial"', text)
                data = text.encode("utf-8")
            zout.writestr(item, data)


def render(src: Path, pages: list[int], outdir: Path):
    outdir.mkdir(parents=True, exist_ok=True)
    preview = outdir / "preview.pptx"
    make_preview(src, preview)
    pdf = outdir / "preview.pdf"
    subprocess.run([str(X2T), str(preview), str(pdf), str(FONTS)], check=True)
    doc = pdfium.PdfDocument(str(pdf))
    paths = []
    for n in pages:
        img = doc[n - 1].render(scale=2.0).to_pil()
        p = outdir / f"slide{n}.png"
        img.save(p)
        paths.append(p)
    return paths


if __name__ == "__main__":
    src = Path(sys.argv[1])
    pages = [int(x) for x in sys.argv[2:]] or [9]
    out = Path(tempfile.gettempdir()) / "deck_preview"
    for p in render(src, pages, out):
        print(p)
