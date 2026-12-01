# -*- coding: utf-8 -*-
"""Unicode-safe image I/O.

``cv2.imread``/``cv2.imwrite`` on Windows pass the path to the C++ layer as a
narrow byte string, so any non-ASCII folder (``Финал_АТ11-2``, a Russian user
name, ``Рабочий стол``) silently fails.  Going through ``numpy``/``tofile``
keeps the path in Python and works everywhere.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_image(path: str | Path, flags: int = cv2.IMREAD_COLOR):
    """Read an image from a path that may contain non-ASCII characters."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def write_image(path: str | Path, image, params: list[int] | None = None) -> bool:
    """Write an image to a path that may contain non-ASCII characters."""
    extension = Path(path).suffix or ".png"
    ok, buffer = cv2.imencode(extension, image, params or [])
    if not ok:
        return False
    buffer.tofile(str(path))
    return True
