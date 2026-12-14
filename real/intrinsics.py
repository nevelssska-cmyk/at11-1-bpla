"""Camera intrinsics and the crop that makes a 3:2 stream a 4:3 analysis frame.

The whole CV pipeline is written for 640x480 (4:3, HFOV 70 deg).  The Pioneer
MAIN camera streams 1080x720 (3:2).  Resizing that straight to 640x480 would
stretch x by 12% and quietly corrupt every pixel-to-metre conversion, so the
frame is centre-cropped to 4:3 first and only then scaled.  The intrinsics are
transformed with the same box.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2


def crop_box(width: int, height: int, out_w: int, out_h: int
             ) -> tuple[int, int, int, int]:
    """Centre crop to the output aspect ratio: ``(x0, y0, w, h)``."""
    target = out_w / out_h
    if width / height >= target:
        cw, ch = int(round(height * target)), height
        return (width - cw) // 2, 0, cw, ch
    cw, ch = width, int(round(width / target))
    return 0, (height - ch) // 2, cw, ch


@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    dist: tuple[float, ...] = field(default_factory=tuple)

    @property
    def f_px(self) -> float:
        return (self.fx + self.fy) / 2.0

    @property
    def hfov_deg(self) -> float:
        return math.degrees(2.0 * math.atan(self.width / (2.0 * self.fx)))

    def crop_resize(self, out_w: int, out_h: int) -> "Intrinsics":
        x0, y0, cw, ch = crop_box(self.width, self.height, out_w, out_h)
        sx, sy = out_w / cw, out_h / ch
        return Intrinsics(self.fx * sx, self.fy * sy,
                          (self.cx - x0) * sx, (self.cy - y0) * sy,
                          out_w, out_h, self.dist)

    def as_dict(self) -> dict:
        return {"fx": self.fx, "fy": self.fy, "cx": self.cx, "cy": self.cy,
                "width": self.width, "height": self.height,
                "dist": list(self.dist), "f_px": self.f_px,
                "hfov_deg": self.hfov_deg}

    @classmethod
    def from_dict(cls, data: dict) -> "Intrinsics":
        return cls(float(data["fx"]), float(data["fy"]),
                   float(data["cx"]), float(data["cy"]),
                   int(data["width"]), int(data["height"]),
                   tuple(float(v) for v in (data.get("dist") or [])))

    @classmethod
    def load(cls, path: str | Path) -> "Intrinsics":
        from shared.contracts import read_json
        return cls.from_dict(read_json(path))

    @classmethod
    def from_opencv_yml(cls, path: str | Path) -> "Intrinsics":
        """Read the ``data.yml`` produced by the OpenCV chessboard sample."""
        storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
        if not storage.isOpened():
            raise ValueError(f"cannot open intrinsics file: {path}")
        try:
            matrix = storage.getNode("camera_matrix").mat()
            dist = storage.getNode("distortion_coefficients").mat()
            width = int(storage.getNode("image_width").real() or 0)
            height = int(storage.getNode("image_height").real() or 0)
        finally:
            storage.release()
        if matrix is None:
            raise ValueError("camera_matrix is missing")
        fx, fy = float(matrix[0, 0]), float(matrix[1, 1])
        cx, cy = float(matrix[0, 2]), float(matrix[1, 2])
        flat = [] if dist is None else [float(v) for v in dist.reshape(-1)]
        return cls(fx, fy, cx, cy, width, height, tuple(flat))
