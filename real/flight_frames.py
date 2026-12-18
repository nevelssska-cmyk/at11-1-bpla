"""A human-friendly copy of the frames taken during a real flight.

The pipeline's own copies stay in ``runs/<run_id>/frames`` and ``state`` —
the CV code expects them there.  This module writes a second copy next to the
project in ``Кадры_полёта/<дата_и_время>/`` with clearly named subfolders, so
the operator can open the folder and look at the pictures without digging
through run artefacts.  A save failure here is only logged: it must never
interrupt the flight or break the pipeline.
"""
from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FLIGHT_FRAMES_DIR = PROJECT_ROOT / "Кадры_полёта"

RECON_KIND = "разведка"
CALIB_KIND = "калибровка"
ALIGN_KIND = "привязка"


class FlightFrames:
    def __init__(self, root: str | Path = FLIGHT_FRAMES_DIR,
                 now: datetime | None = None, logger=print):
        self.root = Path(root)
        self.logger = logger
        stamp = (now or datetime.now()).strftime("%Y-%m-%d_%H-%M-%S")
        target = self.root / stamp
        suffix = 2
        while target.exists():
            target = self.root / f"{stamp}_{suffix}"
            suffix += 1
        target.mkdir(parents=True, exist_ok=True)
        self.dir = target

    def subdir(self, kind: str) -> Path:
        path = self.dir / kind
        path.mkdir(parents=True, exist_ok=True)
        return path

    def save(self, src: str | Path, kind: str,
             name: str | None = None) -> Path | None:
        src = Path(src)
        target = self.dir / kind / (name or src.name)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, target)
            return target
        except OSError as exc:
            self.logger(f"[frames] не удалось сохранить копию {target}: {exc}")
            return None

    def copy_json(self, src_dir: str | Path, kind: str) -> int:
        """Mirror the per-frame metadata written after the image capture."""
        copied = 0
        for path in sorted(Path(src_dir).glob("*.json")):
            if self.save(path, kind) is not None:
                copied += 1
        return copied
