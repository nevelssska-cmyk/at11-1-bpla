"""Frame grabber with the same interface as ``sim.capture.FrameGrabber``.

``ReconRun`` only needs ``arm``/``busy``/``last_path``/``error``/``cancel``.
The real implementation pulls the newest buffered frame, centre-crops 3:2 to
4:3, scales to the analysis size and writes the PNG as bytes (OpenCV's
``imwrite`` fails on Cyrillic paths on Windows, and the project lives under a
Cyrillic OneDrive directory).

A capture is synchronous on purpose.  ``arm`` waits ``settle`` seconds first,
because the mission's own 0.15 s stop is too short for a 100-300 ms Wi-Fi feed:
the frame that arrives at once can still be from the braking phase.  A
background thread would then make "which frame belongs to which pose"
ambiguous.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from real.backend import DroneBackend
from real.intrinsics import crop_box
from shared.world import IMG_H, IMG_W


def prepare_frame(frame: np.ndarray, out_w: int = IMG_W,
                  out_h: int = IMG_H) -> np.ndarray:
    """Centre-crop to the output aspect, then scale.  Never stretch."""
    height, width = frame.shape[:2]
    x0, y0, cw, ch = crop_box(width, height, out_w, out_h)
    cropped = frame[y0:y0 + ch, x0:x0 + cw]
    interpolation = cv2.INTER_AREA if cw >= out_w else cv2.INTER_LINEAR
    return cv2.resize(cropped, (out_w, out_h), interpolation=interpolation)


class RealFrameGrabber:
    def __init__(self, backend: DroneBackend, *, width: int = IMG_W,
                 height: int = IMG_H, timeout: float = 2.5,
                 settle: float = 0.8, logger=print):
        self.backend = backend
        self.width = int(width)
        self.height = int(height)
        self.timeout = float(timeout)
        # The mission stops for 0.15 s; over Wi-Fi the frame that arrives then
        # may still be from the braking phase, 100-300 ms old.  Waiting almost a
        # second costs time but removes motion blur and pose/frame mismatch.
        self.settle = max(0.0, float(settle))
        self.logger = logger
        self.busy = False
        self.armed = False
        self.last_path: Path | None = None
        self.last_meta: dict | None = None
        self.error: str | None = None

    def arm(self, pose: dict, path: str | Path) -> bool:
        if self.busy:
            return False
        self.busy = True
        self.armed = True
        self.error = None
        self.last_path = None
        self.last_meta = None
        target = Path(path)
        try:
            if self.settle:
                time.sleep(self.settle)
            frame = self.backend.grab_frame(timeout=self.timeout)
            if frame is None:
                raise RuntimeError("камера не отдала кадр")
            image = prepare_frame(frame, self.width, self.height)
            target.parent.mkdir(parents=True, exist_ok=True)
            ok, buffer = cv2.imencode(".png", image)
            if not ok:
                raise RuntimeError("не удалось закодировать PNG")
            target.write_bytes(buffer.tobytes())
            self.last_path = target
            self.last_meta = {
                "pose_f": dict(pose),
                "source_size": [int(frame.shape[1]), int(frame.shape[0])],
                "analysis_size": [self.width, self.height],
                "crop_box": list(crop_box(frame.shape[1], frame.shape[0],
                                          self.width, self.height)),
            }
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            self.busy = False
            self.armed = False
        return True

    def update(self) -> None:
        """Nothing to poll: ``arm`` already finished the capture."""

    def cancel(self) -> None:
        self.armed = False
        self.busy = False
