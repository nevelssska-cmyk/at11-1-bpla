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

import shutil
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
                 settle: float = 0.45, logger=print,
                 mirror_dir: str | Path | None = None):
        self.backend = backend
        self.width = int(width)
        self.height = int(height)
        self.timeout = float(timeout)
        # Optional second copy for the operator (Кадры_полёта/...).  Written
        # right after the run frame, so it survives an aborted flight.
        self.mirror_dir = Path(mirror_dir) if mirror_dir is not None else None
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
        self._burst_frame = None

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
            self._burst_frame = None
            if self.settle:
                self._wait_until_still()
            frame = self._burst_frame
            if frame is None:
                frame = self.backend.grab_frame(timeout=self.timeout)
            if frame is None:
                raise RuntimeError("камера не отдала кадр")
            image = prepare_frame(frame, self.width, self.height)
            target.parent.mkdir(parents=True, exist_ok=True)
            ok, buffer = cv2.imencode(".png", image)
            if not ok:
                raise RuntimeError("не удалось закодировать PNG")
            target.write_bytes(buffer.tobytes())
            if self.mirror_dir is not None:
                try:
                    self.mirror_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(target, self.mirror_dir / target.name)
                except OSError as exc:
                    self.logger(f"[grabber] не удалось сохранить копию кадра: {exc}")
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

    def _wait_until_still(self) -> None:
        """Wait until the aircraft is really stationary, not just within 15 cm.

        The controller's ``settled`` flag only checks the distance to the
        waypoint.  At 0.4 m/s the aircraft can pass through that 15 cm ball and
        still be moving; photographing it then blurs the frame (``f008`` in the
        first real recon) and makes the stored pose disagree with the image.
        Wait at least ``settle`` seconds and require the local pose to stay
        within a couple of centimetres for ``stable_hold`` seconds.
        """
        started = time.monotonic()
        hold_need = 0.40
        pos_tol = 0.025
        alt_tol = 0.025
        yaw_tol = 1.5
        max_wait = 10.0
        anchor = None
        anchor_at = 0.0
        last_log = 0.0
        last_hold = 0.0
        while True:
            now = time.monotonic()
            try:
                snap = self.backend.snapshot()
                pose = snap.pose
            except Exception:
                pose = None
            if pose is not None:
                if anchor is None:
                    anchor = pose
                    anchor_at = now
                moved = ((pose.x - anchor.x) ** 2 + (pose.y - anchor.y) ** 2) ** 0.5
                dalt = abs(pose.alt_m - anchor.alt_m)
                dyaw = abs((pose.yaw_deg - anchor.yaw_deg + 180.0) % 360.0 - 180.0)
                if moved > pos_tol or dalt > alt_tol or dyaw > yaw_tol:
                    anchor = pose
                    anchor_at = now
                if (now - started >= self.settle
                        and now - anchor_at >= hold_need):
                    # Take a tiny burst and keep the sharpest frame.  At 30 fps
                    # this costs ~0.15 s and protects against one blurry frame.
                    try:
                        import cv2
                        best = None
                        best_score = -1.0
                        for _ in range(3):
                            time.sleep(0.05)
                            f = self.backend.grab_frame(timeout=self.timeout)
                            if f is None:
                                continue
                            score = float(cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY),
                                                        cv2.CV_64F).var())
                            if score > best_score:
                                best, best_score = f, score
                        if best is not None:
                            self._burst_frame = best
                    except Exception:
                        self._burst_frame = None
                    return
            else:
                anchor = None
            elapsed = now - started
            if elapsed >= max_wait:
                # Never abort the mission because the hover has not settled:
                # command a gentle hold and take the best available frame.
                try:
                    snap = self.backend.snapshot()
                    if snap.pose is not None:
                        self.backend.fly_to(snap.pose.x, snap.pose.y, snap.pose.alt_m,
                                            0.05, yaw=snap.pose.yaw_deg, time_s=1)
                except Exception:
                    pass
                self.logger("[grabber] остановка не идеальна — снимаю лучший кадр")
                time.sleep(0.15)
                return
            if now - last_hold >= 3.0 and elapsed > self.settle + 0.5:
                # Gently re-command the current point while waiting; this damps
                # the optical-flow oscillation instead of letting it grow.
                last_hold = now
                try:
                    if pose is not None:
                        self.backend.fly_to(pose.x, pose.y, pose.alt_m, 0.05,
                                            yaw=pose.yaw_deg, time_s=1)
                except Exception:
                    pass
            if now - last_log >= 2.0:
                last_log = now
                self.logger("[grabber] ожидание полной остановки перед кадром...")
            time.sleep(0.05)

    def update(self) -> None:
        """Nothing to poll: ``arm`` already finished the capture."""

    def cancel(self) -> None:
        self.armed = False
        self.busy = False
