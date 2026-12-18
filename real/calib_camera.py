"""Chessboard calibration of the survey camera.

``cv/calibration.py`` needs a real focal length.  The simulator derives it from
HFOV = 70 deg; the Pioneer camera does not have that field of view, so a real
run must measure it.  This module captures frames and solves the standard
OpenCV model, writing the same numbers the adapter consumes.

Usage from the runner:
    python run_real.py camera-calib --capture 25
    python run_real.py camera-calib --solve
"""
from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from shared.contracts import write_json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = PROJECT_ROOT / "state"
CALIB_DIR = STATE_DIR / "chessboard"
INTRINSICS_PATH = STATE_DIR / "camera_intrinsics.json"


def _write_png(path: Path, image: np.ndarray) -> None:
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"cannot encode {path}")
    path.write_bytes(buffer.tobytes())


def _read_png(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def capture(backend, out_dir: str | Path = CALIB_DIR, count: int = 25,
            interval: float = 0.7, logger=print,
            mirror_dir: str | Path | None = None) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mirror = Path(mirror_dir) if mirror_dir is not None else None
    if mirror is not None:
        mirror.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for i in range(count):
        frame = backend.grab_frame(timeout=3.0)
        if frame is None:
            logger(f"[calib] {i + 1}/{count}: нет кадра")
            continue
        path = out_dir / f"board_{i + 1:03d}.png"
        _write_png(path, frame)
        if mirror is not None:
            try:
                (mirror / path.name).write_bytes(path.read_bytes())
            except OSError as exc:
                logger(f"[calib] не удалось сохранить копию кадра: {exc}")
        saved.append(path)
        logger(f"[calib] {i + 1}/{count}: {frame.shape[1]}x{frame.shape[0]} -> {path.name}")
        time.sleep(interval)
    logger(f"[calib] сохранено {len(saved)} кадров в {out_dir}")
    logger("[calib] двигайте доску между кадрами: наклоны, края кадра, разная дистанция")
    return saved


def solve(paths: list[Path] | None = None, pattern: tuple[int, int] = (8, 6),
          square_m: float = 0.025, out: str | Path = INTRINSICS_PATH,
          logger=print) -> dict:
    calib_dir = Path(paths[0]).parent if paths else CALIB_DIR
    paths = list(paths or sorted(calib_dir.glob("board_*.png")))
    if not paths:
        raise SystemExit(f"нет кадров в {calib_dir}; сначала --capture")

    cols, rows = int(pattern[0]), int(pattern[1])
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    object_template = np.zeros((rows * cols, 3), np.float32)
    object_template[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m

    object_points, image_points, used, rejected = [], [], [], []
    size = None
    for path in paths:
        image = _read_png(path)
        if image is None:
            rejected.append(path.name)
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(
            gray, (cols, rows),
            cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not found:
            rejected.append(path.name)
            continue
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        object_points.append(object_template)
        image_points.append(corners)
        used.append(path.name)
        size = (gray.shape[1], gray.shape[0])
    logger(f"[calib] доска найдена на {len(used)}/{len(paths)} кадрах")
    if len(used) < 6:
        raise SystemExit("мало кадров с доской (нужно минимум 6, лучше 15+)")
    all_pts = np.concatenate([p.reshape(-1, 2) for p in image_points], axis=0)
    w_img, h_img = size
    left = float((all_pts[:, 0] < w_img / 2).mean())
    top = float((all_pts[:, 1] < h_img / 2).mean())
    logger(f"[calib] покрытие углов: слева {left:.0%}, сверху {top:.0%}")
    if min(left, 1 - left, top, 1 - top) < 0.25:
        logger("[calib] ВНИМАНИЕ: доска плохо покрывает кадр — "
               "главная точка и дисторсия определены ненадёжно")

    from real.intrinsics import Intrinsics

    rms, matrix, dist, _, _ = cv2.calibrateCamera(
        object_points, image_points, size, None, None)
    model = "full"
    try:
        Intrinsics(
            float(matrix[0, 0]), float(matrix[1, 1]),
            float(matrix[0, 2]), float(matrix[1, 2]),
            int(size[0]), int(size[1]),
            tuple(float(v) for v in dist.reshape(-1)), float(rms),
        ).validate()
    except ValueError as exc:
        # The board did not constrain the principal point/distortion.  Fall
        # back to the stable centred pinhole model and record why.
        logger(f"[calib] полная модель отклонена ({exc}); "
               "пересчёт с центром кадра и без дисторсии")
        flags = (cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_ZERO_TANGENT_DIST
                 | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
        rms, matrix, dist, _, _ = cv2.calibrateCamera(
            object_points, image_points, size, None, None, flags=flags)
        model = "pinhole_centered_zero_dist"
    fx, fy = float(matrix[0, 0]), float(matrix[1, 1])
    cx, cy = float(matrix[0, 2]), float(matrix[1, 2])
    payload = {
        "fx": fx, "fy": fy, "cx": cx, "cy": cy,
        "width": int(size[0]), "height": int(size[1]),
        "dist": [float(v) for v in dist.reshape(-1)],
        "rms_px": float(rms),
        "model": model,
        "pattern_cols": cols, "pattern_rows": rows, "square_m": square_m,
        "frames_used": used, "frames_rejected": rejected,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    write_json(out, payload)
    logger(f"[calib] fx={fx:.2f} fy={fy:.2f} cx={cx:.2f} cy={cy:.2f} rms={rms:.3f}px")
    logger(f"[calib] записано в {out}")
    return payload


def load_intrinsics(path: str | Path = INTRINSICS_PATH):
    from real.intrinsics import Intrinsics
    from shared.contracts import read_json
    path = Path(path)
    if path.suffix.lower() in {".yml", ".yaml"}:
        return Intrinsics.from_opencv_yml(path)
    return Intrinsics.from_dict(read_json(path)).validate()
