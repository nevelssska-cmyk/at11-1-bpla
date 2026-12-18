#!/usr/bin/env python3
"""Child process that owns RTSP decoding for the Pioneer camera.

Why a separate process: ``pioneer_sdk2.Camera.get_cv_frame`` occasionally
blocks the Python interpreter for 200-300 ms while decoding an H.264 frame.
When the camera lived in the flight process, that GIL stall delayed the 20 Hz
telemetry thread past the 300 ms localization freshness limit and caused
false ``stale_localization`` emergency landings.  This child decodes at the
same stream rate and publishes the newest raw BGR frame atomically in a file;
the flight process only reads that file during a capture, so camera jitter
can no longer freeze attitude/position monitoring.

Arguments: camera_ip out_dir

Files in ``out_dir``:
  latest.bin   16-byte little-endian header (width, height, sequence) + BGR
  status.json  {"ok": bool, "fps": float, "shape": [h, w, 3], "error": str|None}
"""
from __future__ import annotations

import json
import os
import struct
import sys
import threading
import time
from pathlib import Path

HEADER = struct.Struct("<IIQ")


def _atomic_write(path: Path, data: bytes) -> bool:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_bytes(data)
    except OSError:
        return False
    for _ in range(8):
        try:
            os.replace(tmp, path)
            return True
        except OSError:
            time.sleep(0.004)
    try:
        tmp.unlink()
    except OSError:
        pass
    return False


def _write_status(out_dir: Path, status: dict) -> None:
    _atomic_write(out_dir / "status.json",
                  json.dumps(status, ensure_ascii=False).encode("utf-8"))


def _watch_parent() -> None:
    try:
        while os.read(sys.stdin.fileno(), 1):
            pass
    except Exception:
        pass
    os._exit(0)


def main() -> int:
    if len(sys.argv) < 3:
        return 2
    camera_ip = sys.argv[1]
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    status = {"ok": False, "fps": 0.0, "shape": None, "error": "запуск камеры..."}
    _write_status(out_dir, status)
    status["error"] = None
    try:
        from pioneer_sdk2 import Camera
        cam = Camera(camera_ip=camera_ip)
    except Exception as exc:
        status["error"] = f"камера недоступна: {type(exc).__name__}: {exc}"
        _write_status(out_dir, status)
        return 3
    threading.Thread(target=_watch_parent, daemon=True).start()
    status["error"] = "ожидание первого кадра"
    _write_status(out_dir, status)

    seq = 0
    window_start = time.monotonic()
    window_frames = 0
    last_status = 0.0
    try:
        while True:
            try:
                frame = cam.get_cv_frame(timeout=1.0)
            except Exception as exc:
                status["error"] = f"{type(exc).__name__}: {exc}"
                _write_status(out_dir, status)
                time.sleep(0.2)
                continue
            if frame is None:
                now = time.monotonic()
                if now - last_status >= 0.5:
                    status["fps"] = 0.0
                    _write_status(out_dir, status)
                    last_status = now
                continue
            try:
                import numpy as np
                arr = np.ascontiguousarray(frame)
                if arr.ndim != 3 or arr.shape[2] < 3:
                    continue
                arr = arr[:, :, :3]
                h, w = int(arr.shape[0]), int(arr.shape[1])
                seq += 1
                payload = HEADER.pack(w, h, seq) + arr.tobytes()
                if _atomic_write(out_dir / "latest.bin", payload):
                    window_frames += 1
                    status["ok"] = True
                    status["shape"] = [h, w, 3]
                    status["error"] = None
            except Exception as exc:
                status["error"] = f"{type(exc).__name__}: {exc}"
            now = time.monotonic()
            if now - last_status >= 0.5:
                span = now - window_start
                if span > 0:
                    status["fps"] = round(window_frames / span, 1)
                if not status["ok"] and not status["error"]:
                    status["error"] = "нет кадров с камеры"
                _write_status(out_dir, status)
                window_start = now
                window_frames = 0
                last_status = now
    finally:
        try:
            cam.stop()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
