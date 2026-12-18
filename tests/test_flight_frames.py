# -*- coding: utf-8 -*-
"""Operator-facing copy of flight frames next to the project."""
from __future__ import annotations

from datetime import datetime

from real.backends.fake import FakeBackend
from real.calib_camera import capture
from real.flight_frames import ALIGN_KIND, CALIB_KIND, RECON_KIND, FlightFrames
from real.grabber import RealFrameGrabber


def test_flight_frames_creates_timestamped_subfolders(tmp_path):
    stamp = datetime(2026, 12, 17, 12, 34, 56)
    archive = FlightFrames(root=tmp_path, now=stamp,
                           logger=lambda *_: None)
    assert archive.dir == tmp_path / "2026-12-17_12-34-56"
    recon = archive.subdir(RECON_KIND)
    assert recon.is_dir() and recon.name == "разведка"
    assert archive.subdir(CALIB_KIND).name == "калибровка"
    assert archive.subdir(ALIGN_KIND).name == "привязка"

    # A second launch in the same second must not mix its frames with the first.
    again = FlightFrames(root=tmp_path, now=stamp, logger=lambda *_: None)
    assert again.dir == tmp_path / "2026-12-17_12-34-56_2"


def test_flight_frames_copies_file_and_metadata(tmp_path):
    src = tmp_path / "run" / "frames"
    src.mkdir(parents=True)
    (src / "f001.png").write_bytes(b"png-bytes")
    (src / "f001.json").write_text('{"frame_id": "f001"}', encoding="utf-8")
    archive = FlightFrames(root=tmp_path / "out", logger=lambda *_: None)

    saved = archive.save(src / "f001.png", RECON_KIND)
    assert saved == archive.dir / RECON_KIND / "f001.png"
    assert saved.read_bytes() == b"png-bytes"
    assert archive.copy_json(src, RECON_KIND) == 1
    assert (archive.dir / RECON_KIND / "f001.json").is_file()


def test_flight_frames_logs_copy_error_instead_of_raising(tmp_path):
    errors: list[str] = []
    archive = FlightFrames(root=tmp_path, logger=errors.append)
    assert archive.save(tmp_path / "missing.png", RECON_KIND) is None
    assert errors and "missing.png" in errors[0]


def test_grabber_mirrors_recon_frame_immediately(tmp_path):
    backend = FakeBackend(logger=lambda *_: None)
    backend.connect()
    mirror = tmp_path / "Кадры_полёта" / "run" / RECON_KIND
    grabber = RealFrameGrabber(backend, settle=0.0, logger=lambda *_: None,
                               mirror_dir=mirror)
    target = tmp_path / "runs" / "real_recon_x" / "frames" / "f001.png"

    assert grabber.arm({"x": 0.0, "y": 0.0, "alt": 1.2, "yaw": 0.0}, target)
    assert grabber.last_path == target and target.is_file()
    mirrored = mirror / "f001.png"
    assert mirrored.is_file()
    assert mirrored.read_bytes() == target.read_bytes()


def test_calibration_capture_mirrors_board_frames(tmp_path):
    backend = FakeBackend(logger=lambda *_: None)
    backend.connect()
    out_dir = tmp_path / "state" / "chessboard"
    mirror = tmp_path / "Кадры_полёта" / "run" / CALIB_KIND

    saved = capture(backend, out_dir=out_dir, count=2, interval=0.0,
                    logger=lambda *_: None, mirror_dir=mirror)
    assert len(saved) == 2
    for path in saved:
        mirrored = mirror / path.name
        assert mirrored.is_file()
        assert mirrored.read_bytes() == path.read_bytes()
