"""In-flight pose guards and CV calibration quality rejection."""
from __future__ import annotations

from types import SimpleNamespace

from cv.calibration import calibration_quality_errors
from real.drone import RealDrone
from real.types import Pose, Snapshot
from shared.frames import LocalFrame
from shared.profile import FINAL_3X3


class FakeBackend:
    name = "fake"

    def __init__(self, pose):
        self.snap = Snapshot(pose=pose, fly_state="sky", nav_status="ok",
                             age_s=0.0, ok=True)
        self.flown = []
        self.land_calls = 0

    def snapshot(self):
        return self.snap

    def battery(self):
        return {}

    def fly_to(self, *args, **kwargs):
        self.flown.append((args, kwargs))

    def land(self):
        self.land_calls += 1
        return True

    def stop(self):
        pass


def _pose(x, y, t, alt=1.2):
    return Pose(x=x, y=y, yaw_deg=0.0, alt_m=alt, t=t)


def _drone(pose):
    backend = FakeBackend(pose)
    drone = RealDrone(backend, LocalFrame("L", (0.0, 0.0), 0.0), logger=lambda *a: None)
    drone.safe_bounds = (0.15, 2.85, 0.15, 2.85)
    drone.safe_no_fly = [(float(x), float(y)) for x, y in FINAL_3X3.no_fly]
    drone.update(0.02)
    return drone, backend


def test_sudden_pose_jump_marks_fault_and_blocks_commands():
    drone, backend = _drone(_pose(1.0, 1.0, 10.0))
    assert drone.fault is None
    backend.snap = Snapshot(pose=_pose(2.4, 1.0, 10.2), fly_state="sky",
                            nav_status="ok", age_s=0.0, ok=True)
    drone.update(0.02)
    assert drone.stale is True
    assert "pose_jump" in (drone.fault or "")
    drone.goto(1.5, 1.5, 1.2)
    assert backend.flown == []
    assert drone.target is None


def test_pose_outside_sheet_is_rejected():
    drone, backend = _drone(_pose(1.0, 1.0, 10.0))
    backend.snap = Snapshot(pose=_pose(-8.0, -3.0, 10.2), fly_state="sky",
                            nav_status="ok", age_s=0.0, ok=True)
    drone.update(0.02)
    assert "pose_outside_field" in (drone.fault or "")
    assert drone.stale is True


def test_pose_inside_no_fly_zone_is_rejected():
    drone, backend = _drone(_pose(1.0, 1.0, 10.0))
    # Inside the printed NFZ (1.5..2.89, 2.07..2.85), far enough in time
    # not to be mistaken for a telemetry jump.
    backend.snap = Snapshot(pose=_pose(2.0, 2.4, 15.0), fly_state="sky",
                            nav_status="ok", age_s=0.0, ok=True)
    drone.update(0.02)
    assert "pose_in_no_fly" in (drone.fault or "")
    assert drone.stale is True


def test_calibration_quality_rejects_bad_fit_and_accepts_clean_one():
    bad = SimpleNamespace(worst_check_mm=46.4, tilt_deg=37.3)
    errors = calibration_quality_errors(bad, FINAL_3X3)
    assert any("check_error_too_large" in e for e in errors)
    assert any("tilt_implausible" in e for e in errors)

    good = SimpleNamespace(worst_check_mm=12.0, tilt_deg=72.5)
    assert calibration_quality_errors(good, FINAL_3X3) == []
