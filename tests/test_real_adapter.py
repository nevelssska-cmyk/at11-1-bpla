# -*- coding: utf-8 -*-
"""Adapter tests that need no hardware.

They cover the parts where a mistake would silently corrupt a real flight:

* the measured L -> F frame and its inverse;
* the drone adapter speaking field coordinates while the backend speaks local;
* the 3:2 -> 4:3 crop (a resize instead of a crop is a 12% geometry error);
* the intrinsics moving with that crop;
* the safety policy: stale lands at once, a lost link holds two seconds;
* the executor running on a live navigation source instead of injected faults;
* the on-board watchdog landing only after the silence timeout.
"""
from __future__ import annotations

import math
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from onboard.watchdog import Watchdog, should_land
from real.align import compute_frame, residual_m
from real.backends.fake import FakeBackend
from real.drone import RealDrone
from real.grabber import prepare_frame
from real.intrinsics import Intrinsics, crop_box
from real.safety import SafetySupervisor
from real.types import AdapterError, Pose
from shared.contracts import checksum_of, iso, utc_now, write_json
from shared.frames import LocalFrame
from shared.world import ALT_NOMINAL, HOME, NO_FLY, SPEED_LIMIT, wrap_deg
from sim.executor import LINK_HOLD_SECONDS, ExecutorRun


# --------------------------------------------------------------------------- #
# frame alignment
# --------------------------------------------------------------------------- #
def test_measured_frame_round_trips_and_puts_the_sample_on_the_mark():
    pose = Pose(x=0.42, y=-1.17, yaw_deg=23.0, alt_m=1.1, t=0.0)
    frame = compute_frame(pose, start_f=(0.95, 1.70), heading_f=90.0)

    assert frame.name == "L_real"
    assert abs(frame.yaw_deg - (90.0 - 23.0)) < 1e-9
    x, y = frame.to_field(0.42, -1.17)
    assert math.dist((x, y), (0.95, 1.70)) < 1e-9
    lx, ly = frame.to_local(0.95, 1.70)
    assert math.dist((lx, ly), (0.42, -1.17)) < 1e-9
    assert residual_m(frame, pose, (0.95, 1.70)) < 1e-9


def test_frame_yaw_follows_the_reported_heading():
    zero = Pose(0.0, 0.0, 0.0, 1.0, 0.0)
    assert compute_frame(zero, (0.0, 0.0), 0.0).yaw_deg == pytest.approx(0.0)
    assert compute_frame(zero, (0.0, 0.0), 90.0).yaw_deg == pytest.approx(90.0)
    turned = Pose(0.0, 0.0, 30.0, 1.0, 0.0)
    assert compute_frame(turned, (0.0, 0.0), 0.0).yaw_deg == pytest.approx(-30.0)


# --------------------------------------------------------------------------- #
# drone adapter
# --------------------------------------------------------------------------- #
def _drone_with_pose(frame: LocalFrame) -> tuple[RealDrone, FakeBackend]:
    backend = FakeBackend(logger=lambda *_: None)
    backend.connect()
    backend.state = "sky"
    backend.alt = ALT_NOMINAL
    backend.x, backend.y, backend.yaw = 0.30, 0.40, 30.0
    drone = RealDrone(backend, frame, logger=lambda *_: None)
    drone.connect()
    drone.update(0.05)
    return drone, backend


def test_drone_reports_field_coordinates():
    frame = LocalFrame("L_real", (1.0, 1.0), 20.0)
    drone, _ = _drone_with_pose(frame)

    assert math.dist((drone.x, drone.y), frame.to_field(0.30, 0.40)) < 1e-9
    assert drone.yaw == pytest.approx(wrap_deg(30.0 + 20.0))
    assert drone.stale is False
    assert drone.link_alive is True


def test_goto_sends_the_local_target():
    frame = LocalFrame("L_real", (1.0, 1.0), 20.0)
    drone, backend = _drone_with_pose(frame)

    drone.goto(2.0, 2.5, ALT_NOMINAL)
    lx, ly = frame.to_local(2.0, 2.5)
    assert backend._tx == pytest.approx(lx)
    assert backend._ty == pytest.approx(ly)
    assert drone.target == (2.0, 2.5)


def test_reset_takes_off_from_the_ground():
    backend = FakeBackend(logger=lambda *_: None)
    backend.connect()
    # The pad is marked at F=(0.40, 0); the navigation fix starts at (0,0),
    # so the measured alignment puts the frame origin on that pad.
    drone = RealDrone(backend, LocalFrame("L_real", (0.40, 0.0), 0.0),
                      logger=lambda *_: None)
    drone.connect()
    drone.reset((0.40, 0.0))

    assert backend.state in {"sky", "in_sky"}
    assert drone.alt > 0.4
    assert math.dist((drone.x, drone.y), (0.40, 0.0)) < 0.16


def test_reset_refuses_a_small_frame_shift_larger_than_tolerance():
    """A 0.3 m shift used to pass the old 0.5 m tolerance and fly blind."""
    backend = FakeBackend(logger=lambda *_: None)
    backend.connect()
    drone = RealDrone(backend, LocalFrame("L_real", (0.0, 0.0), 0.0),
                      logger=lambda *_: None)
    drone.connect()
    with pytest.raises(AdapterError):
        drone.reset((0.30, 0.0))
    assert backend.state == "land"


def test_reset_refuses_a_shifted_navigation_frame():
    """OPT that restarts its origin must not turn into a silent wrong flight."""
    backend = FakeBackend(logger=lambda *_: None)
    backend.connect()
    frame = LocalFrame("L_real", (0.95, 1.70), 0.0)
    drone = RealDrone(backend, frame, logger=lambda *_: None)
    drone.connect()

    # The aircraft stands on the executor pad but the fix says (0, 0), i.e. the
    # frame restarted where the aircraft was armed, not where it was aligned.
    with pytest.raises(AdapterError) as info:
        drone.reset((3.00, 2.00))
    assert "локальный фрейм" in str(info.value)
    assert backend.state == "land"          # never left the ground


def test_missing_pose_is_stale_not_fresh():
    backend = FakeBackend(logger=lambda *_: None)
    backend.connect()
    drone = RealDrone(backend, LocalFrame("L_real", (0.0, 0.0), 0.0),
                      logger=lambda *_: None)

    def no_pose():
        return SimpleNamespace(pose=None, fly_state="sky", nav_status="ok",
                               age_s=0.0, ok=True)

    backend.snapshot = no_pose
    drone.connect()
    drone.update(0.05)
    assert drone.stale is True
    assert drone.link_alive is True


# --------------------------------------------------------------------------- #
# camera geometry
# --------------------------------------------------------------------------- #
def test_crop_box_keeps_four_thirds_from_three_halves():
    x0, y0, cw, ch = crop_box(1080, 720, 640, 480)
    assert (cw, ch) == (960, 720)
    assert x0 == 60 and y0 == 0
    assert math.isclose(cw / ch, 640 / 480, rel_tol=1e-9)


def test_prepare_frame_crops_instead_of_stretching():
    source = np.zeros((720, 1080, 3), np.uint8)
    source[:, :, 1] = 200                      # everything green
    source[:, :60] = (0, 0, 255)               # red bars in the dropped sides
    source[:, 1020:] = (0, 0, 255)
    source[330:390, 510:570] = (255, 0, 0)     # blue square in the centre

    out = prepare_frame(source)
    assert out.shape == (480, 640, 3)
    assert int(out[:, :, 2][:, :20].max()) < 60      # no red crept in
    ys, xs = np.where((out[:, :, 0] > 180) & (out[:, :, 2] < 80))
    assert xs.size > 0
    assert abs(float(xs.mean()) - 320.0) < 2.0
    assert abs(float(ys.mean()) - 240.0) < 2.0


def test_printed_markers_are_found_by_hue_when_the_exact_colour_differs():
    """A printed square under real light is never the nominal RGB."""
    from cv.calibration import detect_markers
    from shared.world import CALIB_MARKERS, CHECK_MARKERS

    frame = np.full((480, 640, 3), 200, np.uint8)      # warm-white floor
    wanted = {**CALIB_MARKERS, **CHECK_MARKERS}
    spots = {"CM1": (140, 150), "CM2": (500, 150), "CM3": (500, 340),
             "CM4": (140, 340), "CP1": (320, 240), "CP2": (320, 400)}
    for name, (_, _, rgb) in wanted.items():
        cx, cy = spots[name]
        rgb = tuple(int(c * 0.72) for c in rgb)        # shaded, not nominal
        frame[cy - 14:cy + 14, cx - 14:cx + 14] = (rgb[2], rgb[1], rgb[0])

    found = detect_markers(frame)
    assert set(found) == set(wanted)
    for name, (cx, cy) in spots.items():
        assert abs(found[name][0] - cx) < 2.0, name
        assert abs(found[name][1] - cy) < 2.0, name


def test_intrinsics_move_with_the_crop_and_keep_the_vertical_field_of_view():
    native = Intrinsics(fx=900.0, fy=900.0, cx=540.0, cy=360.0,
                        width=1080, height=720)
    analysis = native.crop_resize(640, 480)

    assert analysis.width == 640 and analysis.height == 480
    assert analysis.fx == pytest.approx(900.0 * 640 / 960)
    assert analysis.fy == pytest.approx(900.0 * 480 / 720)
    assert analysis.cx == pytest.approx((540.0 - 60.0) * 640 / 960)
    assert analysis.cy == pytest.approx(360.0 * 480 / 720)
    # A 3:2 frame cropped to 4:3 loses horizontal field of view, not vertical.
    vertical = 2.0 * math.atan(720.0 / (2.0 * 900.0))
    assert math.radians(analysis.hfov_deg) == pytest.approx(
        2.0 * math.atan(960.0 / (2.0 * 900.0)), rel=1e-9)
    assert 2.0 * math.atan(480.0 / (2.0 * analysis.fy)) == pytest.approx(
        vertical, rel=1e-9)


# --------------------------------------------------------------------------- #
# safety supervisor
# --------------------------------------------------------------------------- #
def _fake_drone(**kw):
    base = dict(connected=True, stale=False, link_alive=True, flying=True,
                alt=ALT_NOMINAL, landing=False)
    base.update(kw)
    return SimpleNamespace(**base)


def test_supervisor_lands_at_once_on_a_stale_fix():
    sup = SafetySupervisor()
    decision = sup.step(_fake_drone(stale=True), now=5.0)
    assert decision.action == "land"
    assert decision.reason == "stale_localization"


def test_supervisor_holds_two_seconds_then_lands_on_a_lost_link():
    sup = SafetySupervisor()
    sup.step(_fake_drone(alt=1.2), now=0.0)          # reach the corridor first
    first = sup.step(_fake_drone(alt=1.2, link_alive=False), now=1.0)
    assert first.action == "hold"
    still = sup.step(_fake_drone(alt=1.2, link_alive=False), now=2.5)
    assert still.action == "hold"
    late = sup.step(_fake_drone(alt=1.2, link_alive=False),
                    now=1.0 + LINK_HOLD_SECONDS + 0.01)
    assert late.action == "land"
    assert late.reason == "link_lost_hold_done"


def test_supervisor_does_not_punish_the_takeoff_climb():
    sup = SafetySupervisor()
    climbing = _fake_drone(alt=0.4)
    assert sup.step(climbing, now=0.0).action is None
    assert sup.step(_fake_drone(alt=1.2), now=0.5).action is None
    dropped = sup.step(_fake_drone(alt=0.5), now=1.0)
    assert dropped.action == "land"
    assert dropped.reason == "altitude_low"


def test_supervisor_lands_on_a_dead_link_before_any_fix_is_lost():
    sup = SafetySupervisor()
    decision = sup.step(_fake_drone(connected=False), now=1.0)
    assert decision.action == "land"
    assert decision.reason == "link_down"


# --------------------------------------------------------------------------- #
# on-board watchdog
# --------------------------------------------------------------------------- #
def test_watchdog_lands_only_after_timeout_and_only_in_the_air():
    assert should_land(now=10.0, last_seen=None, timeout=2.0, flying=True) is False
    assert should_land(now=10.0, last_seen=9.5, timeout=2.0, flying=False) is False
    assert should_land(now=11.0, last_seen=9.5, timeout=2.0, flying=True) is False
    assert should_land(now=11.6, last_seen=9.5, timeout=2.0, flying=True) is True


def test_watchdog_bench_mode_is_airborne_only_after_a_heartbeat():
    """--no-drone must exercise the real policy, not a special test branch."""
    wd = Watchdog(port=0, timeout=1.0, no_drone=True, logger=lambda *_: None)
    wd._refresh_state()
    assert wd.flying is False            # silence before the first heartbeat
    wd.last_seen = 10.0
    wd._refresh_state()
    assert wd.flying is True
    assert should_land(now=12.0, last_seen=wd.last_seen, timeout=1.0,
                       flying=wd.flying) is True


def test_settled_waits_for_the_altitude_even_when_the_point_is_reached():
    backend = FakeBackend(logger=lambda *_: None)
    backend.connect()
    drone = RealDrone(backend, LocalFrame("L_real", (0.0, 0.0), 0.0),
                      logger=lambda *_: None)
    drone.connect()
    backend.state = "sky"
    backend.alt = 0.5                    # still climbing
    backend.x = backend.y = 0.0
    drone.goto(0.0, 0.0, ALT_NOMINAL)
    drone.update(0.05)
    assert drone.arrived is True         # over the point
    assert drone.settled is False        # but not at the survey altitude


# --------------------------------------------------------------------------- #
# executor on a live navigation source
# --------------------------------------------------------------------------- #
class StubDrone:
    """Minimal drone surface used by ExecutorRun, frozen in the air."""

    def __init__(self):
        self.x, self.y, self.alt, self.yaw = HOME[0], HOME[1], ALT_NOMINAL, 0.0
        self.arrived = False
        self.alt_reached = False
        self.speed_limit = SPEED_LIMIT
        self.led = False
        self.landing = False
        self.target = None
        self.landed = False

    def set_led(self, on):
        self.led = bool(on)

    def reset(self, start):
        self.x, self.y = float(start[0]), float(start[1])

    def goto(self, x, y, alt=ALT_NOMINAL, landing=False):
        self.target = (float(x), float(y))
        self.landing = bool(landing)

    def update(self, dt):
        pass

    def land_in_place(self):
        self.landed = True


def _mission(points, mission_id="real_bench_mission"):
    created = utc_now()
    targets = [{
        "target_id": f"T{i:02d}",
        "action_id": f"{mission_id}-T{i:02d}",
        "klass": "A",
        "point": {"x": float(x), "y": float(y)},
        "position_error_m": 0.07,
        "priority": i,
    } for i, (x, y) in enumerate(points, 1)]
    payload = {
        "mission_id": mission_id,
        "coordinate_frame": "F",
        "units": "m",
        "created_at": iso(created),
        "valid_until": iso(created + timedelta(seconds=600)),
        "calibration_version": "calib_real",
        "targets": targets,
        "forbidden": [{"zone_id": "NFZ-1",
                       "vertices": [{"x": x, "y": y} for x, y in NO_FLY]}],
        "rejected": [],
        "note": "real adapter test",
    }
    payload["checksum"] = checksum_of(payload)
    return payload


def _live_run(tmp_path, state):
    mission = _mission([(2.2, 3.0)])
    path = tmp_path / "mission.json"
    write_json(path, mission)
    drone = StubDrone()
    run = ExecutorRun(
        drone, path, tmp_path / "run",
        frame=LocalFrame.from_spec("L_exec"), start=HOME,
        registry_path=tmp_path / "registry.json",
        known_calibrations={"calib_real"},
        navigation_source=lambda: (state["age"], state["link"]))
    return run, drone


def test_executor_lands_at_once_when_the_live_fix_goes_stale(tmp_path):
    state = {"age": 0.05, "link": True}
    run, drone = _live_run(tmp_path, state)
    for _ in range(10):
        run.step(0.05)
    assert not run.aborted

    state["age"] = 0.45
    run.step(0.05)
    assert run.aborted
    assert run.abort_reason == "stale_localization"
    assert run.abort_mode == "land"
    assert run.link_hold_done_at is None
    assert drone.led is False


def test_executor_holds_two_seconds_on_a_live_lost_link(tmp_path):
    state = {"age": 0.05, "link": True}
    run, drone = _live_run(tmp_path, state)
    for _ in range(4):
        run.step(0.05)

    state["link"] = False
    run.step(0.05)
    assert run.link_lost_at is not None
    held_start = run.link_lost_at
    for _ in range(int(LINK_HOLD_SECONDS / 0.05) - 1):
        run.step(0.05)
    assert not run.aborted
    assert drone.led is False

    for _ in range(4):
        run.step(0.05)
    assert run.aborted
    assert run.abort_reason == "control_link_lost"
    assert run.abort_mode == "land"
    assert run.link_hold_done_at is not None
    assert run.link_hold_done_at - held_start >= LINK_HOLD_SECONDS - 0.06


def test_executor_forgets_the_hold_when_the_link_returns(tmp_path):
    state = {"age": 0.05, "link": True}
    run, _ = _live_run(tmp_path, state)
    run.step(0.05)

    state["link"] = False
    for _ in range(10):
        run.step(0.05)
    assert not run.aborted

    state["link"] = True
    run.step(0.05)
    assert run.link_alive is True
    assert run.link_lost_at is None
    assert run.link_hold_started is False
    assert not run.aborted


def test_camera_address_follows_the_selected_transport():
    """USB and Wi-Fi give the drone different addresses; video moves with it."""
    from real.backends.pioneer import PioneerBackend, camera_address

    assert camera_address("10.42.0.1:20556") == "10.42.0.1:8554"
    assert camera_address("10.42.1.1:20556") == "10.42.1.1:8554"
    assert (camera_address("10.42.1.1:20556", "192.168.4.2:8554")
            == "192.168.4.2:8554")

    usb = PioneerBackend(tcp="10.42.1.1:20556", logger=lambda *_: None)
    assert usb.tcp == "10.42.1.1:20556"
    assert usb.camera_ip == "10.42.1.1:8554"
    assert usb.describe()["camera_ip"] == "10.42.1.1:8554"

    manual = PioneerBackend(tcp="10.42.1.1:20556",
                            camera_ip="10.42.1.1:9554",
                            logger=lambda *_: None)
    assert manual.camera_ip == "10.42.1.1:9554"


def test_fake_backend_accepts_the_camera_ip_option():
    from real.backends import make_backend

    backend = make_backend("fake", tcp="10.42.1.1:20556",
                           camera_ip="10.42.1.1:8554",
                           camera=True, logger=lambda *_: None)
    assert backend.name == "fake"


# --------------------------------------------------------------------------- #
# Stage A safety tightening
# --------------------------------------------------------------------------- #
def test_intrinsics_validation_rejects_an_unconstrained_principal_point():
    from real.intrinsics import Intrinsics

    bad = Intrinsics(fx=828.5, fy=835.2, cx=546.3, cy=308.2,
                     width=1080, height=720, rms_px=0.24)
    with pytest.raises(ValueError, match="principal point"):
        bad.validate()
    with pytest.raises(ValueError):
        Intrinsics.from_dict({
            "fx": 828.5, "fy": 835.2, "cx": 546.3, "cy": 308.2,
            "width": 1080, "height": 720,
            "dist": [-0.01, 0.6, 0.0, 0.0, -1.3],
        })
    good = Intrinsics(fx=897.6, fy=899.8, cx=539.5, cy=359.5,
                      width=1080, height=720,
                      dist=(0.0, 0.0, 0.0, 0.0, 0.0), rms_px=0.34)
    assert good.validate() is good
    assert good.crop_resize(640, 480).validate().width == 640


def test_projection_respects_the_principal_point():
    from cv.calibration import local_to_pixel, pixel_to_local

    pose = {"x": 0.2, "y": 0.3, "alt": 1.2, "yaw": 0.0}
    # At the optical centre the ground point is directly ahead of the camera.
    loc = pixel_to_local(300.0, 200.0, pose, 500.0, tilt_deg=70.0,
                         cx=300.0, cy=200.0)
    assert loc is not None
    back = local_to_pixel(loc[0], loc[1], pose, 500.0, tilt_deg=70.0,
                          cx=300.0, cy=200.0)
    assert back == pytest.approx((300.0, 200.0), abs=1e-6)
    assert local_to_pixel(pose["x"], pose["y"], pose, 500.0,
                          tilt_deg=90.0, cx=300.0, cy=200.0) == pytest.approx(
        (300.0, 200.0), abs=1e-6)
    # The image centre is no longer the optical axis when the principal point
    # is shifted; ignoring it would move a ground point by tens of pixels.
    assert local_to_pixel(loc[0], loc[1], pose, 500.0, tilt_deg=70.0) != \
        pytest.approx((300.0, 200.0))


def test_supervisor_lands_on_low_or_hot_battery():
    low = SafetySupervisor().step(
        _fake_drone(alt=1.2, battery_voltage=6.8, battery_temperature=30.0),
        now=1.0)
    assert (low.action, low.reason) == ("land", "battery_low")
    hot = SafetySupervisor().step(
        _fake_drone(alt=1.2, battery_voltage=8.2, battery_temperature=71.0),
        now=1.0)
    assert (hot.action, hot.reason) == ("land", "battery_hot")


def test_preflight_refuses_a_low_battery():
    from real.preflight import run_preflight

    backend = FakeBackend(logger=lambda *_: None)
    backend.battery = lambda: {"voltage_v": 7.5, "temperature_c": 30.0,
                               "age_s": 0.1}
    report = run_preflight(backend, frames=2, led=False, gimbal_pitch=-60.0,
                           logger=lambda *_: None, save=False)
    battery_check = next(c for c in report["checks"] if c["name"] == "батарея")
    assert battery_check["ok"] is False
    assert report["ok"] is False

    backend.battery = lambda: {"voltage_v": 8.3, "temperature_c": 56.0,
                               "age_s": 0.1}
    report = run_preflight(backend, frames=2, led=False, gimbal_pitch=-60.0,
                           logger=lambda *_: None, save=False)
    assert next(c for c in report["checks"]
                if c["name"] == "батарея")["ok"] is False


def test_recon_waypoint_timeout_fails_the_run(tmp_path):
    from sim.recon import ReconRun
    from shared.profile import FINAL_3X3

    class NeverSettles:
        def __init__(self):
            self.x = self.y = 0.0
            self.alt = 1.2
            self.yaw = 0.0
            self.arrived = False
            self.settled = False
            self.speed_limit = SPEED_LIMIT

        def reset(self, start):
            self.x, self.y = float(start[0]), float(start[1])

        def goto(self, x, y, alt=ALT_NOMINAL, landing=False, yaw=None):
            pass

        def update(self, dt):
            pass

    class Grabber:
        busy = False
        error = None
        last_path = None

        def arm(self, pose, path):
            return True

        def cancel(self):
            pass

    run = ReconRun(NeverSettles(), Grabber(), tmp_path / "run",
                   frame=LocalFrame("L_real", (0.0, 0.0), 0.0),
                   start=FINAL_3X3.starts["recon"],
                   executor_start=FINAL_3X3.starts["executor"],
                   profile=FINAL_3X3)
    for _ in range(12):
        run.step(5.0)
    assert run.done and run.error and "таймаут" in run.error


def test_pilot_lands_when_the_run_ends_with_an_error():
    from real.runner import _pilot

    class Drone:
        connected = True
        stale = False
        link_alive = True
        flying = True
        landing = False
        alt = 1.0
        pose_age_s = 0.0
        stale_reason = None
        _nav_status = "ok"
        battery_voltage = 8.2
        battery_temperature = 30.0

        def __init__(self):
            self.landed = False

        def update(self, dt):
            pass

        def land_in_place(self):
            self.landed = True
            self.flying = False
            self.alt = 0.0
            return True

    class Run:
        done = True
        error = "waypoint_timeout"

        def abort(self, reason):
            pass

        def step(self, dt):
            pass

    drone = Drone()
    assert _pilot(Run(), drone, SafetySupervisor(), "test") is False
    assert drone.landed is True


def test_resend_triggers_on_altitude_or_yaw_not_only_horizontal():
    backend = FakeBackend(logger=lambda *_: None)
    backend.connect()
    drone = RealDrone(backend, LocalFrame("L_real", (0.0, 0.0), 0.0),
                      logger=lambda *_: None)
    drone.connect()
    drone.goto(0.5, 0.5, ALT_NOMINAL, yaw=30.0)
    backend.x, backend.y = 0.5, 0.5
    backend.alt = 0.8                 # horizontally arrived, still too low
    drone._goto_at = time.monotonic() - 100.0
    drone.update(0.05)
    assert drone.arrived and not drone.settled
    assert drone._goto_resend == 1
    drone._goto_resend = 0
    backend.alt = ALT_NOMINAL
    drone.yaw = 0.0                   # heading target not reached
    drone._goto_at = time.monotonic() - 100.0
    drone.update(0.05)
    assert drone.alt_reached and not drone.yaw_reached
    assert drone._goto_resend == 1


def test_align_validation_and_boot_session_checks(tmp_path, monkeypatch):
    from real import align as align_mod
    from real import runner as runner_mod
    from real.runner import _verify_align_live

    monkeypatch.setattr(runner_mod.fleet, "spec",
                        lambda role: {"start": [0.475, 1.275]} if role == "recon" else {})
    frame = LocalFrame("L_real", (0.2, 1.0), 0.0)
    path = tmp_path / "align.json"
    align_mod.save(frame, {"residual_m": 0.02, "boot_count": 7,
                           "backend": "pioneer",
                           "point_f": {"x": 0.475, "y": 1.275},
                           "saved_at": "2026-12-16T10:00:00+00:00"}, path)
    loaded, meta = align_mod.load(path)
    assert loaded.origin == pytest.approx(frame.origin)
    assert meta["saved_at"]
    align_mod.save(frame, {"residual_m": 0.20, "boot_count": 7}, path)
    with pytest.raises(ValueError):
        align_mod.load(path)

    class Board:
        name = "pioneer"

        def __init__(self, boot):
            self.boot = boot

        def boot_count(self):
            return self.boot

    meta = {"boot_count": 7, "backend": "pioneer", "point_f": {"x": 0.475, "y": 1.275},
            "saved_at": None}
    _verify_align_live(Board(7), meta, "recon")
    with pytest.raises(SystemExit):
        _verify_align_live(Board(8), meta, "recon")
    with pytest.raises(SystemExit):
        _verify_align_live(Board(7), {**meta, "boot_count": None}, "recon")
    with pytest.raises(SystemExit):
        _verify_align_live(Board(7),
                           {**meta, "point_f": {"x": 1.5, "y": 1.5}}, "recon")


def test_profile_defaults_to_final_3x3_for_real_commands():
    from real.runner import _profile, build_parser

    parser = build_parser()
    ns = parser.parse_args(["align", "--point", "1.5", "1.0", "--heading", "0"])
    assert _profile(ns).name == "final_3x3"
    ns_fake = parser.parse_args(["recon", "--backend", "fake"])
    assert _profile(ns_fake).name == "base"
    with pytest.raises(SystemExit):
        parser.parse_args(["align", "--point", "1.5", "1.0", "--heading", "0",
                           "--yaw-test", "90"])


def test_pioneer_mission_led_is_red_and_system_led_keeps_its_colours():
    from real.backends.pioneer import PioneerBackend

    class DummySdk:
        def __init__(self):
            self.calls = []

        def led_control(self, led_id, r, g, b):
            self.calls.append((led_id, r, g, b))
            return True

    backend = PioneerBackend(camera=False, logger=lambda *_: None)
    sdk = DummySdk()
    backend._sdk = sdk
    backend.set_led(True)                  # preflight/system yellow unchanged
    assert sdk.calls[-1] == (255, 1.0, 0.75, 0.08)
    backend.set_led(False)
    assert sdk.calls[-1] == (255, 0.15, 0.02, 0.02)
    backend.set_mission_led(True)          # mission execution: pure red
    assert sdk.calls[-1] == (255, 1.0, 0.0, 0.0)
    backend.set_mission_led(False)         # back to system off
    assert sdk.calls[-1] == (255, 0.15, 0.02, 0.02)


def test_fake_real_drone_routes_mission_led_separately():
    backend = FakeBackend(logger=lambda *_: None)
    backend.connect()
    drone = RealDrone(backend, LocalFrame("L_real", (0.0, 0.0), 0.0),
                      logger=lambda *_: None)
    drone.connect()
    drone.set_led(True)
    assert backend.led_on is True and backend.led_mission is False
    drone.set_mission_led(True)
    assert backend.led_on is True and backend.led_mission is True
    drone.set_mission_led(False)
    assert backend.led_on is False and backend.led_mission is False


def test_heartbeat_link_requires_a_first_ack_and_talks_to_watchdog():
    import socket
    import threading

    from real.heartbeat import ACK, MAGIC, HeartbeatLink

    link = HeartbeatLink("127.0.0.1", port=9, interval=0.1,
                         logger=lambda *_: None)
    assert link.alive() is False       # no status before the first ACK
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.settimeout(0.5)
    port = sock.getsockname()[1]
    stop = threading.Event()

    def echo():
        while not stop.is_set():
            try:
                data, addr = sock.recvfrom(64)
            except socket.timeout:
                continue
            except OSError:
                break
            if data.strip() == MAGIC:
                sock.sendto(ACK, addr)

    thread = threading.Thread(target=echo, daemon=True)
    thread.start()
    link = HeartbeatLink("127.0.0.1", port=port, interval=0.1,
                         logger=lambda *_: None)
    try:
        assert link.start(timeout=3.0) is True
        assert link.alive() is True
        assert link.acked >= 1
    finally:
        link.stop()
        stop.set()
        sock.close()
        thread.join(timeout=1.0)
