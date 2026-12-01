# -*- coding: utf-8 -*-
"""Power-on safety: the payload indicator must be off before any action.

The prototype has no real pesticide channel; its payload is the LED that
imitates a two-second operation.  These tests pin the power-on state and the
executor interlock so a regression cannot start a flight with the indicator
already lit.
"""
from __future__ import annotations

from shared.contracts import write_json
from shared.frames import LocalFrame
from sim.drone import LED_OFF_RGB, Drone, DroneRig
from sim.executor import ExecutorRun
from tests.cases import build_bench_mission


def _rgb(color) -> tuple[int, int, int]:
    return tuple(round(channel * 255) for channel in (color.r, color.g, color.b))


def test_payload_is_off_when_the_rig_is_powered_on():
    rig = DroneRig()
    assert rig.led_on is False
    assert _rgb(rig.led.color) == LED_OFF_RGB


def test_reset_turns_the_payload_off_again():
    rig = DroneRig()
    drone = Drone(rig)
    rig.set_led(True)
    assert rig.led_on is True

    drone.reset((3.0, 2.0))

    assert rig.led_on is False
    assert _rgb(rig.led.color) == LED_OFF_RGB


def test_rejected_mission_forces_the_payload_off(tmp_path):
    rig = DroneRig()
    drone = Drone(rig)
    rig.set_led(True)

    mission = build_bench_mission([(2.4, 2.0)], units="cm")
    path = tmp_path / "mission_cm.json"
    write_json(path, mission)

    run = ExecutorRun(
        drone, path, tmp_path / "exec",
        frame=LocalFrame.from_spec("L_exec"),
        start=(3.0, 2.0),
        registry_path=tmp_path / "action_registry.json",
        known_calibrations={mission["calibration_version"]},
    )

    assert run.failed is True
    assert "units_must_be_m" in (run.error or "")
    assert rig.led_on is False
    assert _rgb(rig.led.color) == LED_OFF_RGB
