# -*- coding: utf-8 -*-
"""Regression tests for the Task 3 final profile Ф1–Ф6.

These run headless: no window, no CV.  They pin the safety decisions that the
final report relies on:

* a lost control link holds two seconds and lands in place, never returns blind;
* a stale fix lands at once, also when the link is lost at the same time;
* the LED evidence (continuous seconds, spot margin) is recorded;
* a wrong mission frame is refused before take-off;
* a durable registry survives a fresh executor/process and blocks repeats;
* importing a ground-truth layout never writes ``data/layout.json``;
* the best-attempt rule does not sum targets across attempts.
"""
from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

from shared.frames import LocalFrame
from shared.journal import ActionRegistry
from shared.contracts import new_id, write_json
from shared.world import HOME, TARGET_RADIUS
from sim import scenario
from sim.drone import Drone, DroneRig
from sim.executor import LINK_HOLD_SECONDS, ExecutorRun
from tests.cases import build_bench_mission, rechecksum
from tests.final_cases import (
    _best_attempt, _led_is_safe, allowed_plots, forbidden_plots, non_a_plots,
)

ROOT = Path(__file__).resolve().parent.parent


def _run(tmp_path, mission, *, faults=None, registry=None,
         start=(3.0, 2.0), steps: int = 20000):
    drone = Drone(DroneRig())
    path = tmp_path / f"{new_id('mission')}.json"
    write_json(path, mission)
    reg = Path(registry or (tmp_path / f"{new_id('registry')}.json"))
    run = ExecutorRun(
        drone, path, tmp_path / new_id("run"),
        frame=LocalFrame.from_spec("L_exec"), start=start,
        registry_path=reg, faults=faults or {},
        known_calibrations={mission["calibration_version"]})
    for _ in range(steps):
        if run.done:
            break
        run.step(0.05)
    return run, reg


def _hold_seconds(run) -> float | None:
    if run.link_hold_done_at is None or run.link_lost_at is None:
        return None
    return run.link_hold_done_at - run.link_lost_at


def test_link_loss_holds_two_seconds_then_lands_in_place(tmp_path):
    mission = build_bench_mission([(2.2, 3.0)])
    run, registry = _run(tmp_path, mission,
                         faults={"link_lost_during_led": True})

    hold = _hold_seconds(run)
    assert run.aborted
    assert run.abort_reason == "control_link_lost"
    assert run.abort_mode == "land"
    assert run.link_hold_started
    assert hold is not None and hold >= LINK_HOLD_SECONDS - 0.06
    assert run.drone.rig.led_on is False
    assert run.drone.alt <= 0.07
    # Landing in place, not a blind return to the start pad.
    assert math.dist((run.drone.x, run.drone.y), HOME) > 0.5
    action_id = mission["targets"][0]["action_id"]
    assert ActionRegistry(registry).get(action_id)["status"] == "uncertain"


def test_stale_localization_lands_at_once_and_leaves_uncertain(tmp_path):
    mission = build_bench_mission([(2.2, 3.0)])
    run, registry = _run(tmp_path, mission,
                         faults={"localization_lost_during_led": True})

    assert run.aborted
    assert run.abort_reason == "stale_localization"
    assert run.abort_mode == "land"
    assert run.link_hold_done_at is None
    assert run.drone.rig.led_on is False
    assert run.drone.alt <= 0.07
    action_id = mission["targets"][0]["action_id"]
    assert ActionRegistry(registry).get(action_id)["status"] == "uncertain"


def test_link_and_position_loss_together_never_returns_blind(tmp_path):
    mission = build_bench_mission([(2.2, 3.0)])
    run, registry = _run(
        tmp_path, mission,
        faults={"link_lost_during_led": True,
                "localization_lost_during_led": True})

    assert run.aborted
    assert run.abort_reason == "control_link_lost_stale_localization"
    assert run.abort_mode == "land"
    assert run.link_hold_done_at is None
    assert run.drone.alt <= 0.07
    assert math.dist((run.drone.x, run.drone.y), HOME) > 0.5
    action_id = mission["targets"][0]["action_id"]
    assert ActionRegistry(registry).get(action_id)["status"] == "uncertain"


def test_normal_operation_records_led_evidence(tmp_path):
    mission = build_bench_mission([(2.2, 3.0)])
    run, _ = _run(tmp_path, mission)

    confirmed = [a for a in run.actions if a.get("status") == "confirmed"]
    assert len(confirmed) == 1
    action = confirmed[0]
    assert action["led_continuous_s"] >= 1.95
    assert action["led_started_at_s"] <= action["led_ended_at_s"]
    assert action["max_distance_m"] <= TARGET_RADIUS
    assert action["spot_margin_m"] >= 0.0
    assert math.dist((action["actual_field"]["x"], action["actual_field"]["y"]),
                     (2.2, 3.0)) <= 0.06


def test_spot_margin_helper_rejects_a_bad_spot():
    assert _led_is_safe({"led_continuous_s": 2.0, "spot_margin_m": 0.0})
    assert not _led_is_safe({"led_continuous_s": 2.0, "spot_margin_m": -0.001})
    assert not _led_is_safe({"led_continuous_s": 1.5, "spot_margin_m": 0.10})
    assert not _led_is_safe({"led_continuous_s": 2.0})


def test_wrong_coordinate_frame_is_refused_before_takeoff(tmp_path):
    mission = build_bench_mission([(2.2, 3.0)])
    mission["coordinate_frame"] = "L"
    mission = rechecksum(mission)
    run, _ = _run(tmp_path, mission)

    assert run.failed
    assert run.t == 0.0
    assert run.actions == []
    assert any("coordinate_frame" in error for error in run.validation_errors)
    assert math.dist((run.drone.x, run.drone.y), HOME) < 1e-6


def test_registry_from_a_previous_process_blocks_the_repeat(tmp_path):
    mission = build_bench_mission([(2.2, 3.0)])
    registry = tmp_path / "registry_restart.json"

    first, _ = _run(tmp_path, mission, registry=registry)
    assert [a for a in first.actions if a.get("status") == "confirmed"]

    # A fresh executor reads the same file: this is the restart equivalent.
    second, _ = _run(tmp_path, mission, registry=registry)
    assert not second.failed
    assert not [a for a in second.actions if a.get("status") == "confirmed"]
    reasons = {a.get("reason") for a in second.actions}
    assert "duplicate_action_blocked" in reasons
    assert second.drone.alt <= 0.07


def test_read_layout_does_not_write_the_applied_layout():
    before = (scenario.LAYOUT_PATH.read_bytes()
              if scenario.LAYOUT_PATH.exists() else None)
    objects, starts = scenario.read_layout(ROOT / "data" / "layouts" / "final_a.json")
    after = (scenario.LAYOUT_PATH.read_bytes()
             if scenario.LAYOUT_PATH.exists() else None)

    assert before == after
    assert len(allowed_plots(objects)) == 6
    assert len(forbidden_plots(objects)) == 2
    assert len(non_a_plots(objects)) == 2
    assert set(starts) == {"recon", "executor"}


def test_best_attempt_is_selected_without_summing_targets():
    attempts = [
        {"attempt": "training", "safe": True, "confirmed_distinct": 4,
         "max_total_error_m": 0.03, "total_s": 50.0},
        {"attempt": "scored-1", "safe": True, "confirmed_distinct": 6,
         "max_total_error_m": 0.10, "total_s": 60.0},
        {"attempt": "scored-2", "safe": False, "confirmed_distinct": 9,
         "max_total_error_m": 0.01, "total_s": 40.0},
    ]
    best = _best_attempt(attempts)
    assert best["attempt"] == "scored-1"
    assert best["confirmed_distinct"] == 6  # not 4 + 6 + 9
    assert _best_attempt([a for a in attempts if not a["safe"]]) is None


def _cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "app.py", *args], cwd=ROOT,
        capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=180)


def test_only_rejects_a_scenario_from_the_other_profile():
    for args, hint in (
            (("--tests", "--only", "F4"), "--final"),
            (("--final", "--only", "C6"), "--tests"),
    ):
        result = _cli(*args)
        output = result.stdout + result.stderr
        assert result.returncode == 2, output
        assert hint in output, output


def test_only_rejects_an_unknown_scenario_id():
    result = _cli("--tests", "--only", "XX9")
    output = result.stdout + result.stderr
    assert result.returncode == 2, output
    assert "XX9" in output and "valid:" in output, output


def test_images_load_from_non_ascii_folders(tmp_path):
    # cv2.imread fails on Windows when the path has Cyrillic characters, so
    # the pipeline goes through numpy.  This guards the delivery folder name.
    import numpy as np

    from cv.image_io import read_image, write_image

    folder = tmp_path / "Финал_АТ11-2" / "кадры"
    folder.mkdir(parents=True)
    path = folder / "кадр.png"
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    image[:, :, 1] = 200

    assert write_image(path, image)
    loaded = read_image(path)
    assert loaded is not None
    assert loaded.shape == image.shape
    assert (loaded == image).all()
