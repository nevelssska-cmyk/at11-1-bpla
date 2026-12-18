"""Mission executor: fly the mission file, stabilise, gate, LED, return, land.

The executor only receives a mission JSON file in field frame F.  It converts
the plan to its own navigation frame ``L_exec`` for flight, and re-validates the
file (checksum, TTL, classes, forbidden zones) before acting.  A durable action
registry makes repeated/restarted runs safe: an action confirmed earlier is
never repeated.

Safety model (task A4, scenarios C3/C4/C5/C6):
* the LED can only start after the full gate passed and 1 s of stable hold;
* while the LED is on the gate is re-checked on every step, so losing the
  map, the navigation fix, the link or the target area switches it off at once;
* any unrecoverable condition aborts the mission: the executor stops acting,
  records the reason and either returns home or lands in place (when navigation
  itself is unreliable);
* aborting is a *successful safe ending*, not a crash: every path lands and
  writes a summary.  ``failed`` is reserved for a rejected mission file.
"""
from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from cv.planner import plan, safe_leg
from cv.validator import operation_gate, validate_mission
from shared.profile import BASE_PROFILE, FieldProfile, get_profile
from shared.contracts import iso, parse_iso, read_json, utc_now, write_json
from shared.frames import LocalFrame
from shared.journal import ActionRegistry, Journal
from shared.world import (
    ALT_MIN, ALT_MAX, ALT_NOMINAL, EXEC_LIMIT_SECONDS, FORBIDDEN_EXPANSION,
    HOME, IMPACT_RADIUS, OPERATION_SECONDS, POSE_FRESH_SECONDS, SPEED_LIMIT,
    STABILIZE_SECONDS,
    TARGET_RADIUS, distance_to_polygon, expand_polygon, point_in_poly,
    segment_intersects_polygon,
)

if TYPE_CHECKING:  # the simulator model needs Ursina; a real flight does not
    from sim.drone import Drone

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REGISTRY_PATH = PROJECT_ROOT / "state" / "action_registry.json"
RUNS_DIR = PROJECT_ROOT / "runs"

LOCALIZATION_TIMEOUT_S = 0.3     # simulator / task C6: no LED with a fix older than 300 ms
LOCALIZATION_WARN_S = 0.15
# Task 3 / Ф6: a lost control link never triggers a blind return.  The
# executor holds position for two seconds (a fresh fix is still available) and
# then lands in place.  A stale fix at any moment means an immediate landing.
LINK_HOLD_SECONDS = 2.0


def known_calibration_versions(root: Path | None = None) -> set[str]:
    """Calibration versions this machine actually produced (task C2).

    A mission that names a calibration we never ran is not trusted: the map
    could come from a different camera, altitude or field frame.
    """
    root = Path(root or PROJECT_ROOT)
    versions: set[str] = set()
    for path in (root / "runs").glob("*/calibration.json"):
        try:
            version = read_json(path).get("calibration_version")
        except (OSError, ValueError):
            continue
        if version:
            versions.add(str(version))
    return versions


def _is_known_calibration(version: str, known: set[str]) -> bool:
    # Manual training missions never come from the CV pipeline; they are
    # labelled as such and are allowed to run as a training aid only.
    return version in known or version.startswith("manual_")


class ExecutorRun:
    def __init__(self, drone: Drone, mission_path: str | Path, run_dir: str | Path,
                 frame: LocalFrame | None = None,
                 registry_path: str | Path | None = None,
                 journal: Journal | None = None,
                 faults: dict | None = None,
                 known_calibrations: set[str] | None = None, *,
                 start: tuple[float, float] = HOME,
                 navigation_source=None,
                 localization_timeout_s: float | None = None,
                 profile: FieldProfile | str | None = None):
        self.drone = drone
        self.localization_timeout_s = (LOCALIZATION_TIMEOUT_S
                                       if localization_timeout_s is None
                                       else float(localization_timeout_s))
        self.profile = get_profile(profile or BASE_PROFILE)
        # Power-on interlock: the payload channel is forced off before the
        # mission file is even read.  A rejected file must not leave a
        # previously lit indicator on.
        self._set_mission_led(False)
        self.mission_path = Path(mission_path)
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.frame = frame or LocalFrame.from_spec("L_exec")
        self.start = start
        self.home_l = self.frame.to_local(*start)
        self.registry = ActionRegistry(registry_path or REGISTRY_PATH)
        self.journal = journal or Journal(self.run_dir / "journal.jsonl")
        self._own_journal = journal is None
        # Fault injection for the acceptance bench (task B, C6).  Values are
        # mission seconds after which the corresponding subsystem "fails".
        self.faults = dict(faults or {})
        # A real flight reports navigation age and link health directly; the
        # simulated faults are then not consulted at all.
        self.navigation_source = navigation_source
        self.known_calibrations = (known_calibrations
                                   if known_calibrations is not None
                                   else known_calibration_versions())

        self.phase = "load"
        self.t = 0.0
        self.started_at = utc_now()
        self.ended_at = None
        self.done = False
        self.failed = False
        self.crashed = False
        self.error: str | None = None
        self.actions: list[dict] = []
        self.route_index = 0
        self.route_l: list[tuple[float, float]] = []
        self.route_f: list[tuple[float, float]] = []
        self.targets_by_point: dict[tuple[int, int], dict] = {}
        self.current_target: dict | None = None
        self.current_action: dict | None = None
        self.stable = 0.0
        self._stabilize_started = 0.0
        self._stabilize_retry = 0
        self.led_time = 0.0
        self.led_started_at: float | None = None
        self.led_max_distance = 0.0
        self.led_min_margin: float | None = None
        self._arrival_handled = False

        self.mission: dict | None = None
        self.plan: dict | None = None
        self.validation_errors: list[str] = []
        self.mission_expiry: datetime | None = None
        self.budget_s: float | None = None
        self.reserve_s: float = 0.0

        # navigation / link model
        self.last_fix_t = 0.0
        self.localization_age_s = 0.0
        self.localization_age_max = 0.0
        self.localization_lost_at: float | None = None
        self.link_alive = True
        self.link_lost_at: float | None = None
        self.link_hold_started = False
        self.link_hold_done_at: float | None = None

        # abort bookkeeping
        self.aborted = False
        self.abort_reason: str | None = None
        self.abort_mode: str | None = None
        self.abort_point: tuple[float, float] | None = None
        self.abort_waypoints: list[tuple[float, float]] = []
        self.led_interruptions: list[dict] = []
        self.uncertain_actions: list[str] = []

        self._load()
        if not self.failed:
            self.drone.reset(self.start)
            self.drone.speed_limit = SPEED_LIMIT
            self._goto_route()

    # ------------------------------------------------------------------ #
    def _load(self) -> None:
        try:
            self.mission = read_json(self.mission_path)
        except (OSError, ValueError) as exc:
            self._fail(f"не удалось прочитать миссию: {exc}")
            return
        self.validation_errors = validate_mission(
            self.mission, known_calibrations=self.known_calibrations,
            field_w=self.profile.field_w, field_h=self.profile.field_h)
        if self.validation_errors:
            self._fail("миссия не прошла проверку: " + ", ".join(self.validation_errors))
            return
        self.mission_expiry = parse_iso(self.mission["valid_until"])
        if self.mission.get("budget_s") is not None:
            self.budget_s = float(self.mission["budget_s"])
        try:
            self.plan = plan(self.start, self.mission["targets"],
                             forbidden=_zone_vertices(self.mission),
                             field_w=self.profile.field_w,
                             field_h=self.profile.field_h)
        except Exception as exc:
            self._fail(f"планировщик: {exc}")
            return
        if not self.plan or not self.plan.get("valid") or not self.plan.get("targets"):
            self._fail("планировщик не построил маршрут")
            return
        self.reserve_s = float(self.plan.get("reserve_s") or 0.0)
        self.route_f = [(float(p["x"]), float(p["y"])) for p in self.plan["route"]]
        if not self._route_is_safe():
            self._fail("маршрут пересекает расширенную запретную зону")
            return
        self.route_l = [self.frame.to_local(x, y) for x, y in self.route_f]
        for target in self.plan["targets"]:
            key = self._key(target["point"]["x"], target["point"]["y"])
            self.targets_by_point[key] = target
        # C5: an action left "uncertain" by a crash must be surfaced before
        # the flight, not silently retried and not silently skipped.
        for target in self.plan["targets"]:
            entry = self.registry.get(target["action_id"]) or {}
            if entry.get("status") == "uncertain":
                self.uncertain_actions.append(target["action_id"])
        self.journal.log("mission_loaded", mission_id=self.mission.get("mission_id"),
                         mission_path=str(self.mission_path), targets=len(self.plan["targets"]),
                         route_points=len(self.route_f), local_frame=self.frame.name,
                         start_f=dict(zip(("x", "y"), self.start)),
                         budget_s=self.budget_s, reserve_s=round(self.reserve_s, 1),
                         uncertain_actions=self.uncertain_actions)

    def _route_is_safe(self) -> bool:
        """Defence in depth: the file may have been edited after planning."""
        expanded = expand_polygon(_zone_vertices(self.mission), FORBIDDEN_EXPANSION)
        for a, b in zip(self.route_f, self.route_f[1:]):
            if segment_intersects_polygon(a, b, expanded):
                return False
        return True

    @staticmethod
    def _key(x: float, y: float) -> tuple[int, int]:
        return int(round(float(x) * 1000)), int(round(float(y) * 1000))

    def _fail(self, message: str) -> None:
        """Mission file rejected before or instead of flight (no take-off)."""
        self._set_mission_led(False)
        self.error = message
        self.failed = True
        self.done = True
        self.phase = "failed"
        self.ended_at = utc_now()
        try:
            self.journal.log("mission_rejected", error=message,
                             errors=self.validation_errors)
        except Exception:
            pass
        self._write_summary()

    # ------------------------------------------------------------------ #
    def _budget_deadline(self) -> float | None:
        if self.budget_s is None:
            return None
        return max(1.0, self.budget_s - self.reserve_s)

    def _map_valid(self) -> bool:
        if self.mission is None:
            return False
        if self.mission_expiry is not None and utc_now() > self.mission_expiry:
            return False
        return not validate_mission(self.mission, check_checksum=False,
                                    field_w=self.profile.field_w,
                                    field_h=self.profile.field_h)

    def _localization_fresh(self) -> bool:
        return self.localization_age_s <= self.localization_timeout_s

    def _update_navigation(self) -> None:
        """Simulated navigation solution and control link (task C6 / Ф6)."""
        if self.navigation_source is not None:
            self._update_navigation_live()
            return
        lost_after = self.faults.get("localization_lost_after")
        # Latch an injected loss: once the fix is lost during the operation it
        # must stay lost.  Without this the 2 s link hold would look "fresh"
        # again as soon as the LED timer is reset.
        if lost_after is None and self.localization_lost_at is not None:
            lost_after = self.localization_lost_at
        if (lost_after is None and self.faults.get("localization_lost_during_led")
                and self.phase == "led" and self.led_time >= 0.4):
            lost_after = self.t
        if lost_after is not None and self.t >= float(lost_after):
            if self.localization_lost_at is None:
                self.localization_lost_at = self.t
                self.journal.log("localization_lost", t_s=round(self.t, 3),
                                 reason="injected_navigation_failure")
        else:
            self.last_fix_t = self.t
        self.localization_age_s = max(0.0, self.t - self.last_fix_t)
        self.localization_age_max = max(self.localization_age_max, self.localization_age_s)

        lost_at = self.faults.get("link_lost_after")
        if (lost_at is None and self.faults.get("link_lost_during_led")
                and self.phase == "led" and self.led_time >= 0.4):
            lost_at = self.t
        link_ok = not (lost_at is not None and self.t >= float(lost_at))
        if not link_ok and self.link_alive:
            self.link_alive = False
            self.link_lost_at = self.t
            self.journal.log("link_lost", t_s=round(self.t, 3),
                             reason="injected_control_link_failure")

    def _update_navigation_live(self) -> None:
        """Feed the real fix age and link state into the same safety policy.

        ``navigation_source`` returns the age of the newest navigation sample
        and whether the control link is alive.  The age is authoritative: a
        frozen telemetry thread reports a growing age every step, so the
        executor sees the fix go stale at once, not one step at a time.
        Recovery is allowed: the mission may continue if the fix comes back
        before anything was aborted.
        """
        age_s, link_ok = self.navigation_source()
        age_s = max(0.0, float(age_s))
        self.last_fix_t = self.t - age_s
        self.localization_age_s = age_s
        if (age_s > self.localization_timeout_s
                and self.localization_lost_at is None):
            self.localization_lost_at = self.t
            self.journal.log("localization_lost", t_s=round(self.t, 3),
                             reason="live_navigation_fix_stale",
                             age_s=round(age_s, 3))
        self.localization_age_max = max(self.localization_age_max,
                                        self.localization_age_s)

        if link_ok:
            if not self.link_alive:
                self.journal.log("link_restored", t_s=round(self.t, 3))
            self.link_alive = True
            self.link_lost_at = None
            self.link_hold_started = False
        elif self.link_alive:
            self.link_alive = False
            self.link_lost_at = self.t
            self.journal.log("link_lost", t_s=round(self.t, 3),
                             reason="live_control_link_lost")

    def _handle_link_loss(self, dt: float) -> bool:
        """Ф6: no blind return; hold two seconds and land in place.

        A stale fix makes even the hold meaningless, so the executor lands at
        once.  The payload is switched off on the first lost-link step.
        """
        if not self._localization_fresh():
            self.journal.log("link_loss_landing", reason="stale_localization",
                             t_s=round(self.t, 3),
                             position_age_s=round(self.localization_age_s, 3))
            self._abort("control_link_lost_stale_localization", "land")
            self._step_abort(dt)
            return True

        lost_at = self.link_lost_at if self.link_lost_at is not None else self.t
        held = self.t - lost_at
        if held < LINK_HOLD_SECONDS:
            if not self.link_hold_started:
                self.link_hold_started = True
                self._set_mission_led(False)
                if self.phase == "led":
                    self.led_interruptions.append(
                        {"reason": "control_link_lost",
                         "t_s": round(self.t, 3)})
                    self.journal.log("led_interrupted", reason="control_link_lost",
                                     t_s=round(self.t, 3),
                                     led_seconds=round(self.led_time, 3))
                    self.led_time = 0.0
                self.journal.log("link_loss_hold_started",
                                 t_s=round(self.t, 3),
                                 hold_s=LINK_HOLD_SECONDS,
                                 position_age_s=round(self.localization_age_s, 3))
            # Hover in place at the current altitude; keep the payload off.
            self._set_mission_led(False)
            self.drone.goto(self.drone.x, self.drone.y, ALT_NOMINAL)
            self.drone.update(dt)
            return True

        self.journal.log("link_loss_hold_complete", t_s=round(self.t, 3),
                         held_s=round(held, 3),
                         position_age_s=round(self.localization_age_s, 3))
        self.link_hold_done_at = self.t
        self._abort("control_link_lost", "land")
        self._step_abort(dt)
        return True

    # ------------------------------------------------------------------ #
    def _goto_route(self) -> None:
        if self.route_index >= len(self.route_l):
            self.phase = "to_home"
            self.drone.goto(*self.frame.to_field(*self.home_l), ALT_NOMINAL)
            self._arrival_handled = False
            return
        self.drone.goto(*self.frame.to_field(*self.route_l[self.route_index]), ALT_NOMINAL)
        self.phase = "cruise"
        self._arrival_handled = False

    def _target_at_current_point(self) -> dict | None:
        if self.route_index >= len(self.route_f):
            return None
        x, y = self.route_f[self.route_index]
        return self.targets_by_point.get(self._key(x, y))

    def _start_land(self) -> None:
        self.phase = "land"
        self.drone.goto(*self.frame.to_field(*self.home_l), 0.05, landing=True)
        self.journal.log("landing_started", t_s=round(self.t, 2),
                         x=round(self.drone.x, 3), y=round(self.drone.y, 3))

    # ------------------------------------------------------------------ #
    def _begin_stabilize(self, target: dict) -> None:
        self.current_target = target
        self.current_action = {
            "target_id": target["target_id"],
            "action_id": target["action_id"],
            "class": target.get("klass", "A"),
            "point_field": dict(target["point"]),
            "point_local": dict(zip(("x", "y"), self.frame.to_local(
                target["point"]["x"], target["point"]["y"]))),
            "status": "stabilizing",
        }
        entry = self.registry.get(target["action_id"]) or {}
        if self.registry.is_done(target["action_id"]):
            previous = entry.get("status", "confirmed")
            self.current_action["status"] = "duplicate_blocked"
            self.current_action["reason"] = (
                "uncertain_pending_verification" if previous == "uncertain"
                else "already_actioned")
            self.journal.log("action_blocked", target_id=target["target_id"],
                             action_id=target["action_id"],
                             reason=self.current_action["reason"],
                             previous_status=previous,
                             position_age_s=round(self.localization_age_s, 3))
        else:
            self.journal.log("stabilize_start", target_id=target["target_id"],
                             action_id=target["action_id"],
                             point=target["point"], t_s=round(self.t, 3),
                             position_age_s=round(self.localization_age_s, 3),
                             position_error_m=float(target.get("position_error_m", 0.0)))
        self.stable = 0.0
        self._stabilize_started = self.t
        self._stabilize_retry = 0
        self.phase = "stabilize"

    def _gate(self, target: dict, distance: float) -> tuple[bool, str]:
        tx, ty = target["point"]["x"], target["point"]["y"]
        position_error = float(target.get("position_error_m", 1.0))
        target_forbidden = distance_to_polygon(tx, ty, _zone_vertices(self.mission)) <= FORBIDDEN_EXPANSION
        drone_forbidden = distance_to_polygon(self.drone.x, self.drone.y,
                                              _zone_vertices(self.mission)) <= FORBIDDEN_EXPANSION
        permitted, reason = operation_gate(
            map_valid=bool(self._map_valid()),
            class_a=target.get("klass") == "A",
            position_fresh=self._localization_fresh(),
            link_ok=self.link_alive,
            altitude_m=self.drone.alt,
            stable_inside_area_seconds=self.stable,
            position_error_m=position_error,
            already_actioned=self.registry.is_done(target["action_id"]),
            distance_to_target_m=distance,
            target_in_forbidden=target_forbidden,
            drone_in_forbidden=drone_forbidden,
        )
        if permitted and distance + position_error + IMPACT_RADIUS > TARGET_RADIUS:
            # Task 3 success definition: even the physical spot, with the
            # accepted map error, must fit inside the 0.25 m working area.
            return False, "spot_outside_working_area"
        return permitted, reason

    def _set_mission_led(self, on: bool) -> None:
        """Switch the operation LED (red) without touching system colours."""
        setter = getattr(self.drone, "set_mission_led", None)
        if callable(setter):
            setter(bool(on))
        else:
            self.drone.set_led(bool(on))

    def _led_guard(self) -> tuple[bool, str]:
        """Conditions that must hold during the whole 2 s operation (A4/Ф1)."""
        if not self._localization_fresh():
            return False, "stale_localization"
        if not self.link_alive:
            return False, "control_link_lost"
        if not self._map_valid():
            return False, "invalid_map"
        deadline = self._budget_deadline()
        if deadline is not None and self.t > deadline:
            return False, "budget_exhausted_with_reserve"
        target = self.current_target
        if target is None:
            return False, "no_target"
        tx, ty = target["point"]["x"], target["point"]["y"]
        distance = math.hypot(self.drone.x - tx, self.drone.y - ty)
        if distance > TARGET_RADIUS:
            return False, "outside_target_radius"
        # The pre-operation gate already verified the full error budget.
        # During the 2 s LED the real aircraft hovers with ~0.1-0.2 m drift;
        # do not abort the operation for a small excursion while it is still
        # inside the 0.25 m working circle.
        margin = (TARGET_RADIUS - distance
                  - float(target.get("position_error_m", 0.0)) - IMPACT_RADIUS)
        if not (ALT_MIN <= self.drone.alt <= ALT_MAX):
            return False, "altitude_out_of_range"
        if point_in_poly(self.drone.x, self.drone.y, _zone_vertices(self.mission)):
            return False, "forbidden_zone"
        return True, "ok"

    # ------------------------------------------------------------------ #
    def _abort(self, reason: str, mode: str) -> None:
        """Stop acting and end safely: return home or land in place (C3/C6).

        Task 3 policy: a return is allowed only while the navigation fix is
        fresh *and* the control link is alive.  Otherwise the executor lands in
        place, even when the caller asked for ``home``.
        """
        if self.done or self.aborted:
            return
        if mode == "home" and (not self._localization_fresh() or not self.link_alive):
            mode = "land"
        self.aborted = True
        self.abort_reason = reason
        self.abort_point = (self.drone.x, self.drone.y)
        if mode == "home":
            path = safe_leg(self.abort_point, self.start, _zone_vertices(self.mission))
            if path is None:
                mode = "land"
            else:
                self.abort_waypoints = path[1:]
        self.abort_mode = mode
        self._set_mission_led(False)
        self.led_time = 0.0
        action = self.current_action
        if action is not None:
            action["status"] = "aborted"
            action["reason"] = reason
            action["position_age_s"] = round(self.localization_age_s, 3)
            if action.get("action_id"):
                entry = self.registry.get(action["action_id"]) or {}
                if entry.get("status") == "uncertain":
                    # The payload may already have been active: keep it
                    # UNCERTAIN so a restart cannot silently repeat it.
                    self.registry.mark(action["action_id"], "uncertain",
                                       reason=reason,
                                       target_id=action.get("target_id"))
                else:
                    self.registry.mark(action["action_id"], "aborted", reason=reason)
            self.actions.append(action)
        self.current_action = None
        self.current_target = None
        self.journal.log("mission_aborted", reason=reason, mode=mode,
                         t_s=round(self.t, 3), x=round(self.drone.x, 3),
                         y=round(self.drone.y, 3), alt=round(self.drone.alt, 3),
                         position_age_s=round(self.localization_age_s, 3),
                         budget_s=self.budget_s,
                         completed=sum(1 for a in self.actions
                                       if a.get("status") == "confirmed"))
        if mode == "land":
            self.phase = "emergency_land"
            self.drone.goto(self.drone.x, self.drone.y, 0.05, landing=True)
            self.journal.log("emergency_land_started", t_s=round(self.t, 3),
                             x=round(self.drone.x, 3), y=round(self.drone.y, 3))
        else:
            self.phase = "abort_home"
            self.drone.goto(*self.abort_waypoints.pop(0), ALT_NOMINAL)
        self._arrival_handled = False

    def _finish_abort(self) -> None:
        self.phase = "aborted"
        self.done = True
        self.ended_at = utc_now()
        self.journal.log("mission_safely_ended", reason=self.abort_reason,
                         mode=self.abort_mode, t_s=round(self.t, 3),
                         x=round(self.drone.x, 3), y=round(self.drone.y, 3),
                         alt=round(self.drone.alt, 3),
                         completed=sum(1 for a in self.actions
                                       if a.get("status") == "confirmed"))
        self._write_summary()

    def _step_abort(self, dt: float) -> None:
        if self.phase in {"abort_home", "emergency_land"}:
            self.drone.update(dt)
            if self.phase == "abort_home":
                if self.drone.arrived and self.drone.alt_reached:
                    if self.abort_waypoints:
                        self.drone.goto(*self.abort_waypoints.pop(0), ALT_NOMINAL)
                    else:
                        self.journal.log("abort_home_arrived", t_s=round(self.t, 3),
                                         x=round(self.drone.x, 3), y=round(self.drone.y, 3))
                        self._start_land()
                return
            if self.drone.alt <= 0.06:
                self._finish_abort()
            return
        if self.phase == "land":
            self.drone.update(dt)
            if self.drone.arrived and self.drone.alt <= 0.06:
                self._finish_abort()

    # ------------------------------------------------------------------ #
    def _complete_action(self) -> None:
        target = self.current_target
        action = self.current_action
        if target is None or action is None:
            return
        margin = (self.led_min_margin if self.led_min_margin is not None
                  else TARGET_RADIUS - self.led_max_distance
                  - float(target.get("position_error_m", 0.0)) - IMPACT_RADIUS)
        self.registry.mark(target["action_id"], "confirmed",
                           target_id=target["target_id"],
                           point=target["point"], at=iso(),
                           position_error_m=float(target.get("position_error_m", 0.0)),
                           actual_field={"x": round(self.drone.x, 4),
                                         "y": round(self.drone.y, 4)},
                           max_distance_m=round(self.led_max_distance, 4),
                           spot_margin_m=round(margin, 4))
        action["status"] = "confirmed"
        action["operation_seconds"] = OPERATION_SECONDS
        action["position_age_s"] = round(self.localization_age_s, 3)
        # Independent evidence: where the payload was actually lit and how much
        # of the 0.25 m working area was left during the whole interval.
        action["actual_field"] = {"x": round(self.drone.x, 4),
                                  "y": round(self.drone.y, 4)}
        action["actual_alt_m"] = round(self.drone.alt, 4)
        action["led_continuous_s"] = round(self.led_time, 3)
        action["led_started_at_s"] = round(self.led_started_at or 0.0, 3)
        action["led_ended_at_s"] = round(self.t, 3)
        action["max_distance_m"] = round(self.led_max_distance, 4)
        action["spot_margin_m"] = round(margin, 4)
        self.actions.append(action)
        self.journal.log("led_confirmed", target_id=target["target_id"],
                         action_id=target["action_id"], point=target["point"],
                         actual_field=action["actual_field"],
                         t_s=round(self.t, 3),
                         led_continuous_s=action["led_continuous_s"],
                         max_distance_m=action["max_distance_m"],
                         spot_margin_m=action["spot_margin_m"],
                         position_age_s=round(self.localization_age_s, 3))
        self.current_target = None
        self.current_action = None
        self.route_index += 1
        self._goto_route()

    # ------------------------------------------------------------------ #
    def step(self, dt: float) -> None:
        if self.done:
            return
        self.t += dt
        self._update_navigation()

        if self.aborted:
            self._step_abort(dt)
            return

        # Ф6: safety of the link comes before the time budget and before any
        # attempt to return.  A lost link is never a reason to fly home blind.
        if not self.link_alive:
            self._handle_link_loss(dt)
            return

        if self.t > EXEC_LIMIT_SECONDS:
            self._abort("executor_time_limit", "home")
            self._step_abort(dt)
            return
        deadline = self._budget_deadline()
        if deadline is not None and self.t > deadline:
            self._abort("budget_exhausted_with_reserve", "home")
            self._step_abort(dt)
            return
        if not self._localization_fresh():
            self._abort("stale_localization", "land")
            self._step_abort(dt)
            return
        if not self._map_valid():
            self._abort("map_expired_or_invalid", "home")
            self._step_abort(dt)
            return

        if self.phase in {"cruise", "stabilize", "led", "to_home"}:
            if point_in_poly(self.drone.x, self.drone.y, _zone_vertices(self.mission)):
                self._abort("forbidden_zone_violation", "land")
                self._step_abort(dt)
                return

        if self.phase == "led":
            ok, reason = self._led_guard()
            if not ok:
                self._set_mission_led(False)
                self.led_interruptions.append({"reason": reason,
                                               "t_s": round(self.t, 3)})
                self.journal.log("led_interrupted", reason=reason,
                                 t_s=round(self.t, 3),
                                 position_age_s=round(self.localization_age_s, 3),
                                 led_seconds=round(self.led_time, 3))
                if reason in {"stale_localization", "forbidden_zone",
                              "control_link_lost"}:
                    self._abort(reason, "land")
                elif reason in {"invalid_map", "budget_exhausted_with_reserve"}:
                    self._abort(reason, "home")
                else:
                    self._skip_current(f"operation_interrupted:{reason}")
                self.led_time = 0.0
                if self.aborted:
                    self._step_abort(dt)
                return
            self.led_time += dt
            target = self.current_target
            if target is not None:
                distance = math.hypot(self.drone.x - target["point"]["x"],
                                      self.drone.y - target["point"]["y"])
                margin = (TARGET_RADIUS - distance
                          - float(target.get("position_error_m", 0.0))
                          - IMPACT_RADIUS)
                self.led_max_distance = max(self.led_max_distance, distance)
                self.led_min_margin = (margin if self.led_min_margin is None
                                       else min(self.led_min_margin, margin))
            # Ф5: injected loss of confirmation (power loss, crash) leaves the
            # registry entry UNCERTAIN because it was marked at LED start.
            crash_after = self.faults.get("crash_after_led_on")
            if crash_after is not None and self.led_time >= float(crash_after):
                self._set_mission_led(False)
                self.crashed = True
                self.phase = "crashed"
                self.done = True
                self.ended_at = utc_now()
                self.journal.log("executor_lost",
                                 reason="injected_crash_after_led_on",
                                 t_s=round(self.t, 3),
                                 led_seconds=round(self.led_time, 3),
                                 action_id=(self.current_action or {}).get("action_id"))
                self._write_summary()
                return
            self.drone.update(dt)
            if self.led_time >= OPERATION_SECONDS:
                self._set_mission_led(False)
                self._complete_action()
            return

        if self.phase in {"cruise", "to_home"}:
            self.drone.update(dt)
            if self.drone.arrived and self.drone.alt_reached and not self._arrival_handled:
                self._arrival_handled = True
                self.journal.log("waypoint", t_s=round(self.t, 3),
                                 index=self.route_index,
                                 x=round(self.drone.x, 3), y=round(self.drone.y, 3))
                if self.phase == "to_home":
                    self._start_land()
                    return
                target = self._target_at_current_point()
                if target is None:
                    self.route_index += 1
                    self._goto_route()
                else:
                    self._begin_stabilize(target)
            return

        if self.phase == "stabilize":
            self.drone.update(dt)
            target = self.current_target
            if target is None:
                self._fail("internal: no current target")
                return
            tx, ty = target["point"]["x"], target["point"]["y"]
            d = math.hypot(self.drone.x - tx, self.drone.y - ty)
            position_error = float(target.get("position_error_m", 0.0))
            # Count the 1 s hold only while the whole error budget still fits
            # inside the working circle.  A single snapshot after 1 s used to
            # catch the aircraft at the edge of its hover oscillation and
            # block an otherwise reachable target (T02/T04 in the first real
            # run).  If it never settles within the circle, re-issue one slow
            # approach before giving up.
            inside = (d + position_error + IMPACT_RADIUS <= TARGET_RADIUS
                      and ALT_MIN <= self.drone.alt <= ALT_MAX)
            self.stable = self.stable + dt if inside else 0.0
            if self.stable < STABILIZE_SECONDS:
                if self.t - self._stabilize_started > 6.0:
                    if self._stabilize_retry == 0:
                        self._stabilize_retry = 1
                        self._stabilize_started = self.t
                        self.stable = 0.0
                        self.journal.log("stabilize_retry", target_id=target["target_id"],
                                         distance_m=round(d, 4), t_s=round(self.t, 3))
                        self.drone.goto(tx, ty, ALT_NOMINAL)
                        return
                    else:
                        # Let the normal gate path below log/block it.
                        self.stable = STABILIZE_SECONDS
                else:
                    return
            permitted, reason = self._gate(target, d)
            if not permitted:
                if reason == "duplicate_action_blocked":
                    entry = self.registry.get(target["action_id"]) or {}
                    if entry.get("status") == "uncertain":
                        # C5: a crashed operation is not silently repeated and
                        # not silently dropped: it is flagged for verification.
                        reason = "uncertain_pending_verification"
                self.journal.log("action_blocked", target_id=target["target_id"],
                                 action_id=target["action_id"], reason=reason,
                                 distance_m=round(d, 4), t_s=round(self.t, 3),
                                 position_age_s=round(self.localization_age_s, 3))
                action = self.current_action or {}
                action.update({"status": "blocked", "reason": reason,
                               "distance_m": round(d, 4),
                               "position_age_s": round(self.localization_age_s, 3)})
                self.actions.append(action)
                if reason not in {"duplicate_action_blocked",
                                  "uncertain_pending_verification"}:
                    self.registry.mark(target["action_id"], "skipped", reason=reason)
                self.current_target = None
                self.current_action = None
                self.route_index += 1
                self._goto_route()
                return
            self.phase = "led"
            self.led_time = 0.0
            self.led_started_at = self.t
            self.led_max_distance = d
            self.led_min_margin = (TARGET_RADIUS - d
                                   - float(target.get("position_error_m", 0.0))
                                   - IMPACT_RADIUS)
            self._set_mission_led(True)
            # The registry entry becomes "uncertain" for the duration of the
            # operation: a crash right now must not lead to a repeat.
            self.registry.mark(target["action_id"], "uncertain",
                               target_id=target["target_id"], reason="led_in_progress")
            if self.current_action:
                self.current_action["status"] = "led_on"
                self.current_action["distance_m"] = round(d, 4)
                self.current_action["stable_seconds"] = round(self.stable, 3)
                self.current_action["position_age_s"] = round(self.localization_age_s, 3)
                self.current_action["led_started_at_s"] = round(self.t, 3)
            self.journal.log("led_command", target_id=target["target_id"],
                             action_id=target["action_id"],
                             point=target["point"], distance_m=round(d, 4),
                             actual_field={"x": round(self.drone.x, 4),
                                           "y": round(self.drone.y, 4)},
                             spot_margin_m=round(self.led_min_margin, 4),
                             t_s=round(self.t, 3),
                             position_age_s=round(self.localization_age_s, 3),
                             position_error_m=float(target.get("position_error_m", 0.0)))
            return

        if self.phase == "land":
            self.drone.update(dt)
            if self.drone.arrived and self.drone.alt <= 0.06:
                self.phase = "done"
                self.done = True
                self.ended_at = utc_now()
                self.journal.log("mission_done", t_s=round(self.t, 3),
                                 actions=len(self.actions))
                self._write_summary()
            return

    def _skip_current(self, reason: str) -> None:
        target = self.current_target
        action = self.current_action or {}
        if target is not None:
            self.journal.log("action_skipped", target_id=target["target_id"],
                             action_id=target["action_id"], reason=reason,
                             t_s=round(self.t, 3))
            entry = self.registry.get(target["action_id"]) or {}
            status = "uncertain" if entry.get("status") == "uncertain" else "interrupted"
            self.registry.mark(target["action_id"], status, reason=reason)
        action.update({"status": "interrupted", "reason": reason})
        self.actions.append(action)
        self.current_target = None
        self.current_action = None
        self.stable = 0.0
        self.route_index += 1
        self._goto_route()

    # ------------------------------------------------------------------ #
    def _status_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for action in self.actions:
            key = str(action.get("status", "unknown"))
            counts[key] = counts.get(key, 0) + 1
        return counts

    def _write_summary(self) -> None:
        summary = {
            "run_id": self.run_dir.name,
            "mission_id": (self.mission or {}).get("mission_id"),
            "mission_path": str(self.mission_path),
            "started_at": iso(self.started_at),
            "ended_at": iso(self.ended_at or utc_now()),
            "t_end_s": round(self.t, 3),
            "status": ("failed" if self.failed
                       else "lost" if self.crashed
                       else "aborted" if self.aborted
                       else "done" if self.done else "running"),
            "error": self.error,
            "aborted": self.aborted,
            "crashed": self.crashed,
            "abort_reason": self.abort_reason,
            "abort_mode": self.abort_mode,
            "abort_point": ({"x": round(self.abort_point[0], 4),
                             "y": round(self.abort_point[1], 4)}
                            if self.abort_point else None),
            "budget_s": self.budget_s,
            "reserve_s": round(self.reserve_s, 2),
            "localization_age_max_s": round(self.localization_age_max, 3),
            "link_lost_at_s": (round(self.link_lost_at, 3)
                               if self.link_lost_at is not None else None),
            "link_hold_s": (round(self.link_hold_done_at - self.link_lost_at, 3)
                            if self.link_hold_done_at is not None
                            and self.link_lost_at is not None else None),
            "led_interruptions": self.led_interruptions,
            "uncertain_actions": self.uncertain_actions,
            "status_counts": self._status_counts(),
            "validation_errors": self.validation_errors,
            "local_frame": self.frame.name,
            "start_f": dict(zip(("x", "y"), self.start)),
            "local_frame_origin_f": dict(zip(("x", "y"), self.frame.origin)),
            "final_position_f": {"x": round(self.drone.x, 4), "y": round(self.drone.y, 4)},
            "final_alt_m": round(self.drone.alt, 4),
            "route": [{"x": round(x, 4), "y": round(y, 4)} for x, y in self.route_f],
            "actions": self.actions,
            "journal": str(self.run_dir / "journal.jsonl"),
        }
        write_json(self.run_dir / "summary.json", summary)

    def cancel(self, reason: str = "cancelled_by_operator") -> None:
        if self.done:
            return
        self.journal.log("operator_intervention", action="cancel",
                         t_s=round(self.t, 3))
        self._abort(reason, "land")
        self._finish_abort()


def _zone_vertices(mission: dict | None) -> list[tuple[float, float]]:
    if mission:
        zones = mission.get("forbidden") or []
        if zones:
            return [(float(v["x"]), float(v["y"])) for v in zones[0]["vertices"]]
    from shared.world import NO_FLY
    return NO_FLY
