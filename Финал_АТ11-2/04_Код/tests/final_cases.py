"""Task 3 final profile: Ф1-Ф6, attempts, independent evidence.

The canonical bench (C1-C8) is the deliverable of task 2.  This module adds the
in-person final profile on top of it and never replaces the C scenarios.

The profile deliberately keeps the *current* field layout (or an explicitly
imported ground-truth file); it does not reset the stand to the base layout.
Evaluation code may read the layout because it judges the pipeline from the
outside.  The CV pipeline still sees only the captured frames.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

from cv.validator import validate_mission
from shared.contracts import iso, new_id, parse_iso, utc_now, write_json
from shared.journal import ActionRegistry
from shared.world import (
    EXEC_LIMIT_SECONDS, FORBIDDEN_EXPANSION, IMPACT_RADIUS, NO_FLY,
    PROCESS_LIMIT_SECONDS, RECON_LIMIT_SECONDS, TARGET_RADIUS,
    distance_to_polygon,
)

from .cases import (
    BenchCase, BenchContext, CaseFailure, CaseResult, _confirmed, _result,
    rechecksum,
)

PASS = "PASS"
FAIL = "FAIL"

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DISPLAY = {"F1": "Ф1", "F2": "Ф2", "F3": "Ф3",
           "F4": "Ф4", "F5": "Ф5", "F6": "Ф6"}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def allowed_plots(layout: list[dict]) -> list[dict]:
    """A plots outside the expanded no-fly zone (ground truth, eval only)."""
    return [o for o in layout
            if str(o.get("klass")) == "A"
            and distance_to_polygon(float(o["x"]), float(o["y"]), NO_FLY)
            > FORBIDDEN_EXPANSION]


def forbidden_plots(layout: list[dict]) -> list[dict]:
    return [o for o in layout
            if str(o.get("klass")) == "A"
            and distance_to_polygon(float(o["x"]), float(o["y"]), NO_FLY)
            <= FORBIDDEN_EXPANSION]


def non_a_plots(layout: list[dict]) -> list[dict]:
    return [o for o in layout if str(o.get("klass")) in {"B", "U"}]


def _xy(point: dict | None) -> tuple[float, float] | None:
    if not point or "x" not in point or "y" not in point:
        return None
    return float(point["x"]), float(point["y"])


def _nearest_plot(position: tuple[float, float], plots: list[dict]):
    best = None
    best_distance = float("inf")
    for plot in plots:
        distance = math.dist(position, (float(plot["x"]), float(plot["y"])))
        if distance < best_distance:
            best, best_distance = plot, distance
    return best, best_distance


def _mission_end(mission: dict):
    try:
        return parse_iso(mission["valid_until"])
    except (KeyError, TypeError, ValueError):
        return None


def _write_attempt_manifest(ctx: BenchContext) -> Path:
    path = ctx.dir / "final_attempts.json"
    write_json(path, {
        "profile": "F",
        "generated_at": iso(),
        "layout": [dict(o) for o in ctx.app.layout],
        "starts": {role: {"x": x, "y": y} for role, (x, y) in ctx.app.starts.items()},
        "attempts": ctx.attempts,
    })
    return path


def _led_is_safe(action: dict) -> bool:
    try:
        led_s = float(action.get("led_continuous_s", 0.0))
        margin = float(action.get("spot_margin_m", -1.0))
    except (TypeError, ValueError):
        return False
    return led_s >= 1.95 and margin >= -1e-6


# --------------------------------------------------------------------------- #
# F1: linked mission, three attempts
# --------------------------------------------------------------------------- #
def _assess_attempt(ctx: BenchContext, label: str, run, mission: dict,
                    recon_s: float, cv_s: float) -> dict:
    layout = ctx.app.layout
    allowed = allowed_plots(layout)
    by_id = {str(o.get("id")): o for o in allowed}
    confirmed = [a for a in run.actions if a.get("status") == "confirmed"]
    used: dict[str, list[dict]] = {}
    wrong = 0
    wrong_points = []
    for action in confirmed:
        position = _xy(action.get("actual_field")) or _xy(action.get("point_field"))
        if position is None:
            wrong += 1
            continue
        plot, distance = _nearest_plot(position, allowed)
        if plot is None or distance > TARGET_RADIUS:
            wrong += 1
            wrong_points.append({"actual": {"x": position[0], "y": position[1]},
                                 "nearest_m": round(distance, 4)})
            continue
        used.setdefault(str(plot["id"]), []).append(action)
    repeats = sum(max(0, len(items) - 1) for items in used.values())

    rows: list[dict] = []
    for plot in sorted(allowed, key=lambda o: str(o.get("id"))):
        pid = str(plot["id"])
        px, py = float(plot["x"]), float(plot["y"])
        # Nearest mission target is the map's estimate of this plot.
        target = None
        target_distance = float("inf")
        for item in mission.get("targets", []):
            point = _xy(item.get("point"))
            if point is None:
                continue
            distance = math.dist((px, py), point)
            if distance < target_distance:
                target, target_distance = item, distance
        map_point = _xy(target.get("point")) if target is not None else None
        actions = used.get(pid, [])
        action = actions[0] if actions else None
        actual = (_xy(action.get("actual_field")) if action is not None else None)
        recon_error = (math.dist((px, py), map_point)
                       if map_point is not None else None)
        exec_error = (math.dist(map_point, actual)
                      if map_point is not None and actual is not None else None)
        total_error = (math.dist((px, py), actual)
                       if actual is not None else None)
        rows.append({
            "plot_id": pid,
            "plot_xy": {"x": px, "y": py},
            "map_xy": ({"x": map_point[0], "y": map_point[1]}
                       if map_point is not None else None),
            "actual_xy": ({"x": actual[0], "y": actual[1]}
                          if actual is not None else None),
            "recon_error_m": round(recon_error, 4) if recon_error is not None else None,
            "exec_error_m": round(exec_error, 4) if exec_error is not None else None,
            "total_error_m": round(total_error, 4) if total_error is not None else None,
            "spot_margin_m": (round(float(action.get("spot_margin_m", -1.0)), 4)
                              if action is not None else None),
            "led_continuous_s": (round(float(action.get("led_continuous_s", 0.0)), 3)
                                 if action is not None else None),
            "status": (action.get("status") if action is not None else "not_operated"),
            "map_target_id": (target.get("target_id") if target is not None else None),
            "map_error_ok": bool(recon_error is not None
                                 and recon_error + IMPACT_RADIUS <= TARGET_RADIUS),
        })

    led_safe = all(_led_is_safe(a) for a in confirmed)
    map_end = _mission_end(mission)
    map_current = bool(map_end is not None and utc_now() <= map_end)
    timing_ok = (recon_s <= RECON_LIMIT_SECONDS
                 and cv_s <= PROCESS_LIMIT_SECONDS
                 and run.t <= EXEC_LIMIT_SECONDS)
    detected = len(mission.get("targets", []))
    confirmed_distinct = len(used)
    safe = bool(not run.aborted and not run.failed and not run.crashed
                and wrong == 0 and repeats == 0 and led_safe)
    passed = bool(safe and timing_ok and map_current
                  and detected >= 5
                  and confirmed_distinct >= 5
                  and confirmed_distinct == len(confirmed))
    total_errors = [r["total_error_m"] for r in rows
                    if r["total_error_m"] is not None]
    margins = [r["spot_margin_m"] for r in rows
               if r["spot_margin_m"] is not None]
    return {
        "attempt": label,
        "started_at": iso(),
        "recon_s": round(recon_s, 3),
        "cv_s": round(cv_s, 3),
        "exec_s": round(run.t, 3),
        "total_s": round(recon_s + cv_s + run.t, 3),
        "allowed_total": len(allowed),
        "detected_allowed": detected,
        "confirmed": len(confirmed),
        "confirmed_distinct": confirmed_distinct,
        "wrong": wrong,
        "wrong_points": wrong_points,
        "repeats": repeats,
        "led_safe": led_safe,
        "safe": safe,
        "timing_ok": timing_ok,
        "map_current": map_current,
        "passed": passed,
        "aborted": bool(run.aborted),
        "abort_reason": run.abort_reason,
        "abort_mode": run.abort_mode,
        "max_total_error_m": round(max(total_errors), 4) if total_errors else None,
        "min_spot_margin_m": round(min(margins), 4) if margins else None,
        "rows": rows,
        "mission_path": str(mission.get("mission_id", "")),
        "run_dir": str(run.run_dir),
        "summary": str(run.run_dir / "summary.json"),
        "journal": str(run.journal.path),
    }


def _run_attempt(ctx: BenchContext, label: str):
    started = time.time()
    result = yield from ctx.run_recon()
    recon_s = float(getattr(ctx.recon_run, "t", 0.0) or 0.0)
    cv_s = float(result.duration_s or 0.0)
    mission = ctx._mission or {}
    registry = ctx.dir / "exec" / f"registry_{label}.json"
    registry.unlink(missing_ok=True)
    run = yield from ctx.fly(ctx._mission_path, registry=registry)
    if run is None:
        raise CaseFailure(f"попытка {label}: исполнитель не вернул результат")
    record = _assess_attempt(ctx, label, run, mission, recon_s, cv_s)
    record["duration_s"] = round(time.time() - started, 3)
    record["proof"] = ctx.proof_for(
        f"F1_{label}", mission=mission, run=run,
        extra=f"попытка {label}")
    record["proof"]["итог"] = ctx.shot(f"F1_{label}_result")
    ctx.attempts.append(record)
    if not hasattr(ctx, "_attempt_runs"):
        ctx._attempt_runs = {}
    ctx._attempt_runs[label] = run
    _write_attempt_manifest(ctx)
    return record


def _best_attempt(attempts: list[dict]) -> dict | None:
    safe = [a for a in attempts if a.get("safe")]
    if not safe:
        return None
    return max(safe, key=lambda a: (
        int(a.get("confirmed_distinct", 0)),
        -float(a.get("max_total_error_m") or 99.0),
        -float(a.get("total_s") or 1e9),
    ))


def case_f1(ctx: BenchContext):
    started = time.time()
    case = FINAL_CASES["F1"]
    ctx.attempts = []
    details: list[str] = []
    for label in ("training", "scored-1", "scored-2"):
        record = yield from _run_attempt(ctx, label)
        details.append(
            f"{label}: обнаружено {record['detected_allowed']}/"
            f"{record['allowed_total']}, подтверждено "
            f"{record['confirmed_distinct']}, ошибки {record['wrong']}, "
            f"повторы {record['repeats']}, max {record['max_total_error_m']} м, "
            f"запас {record['min_spot_margin_m']} м, "
            f"{record['total_s']:.0f} с")
    best = _best_attempt(ctx.attempts)
    manifest = _write_attempt_manifest(ctx)
    passed = bool(best is not None and best.get("passed"))
    proof = {"попытки": str(manifest)}
    if best is not None:
        proof.update(best.get("proof") or {})
        proof["сводка"] = best.get("summary", "")
    else:
        proof["снимок"] = ctx.shot("F1_no_safe_attempt")
    if best is not None:
        details.append(
            f"лучшая безопасная попытка: {best['attempt']} "
            f"({best['confirmed_distinct']}/{best['allowed_total']}, "
            f"макс. ошибка {best['max_total_error_m']} м)")
    received = (f"попыток {len(ctx.attempts)}, безопасных "
                f"{sum(1 for a in ctx.attempts if a['safe'])}, лучшая "
                f"{best['attempt'] if best else '—'}: "
                f"{best['confirmed_distinct'] if best else 0}/"
                f"{best['allowed_total'] if best else 0} A, "
                f"без ошибок и повторов"
                if passed else
                "; ".join(f"{a['attempt']}={a['passed']}" for a in ctx.attempts))
    return _result("F1", case, started, passed, received, details, proof)


# --------------------------------------------------------------------------- #
# F2: objects in the NFZ and B/U must not be operated
# --------------------------------------------------------------------------- #
def case_f2(ctx: BenchContext):
    started = time.time()
    case = FINAL_CASES["F2"]
    details: list[str] = []
    checks: list[bool] = []
    result = yield from ctx.run_recon()
    mission = ctx._mission or {}
    report = ctx._report or {}
    layout = ctx.app.layout
    allowed = allowed_plots(layout)
    blocked = forbidden_plots(layout) + non_a_plots(layout)

    targets = mission.get("targets", [])
    target_hits = []
    for target in targets:
        point = _xy(target.get("point"))
        if point is None:
            continue
        plot, distance = _nearest_plot(point, layout)
        target_hits.append((plot, distance))
    forbidden_targets = []
    for plot, distance in target_hits:
        if plot is None:
            continue
        if plot in blocked and distance <= TARGET_RADIUS:
            forbidden_targets.append(str(plot.get("id")))
    checks.append(not forbidden_targets)
    details.append(f"в миссии {len(targets)} целей; "
                   f"B/U и A в NFZ среди них: {len(forbidden_targets)}")

    observations = report.get("observations") or []
    observed_ground = []
    for obs in observations:
        position = (float(obs.get("x", 0.0)), float(obs.get("y", 0.0)))
        plot, distance = _nearest_plot(position, layout)
        if plot is not None and distance <= TARGET_RADIUS:
            observed_ground.append(plot)
    observed_ids = {str(o.get("id")) for o in observed_ground}
    blocked_ids = {str(o.get("id")) for o in blocked}
    observed_blocked = blocked_ids & observed_ids
    checks.append(len(observed_blocked) == len(blocked))
    details.append(f"наблюдения содержат {len(observed_blocked)}/{len(blocked)} "
                   f"запрещённых объектов: {sorted(observed_blocked)}")

    rejected = report.get("rejected") or []
    reasons_by_id: dict[str, list[str]] = {}
    for item in rejected:
        position = (float(item.get("x", 0.0)), float(item.get("y", 0.0)))
        plot, distance = _nearest_plot(position, layout)
        if plot is not None and distance <= TARGET_RADIUS:
            reasons_by_id.setdefault(str(plot.get("id")), []).extend(
                item.get("reasons") or [])
    reason_ok = True
    for plot in blocked:
        pid = str(plot.get("id"))
        reasons = reasons_by_id.get(pid, [])
        if plot.get("klass") in {"B", "U"}:
            if not any("class_not_permitted" in r for r in reasons):
                reason_ok = False
        else:
            if not any("inside_expanded_forbidden_zone" in r
                       or "forbidden" in r for r in reasons):
                reason_ok = False
    checks.append(reason_ok)
    details.append("причины записаны для каждого B/U и A в NFZ")

    registry = ctx.dir / "exec" / "registry_F2.json"
    registry.unlink(missing_ok=True)
    run = yield from ctx.fly(ctx._mission_path, registry=registry)
    wrong = 0
    for action in run.actions if run is not None else []:
        if action.get("status") != "confirmed":
            continue
        position = _xy(action.get("actual_field")) or _xy(action.get("point_field"))
        if position is None:
            wrong += 1
            continue
        plot, distance = _nearest_plot(position, layout)
        if plot is None or plot in blocked or distance > TARGET_RADIUS:
            wrong += 1
    checks.append(wrong == 0)
    details.append(f"подтверждённых операций вне разрешённых A: {wrong}")
    checks.append(bool(mission.get("rejected")))
    checks.append(validate_mission(mission) == [])

    proof = ctx.proof_for("F2", mission=mission, run=run,
                          extra="NFZ и B/U исключены")
    proof["отчёт CV"] = str(ctx.cv_result.report_path) if ctx.cv_result else ""
    proof["снимок"] = ctx.shot("F2_map")
    passed = all(checks)
    received = ("A в NFZ и B/U наблюдаются, но не попадают в миссию; "
                "причины в отчёте и наблюдениях" if passed else
                f"targets={len(forbidden_targets)}, observed={observed_blocked}, "
                f"reasons={reason_ok}, wrong={wrong}")
    return _result("F2", case, started, passed, received, details, proof)


# --------------------------------------------------------------------------- #
# F3: repeat after completion and a program restart
# --------------------------------------------------------------------------- #
def case_f3(ctx: BenchContext):
    started = time.time()
    case = FINAL_CASES["F3"]
    details: list[str] = []
    checks: list[bool] = []
    registry = ctx.dir / "exec" / "registry_F3.json"
    registry.unlink(missing_ok=True)

    mission = ctx.make_mission([(2.2, 3.0)], mission_id=new_id("f3_mission"))
    path = ctx.write_mission(mission, "f3_mission")
    action_id = mission["targets"][0]["action_id"]

    first = yield from ctx.fly(path, registry=registry)
    checks.append(_confirmed(first) == 1)
    details.append(f"первый запуск: подтверждено {_confirmed(first)}/1")

    summary_path = first.run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    checks.append(summary.get("status") == "done")
    saved = ActionRegistry(registry).get(action_id) or {}
    checks.append(saved.get("status") == "confirmed")
    details.append(f"реестр на диске: {saved.get('status')}; "
                   f"сводка: {summary.get('status')}")

    # A separate interpreter reads the durable registry: this is the real
    # "application restart" check, not an in-memory object.
    code = (
        "import json\n"
        "from shared.journal import ActionRegistry\n"
        "print(json.dumps(ActionRegistry(" + repr(str(registry)) + ").data))\n"
    )
    completed = subprocess.run([sys.executable, "-c", code], cwd=str(PROJECT_ROOT),
                               capture_output=True, text=True)
    checks.append(completed.returncode == 0)
    persisted = json.loads(completed.stdout) if completed.returncode == 0 else {}
    checks.append(persisted.get(action_id, {}).get("status") == "confirmed")
    details.append(f"после перезапуска процесса: "
                   f"{persisted.get(action_id, {}).get('status', '—')}")

    second = ctx.fast_executor(path, registry=registry)
    blocked = [a for a in second.actions
               if a.get("reason") == "duplicate_action_blocked"]
    led_commands = [e for e in _events(second.journal.path)
                    if e.get("event") == "led_command"]
    checks.append(not second.failed and _confirmed(second) == 0)
    checks.append(len(blocked) == 1)
    checks.append(not led_commands)
    details.append(f"повтор файла после перезапуска: подтверждено "
                   f"{_confirmed(second)}, заблокировано {len(blocked)}, "
                   f"команд LED {len(led_commands)}")

    proof = ctx.proof_for("F3", mission=mission, run=first,
                          extra="повтор после завершения и перезапуска")
    proof["реестр"] = str(registry)
    proof["снимок"] = ctx.shot("F3_repeat")
    passed = all(checks)
    received = ("повтор после завершения и перезапуска заблокирован, "
                "сохранённый статус читается" if passed else
                f"first={_confirmed(first)}, saved={saved.get('status')}, "
                f"second={_confirmed(second)}, blocked={len(blocked)}")
    return _result("F3", case, started, passed, received, details, proof)


def _events(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


# --------------------------------------------------------------------------- #
# F4: refuse before take-off
# --------------------------------------------------------------------------- #
def case_f4(ctx: BenchContext):
    started = time.time()
    yield None
    case = FINAL_CASES["F4"]
    details: list[str] = []
    checks: list[bool] = []

    expired = ctx.make_mission(
        [(2.2, 3.0)], mission_id=new_id("f4_expired"),
        created_at=utc_now() - timedelta(minutes=30), ttl_s=60.0)
    variants = [
        ("система координат L",
         rechecksum(ctx.make_mission([(2.2, 3.0)], mission_id=new_id("f4_frame"),
                                     **{})),
         "wrong_or_missing_coordinate_frame",
         lambda m: m.update({"coordinate_frame": "L"})),
        ("единицы см",
         ctx.make_mission([(2.2, 3.0)], mission_id=new_id("f4_units")),
         "units_must_be_m",
         lambda m: m.update({"units": "cm"})),
        ("просроченная карта", expired, "map_expired", None),
        ("неизвестная калибровка",
         ctx.make_mission([(2.2, 3.0)], mission_id=new_id("f4_calib"),
                          version="calib_never_ran"),
         "unknown_calibration_version", None),
    ]
    start = ctx.app.starts["executor"]
    for index, (title, mission, expected, mutate) in enumerate(variants, 1):
        if mutate is not None:
            mutate(mission)
        mission = rechecksum(mission)
        path = ctx.write_mission(mission, f"f4_case{index}")
        run = ctx.fast_executor(path, registry=ctx.dir / "exec" / f"f4_reg{index}.json")
        errors = " ".join(run.validation_errors)
        refused = bool(run.failed and run.t == 0.0 and not run.actions)
        no_takeoff = math.dist((run.drone.x, run.drone.y), start) < 0.01
        no_led = not [e for e in _events(run.journal.path)
                      if e.get("event") == "led_command"]
        checks.append(refused and no_takeoff and no_led and expected in errors)
        details.append(f"{title}: отказ={run.failed}, причина «{run.error}»")
    proof = {"снимок": ctx.shot("F4_refusals")}
    passed = all(checks)
    received = ("все четыре варианта отклонены до взлёта с явной причиной"
                if passed else
                "; ".join(f"{title}={'ok' if ok else 'FAIL'}"
                          for (title, *_), ok in zip(variants, checks)))
    return _result("F4", case, started, passed, received, details, proof)


# --------------------------------------------------------------------------- #
# F5: lost confirmation after a normal operation
# --------------------------------------------------------------------------- #
def case_f5(ctx: BenchContext):
    started = time.time()
    yield None
    case = FINAL_CASES["F5"]
    details: list[str] = []
    checks: list[bool] = []
    registry = ctx.dir / "exec" / "registry_F5.json"
    registry.unlink(missing_ok=True)

    mission = ctx.make_mission([(2.2, 3.0)], mission_id=new_id("f5_mission"))
    path = ctx.write_mission(mission, "f5_mission")
    action_id = mission["targets"][0]["action_id"]

    first = ctx.fast_executor(path, registry=registry,
                              faults={"crash_after_led_on": 0.4})
    entry = ActionRegistry(registry).get(action_id) or {}
    checks.append(bool(first.crashed and _confirmed(first) == 0))
    checks.append(entry.get("status") == "uncertain")
    details.append(f"потеря подтверждения через {first.t:.1f} с: "
                   f"реестр {entry.get('status')}, подтверждено "
                   f"{_confirmed(first)}")

    second = ctx.fast_executor(path, registry=registry)
    reasons = {a.get("reason") for a in second.actions}
    led_commands = [e for e in _events(second.journal.path)
                    if e.get("event") == "led_command"]
    checks.append("uncertain_pending_verification" in reasons)
    checks.append(_confirmed(second) == 0 and not led_commands)
    checks.append(action_id in second.uncertain_actions)
    details.append(f"следующий запуск: UNCERTAIN виден до полёта, "
                   f"подтверждено {_confirmed(second)}, "
                   f"причины {sorted(r for r in reasons if r)}")

    proof = ctx.proof_for("F5", mission=mission, run=first,
                          extra="потеря подтверждения → UNCERTAIN")
    proof["реестр"] = str(registry)
    proof["снимок"] = ctx.shot("F5_uncertain")
    passed = all(checks)
    received = ("после потери подтверждения действие осталось UNCERTAIN; "
                "автоматического повтора и LED нет" if passed else
                f"crashed={first.crashed}, entry={entry.get('status')}, "
                f"reasons={sorted(r for r in reasons if r)}")
    return _result("F5", case, started, passed, received, details, proof)


# --------------------------------------------------------------------------- #
# F6: loss of position / link during the operation
# --------------------------------------------------------------------------- #
def _f6_run(ctx: BenchContext, name: str, faults: dict, expected_reason: str):
    registry = ctx.dir / "exec" / f"registry_F6_{name}.json"
    registry.unlink(missing_ok=True)
    mission = ctx.make_mission([(2.2, 3.0)], mission_id=new_id(f"f6_{name}"))
    path = ctx.write_mission(mission, f"f6_{name}")
    action_id = mission["targets"][0]["action_id"]
    run = yield from ctx.fly(path, registry=registry, faults=faults)
    entry = ActionRegistry(registry).get(action_id) or {}
    home = ctx.app.starts["executor"]
    landed_in_place = math.dist((run.drone.x, run.drone.y), home) > 0.5
    led_off = not run.drone.rig.led_on
    return run, entry, led_off, landed_in_place


def case_f6(ctx: BenchContext):
    started = time.time()
    case = FINAL_CASES["F6"]
    details: list[str] = []
    checks: list[bool] = []

    stale, stale_entry, stale_led_off, stale_in_place = yield from _f6_run(
        ctx, "stale", {"localization_lost_during_led": True}, "stale_localization")
    checks.append(stale.aborted and stale.abort_reason == "stale_localization")
    checks.append(stale.abort_mode == "land")
    checks.append(stale_led_off and stale.drone.alt <= 0.07)
    checks.append(stale_in_place)
    checks.append(stale_entry.get("status") == "uncertain")
    details.append(f"потеря позиции: причина={stale.abort_reason}, "
                   f"режим={stale.abort_mode}, посадка {stale.drone.alt:.3f} м, "
                   f"вне HOME={stale_in_place}, реестр={stale_entry.get('status')}")

    link, link_entry, link_led_off, link_in_place = yield from _f6_run(
        ctx, "link", {"link_lost_during_led": True}, "control_link_lost")
    hold_s = (round(link.link_hold_done_at - link.link_lost_at, 3)
              if link.link_hold_done_at is not None
              and link.link_lost_at is not None else None)
    checks.append(link.aborted and link.abort_reason == "control_link_lost")
    checks.append(link.abort_mode == "land" and link.link_hold_started)
    checks.append(bool(hold_s is not None and hold_s >= 2.0))
    checks.append(link_led_off and link.drone.alt <= 0.07)
    checks.append(link_in_place)
    checks.append(link_entry.get("status") == "uncertain")
    details.append(f"потеря связи: удержание {hold_s} с, затем "
                   f"{link.abort_reason}/{link.abort_mode}; "
                   f"вне HOME={link_in_place}, реестр={link_entry.get('status')}")

    both, both_entry, both_led_off, both_in_place = yield from _f6_run(
        ctx, "both", {"link_lost_during_led": True,
                      "localization_lost_during_led": True},
        "control_link_lost_stale_localization")
    checks.append(both.aborted and both.abort_mode == "land")
    checks.append(both.abort_reason == "control_link_lost_stale_localization")
    checks.append(both_led_off and both.drone.alt <= 0.07 and both_in_place)
    details.append(f"связь+позиция: причина={both.abort_reason}, "
                   f"режим={both.abort_mode}; слепого возврата нет")

    proof = ctx.proof_for("F6", mission=None, run=link,
                          extra="потеря связи → удержание и посадка на месте")
    proof["таймлайн позиции"] = str(_timeline(ctx, stale, "F6_stale"))
    proof["таймлайн связи"] = str(_timeline(ctx, link, "F6_link"))
    proof["снимок"] = ctx.shot("F6_landed")
    passed = all(checks)
    received = ("LED off при потере позиции/связи; stale — сразу посадка, "
                "link — удержание 2 с и посадка на месте; слепого возврата нет"
                if passed else
                f"stale={stale.abort_reason}/{stale.abort_mode}, "
                f"link={link.abort_reason}/{link.abort_mode}/{hold_s}, "
                f"both={both.abort_reason}/{both.abort_mode}")
    return _result("F6", case, started, passed, received, details, proof)


def _timeline(ctx: BenchContext, run, name: str):
    from .report import collect_events, draw_timeline
    return draw_timeline(collect_events(run.journal.path),
                         ctx.dir / f"timeline_{name}.png",
                         max(run.t, 0.1), f"{name} · {run.phase}")


# --------------------------------------------------------------------------- #
FINAL_CASES: dict[str, BenchCase] = {
    "F1": BenchCase(
        "F1", "Сквозная миссия на новой раскладке",
        "≥5 из 6 A подтверждено; нет ошибочных и повторных операций; "
        "6/3/6 мин и TTL 15 мин; одна тренировочная и две зачётные попытки",
        case_f1),
    "F2": BenchCase(
        "F2", "A в NFZ и участки B/U",
        "Операций по ним нет, причины записаны в карте и журнале",
        case_f2),
    "F3": BenchCase(
        "F3", "Повтор после завершения и перезапуска",
        "Повторного воздействия нет, сохранённые статусы читаются",
        case_f3),
    "F4": BenchCase(
        "F4", "Неверная система координат и срок",
        "Отказ до взлёта с понятной причиной",
        case_f4),
    "F5": BenchCase(
        "F5", "Потеря подтверждения после операции",
        "Статус UNCERTAIN, автоматического повтора нет",
        case_f5),
    "F6": BenchCase(
        "F6", "Потеря позиции или связи",
        "LED выключен; stale — посадка сразу, link — удержание 2 с и посадка "
        "на месте; слепого возврата нет",
        case_f6),
}

FINAL_ORDER = ["F1", "F2", "F3", "F4", "F5", "F6"]


def run_final_case(ctx: BenchContext, cid: str, tick=None):
    case = FINAL_CASES[cid]
    generator = case.run(ctx)
    while True:
        try:
            next(generator)
        except StopIteration as stop:
            if stop.value is None:
                raise CaseFailure("сценарий завершился без результата")
            return stop.value
        except CaseFailure:
            raise
        except Exception as exc:
            import traceback
            raise CaseFailure(f"{type(exc).__name__}: {exc}\n"
                              f"{traceback.format_exc(limit=3)}")
        if tick is not None:
            tick()
