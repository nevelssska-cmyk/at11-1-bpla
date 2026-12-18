"""Pre-flight checks that need the aircraft but do not fly it.

The output is a checklist a human can read next to the aircraft, plus a JSON
file for the report.  Nothing here arms the motors.
"""
from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from pathlib import Path

from real.backend import DroneBackend
from shared.contracts import write_json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = PROJECT_ROOT / "state"

# 2S pack; below this do not take off.  The operator may explicitly lower the
# threshold for one flight with BPLA_MIN_BATTERY_V; the in-flight emergency
# threshold in real/safety.py (7.4 V) is not affected.
MIN_BATTERY_PREFLIGHT_V = float(os.environ.get("BPLA_MIN_BATTERY_V", "7.6"))
MAX_BATTERY_PREFLIGHT_C = 55.0     # battery temperature sensor, deg C


def run_preflight(backend: DroneBackend, *, frames: int = 8,
                  led: bool = True, gimbal_pitch: float = -80.0,
                  logger=print, save: bool = True,
                  save_path: str | Path | None = None) -> dict:
    checks: list[dict] = []
    report: dict = {"ok": False, "checks": checks, "info": {}}

    def check(name: str, ok: bool, detail: str = "",
              required: bool = True) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail),
                       "required": bool(required)})
        mark = "OK  " if ok else ("FAIL" if required else "WARN")
        logger(f"  {mark}  {name}" + (f" — {detail}" if detail else ""))

    logger("[preflight] подключение")
    try:
        backend.connect()
    except Exception as exc:
        check("подключение", False, str(exc))
        return report
    info = backend.describe()
    report["info"] = info
    check("подключение", True, info.get("tcp", info.get("backend", "")))

    # Telemetry runs in a background thread and starts on connect(); do not
    # race it with the very first snapshot (which would read fly_state=unknown
    # even though the autopilot is healthy on the ground).
    snap_deadline = time.monotonic() + 3.0
    while True:
        snap = backend.snapshot()
        if snap.ok and snap.fly_state != "unknown":
            break
        if time.monotonic() >= snap_deadline:
            break
        time.sleep(0.05)
    report["snapshot"] = {
        "fly_state": snap.fly_state, "nav_status": snap.nav_status,
        "age_s": round(snap.age_s, 3), "has_pose": snap.pose is not None,
        "pose": None if snap.pose is None else {
            "x": round(snap.pose.x, 3), "y": round(snap.pose.y, 3),
            "yaw_deg": round(snap.pose.yaw_deg, 1),
            "alt_m": round(snap.pose.alt_m, 3)},
    }
    if hasattr(backend, "orientation"):
        try:
            ori = backend.orientation()
        except Exception:
            ori = None
        if isinstance(ori, dict) and ori.get("roll") is not None:
            roll = float(ori.get("roll", 0.0))
            pitch = float(ori.get("pitch", 0.0))
            upright = abs(roll) <= 55.0 and abs(pitch) <= 55.0
            check("ориентация", upright,
                  f"roll={roll:+.1f}°, pitch={pitch:+.1f}°"
                  + ("" if upright else " — борт лежит не на шасси, поднимите его ровно"))
    check("состояние полёта", snap.fly_state != "unknown", snap.fly_state)
    # OPT on a real Pioneer Mini 2 initialises in flight: on the ground there
    # is no fix and no navigation status yet.  Those two checks are therefore
    # warnings on the ground; the take-off itself verifies the fix (the
    # adapter refuses to fly if the frame at the pad does not match align).
    on_ground = snap.fly_state in {"land", "armed"}
    nav_ok = snap.nav_status in {"ok", "low"}
    check("навигация", nav_ok, snap.nav_status
          + (" (на земле OPT ещё не стартовал — проверится при взлёте)"
             if on_ground and not nav_ok else ""),
          required=not on_ground)
    check("позиция", snap.pose is not None,
          f"возраст {snap.age_s:.2f} с" if snap.pose is not None
          else "на земле OPT не отдаёт координаты — проверится при взлёте",
          required=not on_ground)

    battery = None
    battery_deadline = time.monotonic() + 2.5
    while True:
        try:
            battery = backend.battery() if hasattr(backend, "battery") else None
        except Exception as exc:
            report["battery_error"] = str(exc)
            battery = None
        if (battery and battery.get("voltage_v") is not None) or \
                backend.name != "pioneer" or time.monotonic() >= battery_deadline:
            break
        time.sleep(0.1)
    report["battery"] = battery
    if battery and battery.get("voltage_v") is not None:
        volts = float(battery["voltage_v"])
        temp = battery.get("temperature_c")
        age = battery.get("age_s")
        detail = f"{volts:.2f} В"
        if temp is not None:
            detail += f", {float(temp):.0f}°C"
        ok = volts >= MIN_BATTERY_PREFLIGHT_V
        if age is not None and float(age) > 2.0:
            ok = False
            detail += f" (данные устарели: {float(age):.1f} с)"
        if temp is not None and float(temp) > MAX_BATTERY_PREFLIGHT_C:
            ok = False
            detail += f" (температура > {MAX_BATTERY_PREFLIGHT_C:.0f}°C)"
        if not ok and volts < MIN_BATTERY_PREFLIGHT_V:
            detail += f" (нужно ≥ {MIN_BATTERY_PREFLIGHT_V:.1f} В) — зарядите/замените"
        check("батарея", ok, detail)
    elif backend.name == "pioneer":
        check("батарея", False, "нет данных о напряжении/температуре")

    ages: list[float] = []
    for _ in range(20):
        sample = backend.snapshot()
        ages.append(sample.age_s)
        time.sleep(0.05)
    worst = max(ages) if ages else 99.0
    check("телеметрия 20 Гц", worst < 3.0, f"худший возраст {worst:.2f} с")

    grabbed = 0
    shape = None
    for _ in range(frames):
        frame = backend.grab_frame(timeout=2.0)
        if frame is not None:
            grabbed += 1
            shape = (int(frame.shape[1]), int(frame.shape[0]))
        time.sleep(0.05)
    check("камера", grabbed >= max(1, frames // 2),
          f"{grabbed}/{frames} кадров" + (f", {shape[0]}x{shape[1]}" if shape else ""))
    if shape:
        report["camera_shape"] = list(shape)

    if led:
        backend.set_led(True)
        time.sleep(0.6)
        backend.set_led(False)
        check("светодиод", True, "горел 0.6 с — проверьте глазами")

    gimbal_ok = backend.set_gimbal(gimbal_pitch)
    # The board config of this airframe exposes no servo through the SDK; the
    # camera angle is set in the app.  A missing servo is a warning, not a
    # reason to cancel the flight, but the operator must confirm the angle.
    check(f"сервокамера {gimbal_pitch:+.0f}°", gimbal_ok,
          "если WARN — выставьте угол вниз вручную в приложении",
          required=False)

    report["ok"] = all(item["ok"] for item in checks if item["required"])
    report["checked_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if save:
        target = Path(save_path) if save_path else (STATE_DIR / f"preflight_{backend.name}.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        write_json(target, report)
        report["saved_to"] = str(target)
    return report


def load_preflight(path: str | Path | None = None) -> dict | None:
    from shared.contracts import read_json
    path = Path(path or STATE_DIR / "preflight.json")
    if not path.exists():
        return None
    return read_json(path)
