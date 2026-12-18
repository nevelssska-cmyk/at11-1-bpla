#!/usr/bin/env python3
"""Safe showcase of the CLI and code API (no flights, no real-mission writes).

Run from the project root:
    .venv312\\Scripts\\python.exe tools\\showcase_cli_api.py

It prints the real-field profile, the CLI command surface, the main Python API
entry points, checks the current ``missions/latest_valid.json`` (checksum,
targets, rejected) and replays the CV pipeline offline on the latest full
recon run into a TEMPORARY directory.  Real ``missions/``, ``state/`` and the
action registry are never modified.
"""
from __future__ import annotations

import io
import os
import sys
import tempfile
from datetime import timezone
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cv.pipeline import run_pipeline  # noqa: E402
from cv.validator import (validate_mission, verify_checksum)  # noqa: E402
from shared.contracts import parse_iso, read_json  # noqa: E402
from shared.frames import LocalFrame  # noqa: E402
from shared.profile import FINAL_3X3  # noqa: E402

CLI_ROWS = [
    ("run_real.py link [--to recon|executor]", "Wi-Fi статус / переключение на борт", "нет"),
    ("run_real.py field --profile final_3x3", "геометрия профиля поля", "нет"),
    ("run_real.py preflight --role R --profile final_3x3", "наземная проверка борта", "нет"),
    ("run_real.py heartbeat --host 10.42.0.1", "heartbeat + бортовой сторож", "нет"),
    ("run_real.py align --role R --point X Y --heading 0", "привязка L_real -> F", "да"),
    ("run_real.py recon --role recon --profile final_3x3", "разведка 10 кадров + CV + миссия", "да"),
    ("run_real.py mission --role executor --profile final_3x3", "миссия исполнителя", "да"),
]

API_ROWS = [
    ("shared.profile", "FINAL_3X3, FieldProfile, get_profile()"),
    ("shared.frames", "LocalFrame.to_local/to_field, apply_similarity()"),
    ("cv.calibration", "calibrate(), pixel_to_local(), local_to_pixel()"),
    ("cv.printed", "detect_fiducials(), classify_plot(), detect_printed_plots()"),
    ("cv.pipeline", "run_pipeline(..., mission_dir=, anchor=) -> PipelineResult"),
    ("cv.validator", "validate_mission(), verify_checksum(), operation_gate()"),
    ("cv.planner", "plan(), safe_leg()"),
    ("sim.recon / sim.executor", "ReconRun, ExecutorRun (общие контроллеры)"),
    ("real.drone / real.backends.pioneer", "RealDrone, PioneerBackend"),
    ("real.safety / real.heartbeat / real.remote", "SafetySupervisor, HeartbeatLink, SSH helpers"),
]


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def show_profile() -> None:
    section("Профиль поля final_3x3")
    p = FINAL_3X3
    outside = [pl["id"] for pl in p.plots
               if p.plot_classes.get(pl["id"]) == "A" and not pl.get("in_no_fly")]
    inside = [pl["id"] for pl in p.plots if pl.get("in_no_fly")]
    print(f"поле: {p.field_w:.1f} x {p.field_h:.1f} м; участков: {len(p.plots)}")
    print(f"маркеры: {list(p.calib_markers)}; контрольные: {list(p.check_markers)}")
    print(f"наклон: tilt={p.tilt_deg:.1f}°, серва={p.gimbal_deg}°; "
          f"высота={p.alt_nominal:.2f} м, калибровка={p.calib_point} на {p.calib_alt} м")
    print(f"старты: recon={p.starts.get('recon')}, executor={p.starts.get('executor')}")
    print(f"маршрут разведки: {len(p.scan_path)} точек")
    print(f"цели A вне NFZ ({len(outside)}): {', '.join(outside)}")
    print(f"внутри NFZ (отклоняются): {', '.join(inside)}")


def show_cli() -> None:
    section("Командный интерфейс run_real.py")
    for cmd, what, fly in CLI_ROWS:
        print(f"  {cmd:<64} {what:<38} полёт: {fly}")


def show_api() -> None:
    section("Python API (основные точки входа)")
    for mod, names in API_ROWS:
        print(f"  {mod:<48} {names}")


def show_mission() -> None:
    section("Текущая миссия missions/latest_valid.json")
    path = ROOT / "missions" / "latest_valid.json"
    if not path.exists():
        print("  файла нет")
        return
    m = read_json(path)
    now = __import__("datetime").datetime.now(timezone.utc)
    errs = validate_mission(m, now=now, field_w=FINAL_3X3.field_w,
                            field_h=FINAL_3X3.field_h)
    print(f"  mission_id: {m.get('mission_id')}")
    print(f"  checksum: {'OK' if verify_checksum(m) else 'MISMATCH'}")
    print(f"  targets: {len(m.get('targets', []))}")
    print("  точки:", [(round(t["point"]["x"], 2), round(t["point"]["y"], 2))
                     for t in m.get("targets", [])])
    print(f"  rejected: {len(m.get('rejected', []))}")
    print(f"  validation: {errs or 'OK'}")
    if errs == ["map_expired"]:
        print("  (TTL 15 минут истёк после старой разведки — для завтрашнего "
              "полёта будет свежая разведка)")


def latest_full_recon() -> Path | None:
    runs = sorted((ROOT / "runs").glob("real_recon_*"),
                  key=lambda p: p.stat().st_mtime, reverse=True)
    for run in runs:
        frames = run / "frames"
        if (frames / "calib.png").exists() and (frames / "f009.png").exists():
            return run
    return None


def replay_cv() -> None:
    section("Офлайн-повтор CV на последней полной разведке (во временную папку)")
    run = latest_full_recon()
    if run is None:
        print("  полного прогона real_recon_* с calib/f001..f009 не найдено")
        return
    # Anchor: the saved align of the recon role; if it references another run,
    # the pipeline still shows the observation/class/NFZ structure.
    align_path = ROOT / "state" / "real_align_recon.json"
    anchor = LocalFrame("L_real", (0.475, 1.0), 0.0)
    if align_path.exists():
        spec = read_json(align_path).get("frame") or {}
        if spec.get("origin"):
            anchor = LocalFrame(str(spec.get("name", "L_real")),
                                tuple(spec["origin"]), float(spec.get("yaw_deg", 0.0)))
    print(f"  прогон: {run.name}; anchor={anchor.origin}")
    with tempfile.TemporaryDirectory(prefix="at11_showcase_") as tmp:
        res = run_pipeline(run, mission_dir=Path(tmp), profile=FINAL_3X3,
                           anchor=anchor, allow_failed=True)
        m = res.mission or {}
        print(f"  counts: {res.report.get('counts')}")
        print("  targets:", [(round(t["point"]["x"], 2), round(t["point"]["y"], 2))
                            for t in m.get("targets", [])])
        print("  rejected:", [(round(r.get("x", 0.0), 2), round(r.get("y", 0.0), 2),
                              r.get("reasons"))
                             for r in res.rejected])
        print(f"  checksum: {'OK' if verify_checksum(m) else 'MISMATCH'}")
        print("  реальные missions/, state/ и реестр действий не изменялись")


def main() -> int:
    print("AT11-2: безопасная витрина CLI + Python API (без полётов)")
    # Profile section intentionally not printed by default (operator request);
    # show_profile() remains available for explicit internal use.
    show_cli()
    show_api()
    show_mission()
    replay_cv()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
