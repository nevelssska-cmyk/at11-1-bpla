"""Command line orchestration for a real flight.

Every command here is explicit about what it needs and what it refuses:

* a flight needs a measured L -> F frame and a measured camera focal length;
* a flight needs a live on-board watchdog unless ``--no-watchdog`` is given
  (bench work only), because the laptop cannot land the aircraft after Wi-Fi
  goes away;
* a stale fix lands in place at once, a lost link is never a reason to fly
  home blind.

The mission code is the same code the simulator uses: ``sim.recon`` and
``sim.executor``.  Only the drone and the frame grabber come from ``real``.

Typical order:

    python run_real.py camera-calib --capture 20
    python run_real.py camera-calib --solve
    python run_real.py align --point 0.95 1.70 --heading 0
    python run_real.py drift
    python run_real.py demo
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from cv.pipeline import run_pipeline_safe
from real.align import compute_frame, load as load_align, save as save_align
from real.backends import make_backend
from real.calib_camera import CALIB_DIR, INTRINSICS_PATH, capture, load_intrinsics, solve
from real.drift import run_drift
from real.drone import RealDrone
from real.grabber import RealFrameGrabber
from real.heartbeat import HeartbeatLink
from real.preflight import run_preflight
from real.safety import SafetySupervisor
from shared.contracts import new_id, write_json
from shared.frames import LocalFrame
from shared.world import ALT_NOMINAL, EXEC_LIMIT_SECONDS, IMG_H, IMG_W
from sim.executor import ExecutorRun
from sim.recon import ReconRun

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = PROJECT_ROOT / "runs"
MISSIONS_DIR = PROJECT_ROOT / "missions"
STATE_DIR = PROJECT_ROOT / "state"
REAL_STATE = STATE_DIR / "real"

# final_a take-off points; overridden by data/layout.json when it has starts.
FALLBACK_STARTS = {"recon": (0.95, 1.70), "executor": (3.00, 2.00)}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _starts(args) -> tuple[tuple[float, float], tuple[float, float]]:
    """Take-off points in F.

    ``data/layout.json`` is deliberately **not** read here: it is a simulator
    artefact that is regenerated on every run, and a stale copy would move the
    real take-off point without anyone noticing.  The defaults are the ones
    printed on the floor for ``final_a``; anything else must be typed.
    """
    starts = dict(FALLBACK_STARTS)
    recon = tuple(args.start) if args.start else starts["recon"]
    executor = tuple(args.exec_start) if args.exec_start else starts["executor"]
    return recon, executor


def _align_path(args) -> Path:
    """Never let a bench run overwrite the alignment measured on hardware."""
    explicit = getattr(args, "align", None)
    if explicit:
        return Path(explicit)
    return STATE_DIR / ("real_align.fake.json" if args.backend == "fake"
                        else "real_align.json")


def _require_align(args) -> tuple[LocalFrame, dict]:
    path = _align_path(args)
    try:
        return load_align(path)
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(
            "нет измеренной привязки систем координат.\n"
            "Поставьте дрон на размеченную точку и выполните:\n"
            "  python run_real.py align --point X Y --heading H\n"
            f"({exc})") from exc


def _camera_info(args) -> dict:
    """Intrinsics for the CV pipeline, in analysis pixels.

    Without a measured focal length the pipeline would use the simulator's
    70 deg field of view, which is not this camera.  A real survey therefore
    refuses to start unless the operator explicitly accepts the nominal model.
    """
    path = Path(args.intrinsics) if args.intrinsics else INTRINSICS_PATH
    try:
        native = load_intrinsics(path)
    except (OSError, ValueError) as exc:
        if args.allow_nominal_camera:
            print(f"[camera] НЕТ КАЛИБРОВКИ ({exc}); используется номинал 70°.")
            print("[camera] геометрия кадра будет неверной — только для стенда.")
            return {}
        raise SystemExit(
            "нет файла калибровки камеры.\n"
            "Снимите шахматную доску и решите задачу:\n"
            "  python run_real.py camera-calib --capture 20\n"
            "  python run_real.py camera-calib --solve\n"
            "или укажите --allow-nominal-camera для проверки без калибровки."
        ) from exc
    analysis = native.crop_resize(IMG_W, IMG_H)
    print(f"[camera] {native.width}x{native.height} f={native.f_px:.1f}px "
          f"-> {IMG_W}x{IMG_H} f={analysis.f_px:.1f}px "
          f"HFOV={analysis.hfov_deg:.1f}°")
    return {
        "f_px": analysis.f_px,
        "hfov_deg": analysis.hfov_deg,
        "source": "chessboard",
        "native": native.as_dict(),
        "dist": list(native.dist),
    }


def _wait_backend_landed(backend, timeout: float = 30.0, logger=print) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        snap = backend.snapshot()
        if snap.fly_state == "land":
            return True
        if snap.pose is not None and snap.pose.alt_m <= 0.06:
            return True
        time.sleep(0.1)
    logger(f"[real] посадка не подтверждена за {timeout:.0f} с")
    return False


def _wait_landed(drone: RealDrone, timeout: float = 30.0, logger=print) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        drone.update(0.1)
        if not drone.flying and drone.alt <= 0.10:
            return True
        time.sleep(0.1)
    logger(f"[real] посадка не подтверждена за {timeout:.0f} с")
    return False


def _start_watchdog(args) -> HeartbeatLink | None:
    if args.no_watchdog:
        print("[watchdog] ВНИМАНИЕ: полёт без бортового сторожа (стенд).")
        return None
    if not args.watchdog:
        raise SystemExit(
            "полёт без бортового сторожа запрещён: укажите --watchdog <ip>.\n"
            "На борту: python3 watchdog.py --port 9999\n"
            "Для стенда без сторожа: --no-watchdog")
    link = HeartbeatLink(args.watchdog, port=args.watchdog_port)
    print(f"[watchdog] ищу сторожа на {args.watchdog}:{args.watchdog_port} ...")
    if not link.start(timeout=6.0):
        link.stop()
        raise SystemExit(
            "бортовой сторож не отвечает.\n"
            "Проверьте, что на дроне запущен watchdog.py и что порт доступен.")
    print("[watchdog] сторож на связи")
    return link


def _open_backend(args):
    backend = make_backend(args.backend, tcp=args.tcp,
                           camera_ip=args.camera_ip,
                           camera=not args.no_camera, logger=print)
    backend.connect()
    return backend


def _preflight_or_exit(backend, args) -> dict:
    if args.no_preflight:
        print("[preflight] пропущен по --no-preflight")
        return {"ok": True, "skipped": True}
    report = run_preflight(backend, led=not args.no_led,
                           gimbal_pitch=args.gimbal)
    if not report.get("ok"):
        for item in report.get("checks", []):
            if not item.get("ok") and item.get("required", True):
                print(f"[preflight] НЕ ПРОЙДЕНО: {item['name']} — {item['detail']}")
        raise SystemExit(
            "предполётная проверка не пройдена; полёт отменён.\n"
            f"отчёт: {STATE_DIR / ('preflight_' + backend.name + '.json')}")
    return report


def _stop_run(run, reason: str) -> None:
    """Tell the mission object why it ends, whichever API it exposes."""
    stopper = getattr(run, "abort", None) or run.cancel
    try:
        stopper(reason)
    except Exception as exc:                     # the record must not stop the landing
        print(f"[real] не удалось записать причину остановки: {exc}")


def _pilot(run, drone: RealDrone, supervisor: SafetySupervisor, label: str,
           watchdog=None) -> bool:
    """Step a mission object until it ends, with the live safety supervisor.

    Any exception from the adapter is a reason to land *now* and only then
    re-raise: an airborne aircraft must never be left with a closed connection
    because Python printed a traceback.  A watchdog that stops answering while
    the aircraft is flying is treated the same way: the second safety layer is
    a precondition, not a decoration.
    """
    last = time.monotonic()
    watchdog_lost_at: float | None = None
    try:
        while not run.done:
            now = time.monotonic()
            dt = min(0.5, max(0.01, now - last))
            last = now
            if watchdog is not None:
                if watchdog.alive():
                    watchdog_lost_at = None
                elif watchdog_lost_at is None:
                    watchdog_lost_at = now
                elif now - watchdog_lost_at > 2.0 and drone.flying:
                    print(f"[{label}] сторож не отвечает — посадка на месте")
                    _stop_run(run, "watchdog_silent")
                    drone.land_in_place()
                    _wait_landed(drone)
                    return False
            decision = supervisor.step(drone, now)
            if decision.action == "land":
                print(f"[{label}] безопасность: {decision.reason} — посадка на месте")
                _stop_run(run, decision.reason)
                drone.land_in_place()
                _wait_landed(drone)
                return False
            run.step(dt)
            time.sleep(0.02)
    except BaseException as exc:                # includes KeyboardInterrupt
        print(f"[{label}] сбой адаптера: {exc} — посадка на месте")
        _stop_run(run, f"adapter_error: {exc}")
        drone.land_in_place()
        _wait_landed(drone)
        raise
    return not getattr(run, "error", None)


def _flight_record(kind: str, run, drone: RealDrone, supervisor: SafetySupervisor,
                   extra: dict | None = None) -> dict:
    record = {
        "kind": kind,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_dir": str(getattr(run, "run_dir", "")),
        "done": bool(getattr(run, "done", False)),
        "error": getattr(run, "error", None),
        "aborted": bool(getattr(run, "aborted", False)),
        "abort_reason": getattr(run, "abort_reason", None),
        "abort_mode": getattr(run, "abort_mode", None),
        "seconds": round(float(getattr(run, "t", 0.0)), 1),
        "final": {"x": round(drone.x, 3), "y": round(drone.y, 3),
                  "alt": round(drone.alt, 3)},
        "safety_events": list(supervisor.events),
        "backend": drone.backend.describe(),
        "frame": {"name": drone.frame.name, "origin": list(drone.frame.origin),
                  "yaw_deg": drone.frame.yaw_deg},
    }
    record.update(extra or {})
    return record


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #
def cmd_preflight(args) -> int:
    backend = _open_backend(args)
    try:
        report = run_preflight(backend, led=not args.no_led,
                               gimbal_pitch=args.gimbal)
        print("\n[preflight] ИТОГ:", "ГОТОВ" if report.get("ok") else "НЕ ГОТОВ")
        return 0 if report.get("ok") else 1
    finally:
        backend.close()


def cmd_align(args) -> int:
    point = tuple(args.point)
    backend = _open_backend(args)
    try:
        snap = backend.snapshot()
        if snap.fly_state in {"land", "armed", "unknown"}:
            if snap.fly_state == "unknown":
                raise SystemExit("автопилот не сообщает состояние полёта")
            print("[align] взлёт для измерения привязки")
            if not backend.arm():
                raise SystemExit("arm отклонён: проверьте батарею и уровень")
            if not backend.takeoff():
                raise SystemExit("взлёт не подтверждён автопилотом")
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                if backend.snapshot().fly_state in {"sky", "in_sky"}:
                    break
                time.sleep(0.1)
            else:
                raise SystemExit("нет состояния IN_SKY после взлёта")
        print("[align] удерживаю точку 3 с ...")
        time.sleep(3.0)
        snap = backend.snapshot()
        if snap.pose is None:
            raise SystemExit("нет локальной позиции: OPT не отдаёт координаты")
        pose = snap.pose
        frame = compute_frame(pose, point, args.heading)
        residual = math.hypot(*frame.to_local(*point))  # sample is the origin
        save_align(frame, {
            "backend": backend.name,
            "pose_l": {"x": round(pose.x, 4), "y": round(pose.y, 4),
                       "yaw_deg": round(pose.yaw_deg, 2),
                       "alt_m": round(pose.alt_m, 3),
                       "age_s": round(snap.age_s, 3)},
            "point_f": {"x": point[0], "y": point[1]},
            "heading_f": float(args.heading),
            "residual_m": round(residual, 4),
            "method": "one placed sample: hover over the marked point",
        }, path=_align_path(args))
        print(f"[align] локальная поза: x={pose.x:+.3f} y={pose.y:+.3f} "
              f"yaw={pose.yaw_deg:+.1f}° alt={pose.alt_m:.2f} м")
        print(f"[align] привязка сохранена: origin={frame.origin} "
              f"yaw={frame.yaw_deg:+.1f}°")
        print("[align] проверьте привязку командой drift: она сравнивает "
              "координаты дрона с лазерной разметкой.")
        return 0
    finally:
        backend.land()
        _wait_backend_landed(backend)
        backend.close()


def cmd_drift(args) -> int:
    frame, _meta = _require_align(args)
    watchdog = _start_watchdog(args)
    backend = _open_backend(args)
    drone = RealDrone(backend, frame, logger=print)
    try:
        drone.connect()
        recon_start, _ = _starts(args)
        print(f"[drift] взлёт и выход в точку {recon_start}")
        drone.reset(recon_start)
        payload = run_drift(drone, alt=args.alt, ask=input)
        stats = payload.get("stats") or {}
        print("[drift] вердикт:", stats.get("verdict", "нет замеров"))
        return 0 if stats.get("max_m") is not None else 1
    finally:
        drone.land_in_place()
        _wait_landed(drone)
        drone.close()
        if watchdog is not None:
            watchdog.stop()


def cmd_camera_calib(args) -> int:
    if args.solve and not args.capture:
        payload = solve(pattern=(args.cols, args.rows), square_m=args.square,
                        out=args.out or INTRINSICS_PATH)
        return 0 if payload else 1
    backend = _open_backend(args)
    try:
        capture(backend, out_dir=args.dir or CALIB_DIR, count=args.capture)
    finally:
        backend.close()
    if args.solve:
        solve(pattern=(args.cols, args.rows), square_m=args.square,
              out=args.out or INTRINSICS_PATH)
    else:
        print("[calib] кадры сняты. Теперь: python run_real.py camera-calib --solve")
    return 0


def cmd_heartbeat(args) -> int:
    link = HeartbeatLink(args.host, port=args.port)
    if not link.start(timeout=5.0):
        link.stop()
        print("[heartbeat] сторож не ответил")
        return 1
    print("[heartbeat] сторож на связи; Ctrl+C для выхода")
    try:
        while True:
            time.sleep(1.0)
            print(f"[heartbeat] {link.describe()}")
    except KeyboardInterrupt:
        pass
    finally:
        link.stop()
    return 0


def _run_recon(args, backend, frame: LocalFrame, camera_info: dict,
               recon_start, exec_start, watchdog=None) -> tuple[bool, Path]:
    drone = RealDrone(backend, frame, logger=print)
    drone.connect()
    grabber = RealFrameGrabber(backend, logger=print)
    run_id = new_id("real_recon")
    run_dir = RUNS_DIR / run_id
    print(f"[recon] {run_id}: кадры в {run_dir}")
    run = ReconRun(drone, grabber, run_dir, frame=frame,
                   start=recon_start, executor_start=exec_start,
                   camera_info=camera_info)
    supervisor = SafetySupervisor()
    ok = _pilot(run, drone, supervisor, "recon", watchdog=watchdog)
    record = _flight_record("recon", run, drone, supervisor,
                            {"frames": run.capture_count,
                             "expected_frames": run.expected_captures})
    write_json(run_dir / "real_flight.json", record)
    if not ok:
        print(f"[recon] не завершена: {run.error}")
        return False, run_dir
    print(f"[recon] кадров {run.capture_count}/{run.expected_captures}, "
          f"{run.t:.0f} с")
    return True, run_dir


def _run_cv(run_dir: Path, budget_s: float) -> str | None:
    print("[cv] обработка кадров ...")
    payload = run_pipeline_safe(run_dir, progress=lambda stage, f:
                                print(f"[cv] {f:4.0%} {stage}"),
                                budget_s=budget_s)
    if not payload.get("ok"):
        print("[cv] ОШИБКА:", payload.get("error"))
        return None
    result = payload["result"]
    report = result.report
    print(f"[cv] объектов {report['counts']['objects']}, "
          f"целей {report['counts']['mission_targets']}, "
          f"проверка {report['calibration']['worst_check_mm']:.1f} мм")
    if not result.valid:
        print("[cv] миссия невалидна:", ", ".join(result.errors))
        return None
    print(f"[cv] миссия: {result.mission_path}")
    return result.mission_path


def _run_mission(args, backend, frame: LocalFrame, mission_path: str,
                 exec_start, watchdog=None) -> bool:
    drone = RealDrone(backend, frame, logger=print)
    drone.connect()
    REAL_STATE.mkdir(parents=True, exist_ok=True)
    run_dir = RUNS_DIR / new_id("real_exec")
    print(f"[exec] {Path(mission_path).name} -> {run_dir}")
    run = ExecutorRun(
        drone, mission_path, run_dir, frame=frame, start=exec_start,
        registry_path=REAL_STATE / "action_registry.json",
        navigation_source=lambda: (drone.pose_age_s, drone.link_alive))
    supervisor = SafetySupervisor()
    ok = _pilot(run, drone, supervisor, "exec", watchdog=watchdog)
    record = _flight_record("exec", run, drone, supervisor, {
        "mission_path": str(mission_path),
        "confirmed": [a.get("target_id") for a in run.actions
                      if a.get("status") == "confirmed"],
    })
    write_json(run_dir / "real_flight.json", record)
    confirmed = record["confirmed"]
    print(f"[exec] подтверждено {len(confirmed)}, "
          f"режим {run.abort_mode or '—'}, {run.t:.0f} с")
    return ok


def cmd_recon(args) -> int:
    frame, _meta = _require_align(args)
    camera_info = _camera_info(args)
    recon_start, exec_start = _starts(args)
    watchdog = _start_watchdog(args)
    backend = _open_backend(args)
    try:
        _preflight_or_exit(backend, args)
        ok, run_dir = _run_recon(args, backend, frame, camera_info,
                                 recon_start, exec_start, watchdog=watchdog)
        if not ok:
            return 1
        mission = _run_cv(run_dir, args.budget)
        return 0 if mission else 1
    finally:
        backend.close()
        if watchdog is not None:
            watchdog.stop()


def cmd_mission(args) -> int:
    frame, _meta = _require_align(args)
    mission_path = Path(args.mission) if args.mission else MISSIONS_DIR / "latest_valid.json"
    if not mission_path.exists():
        raise SystemExit(f"нет файла миссии: {mission_path}")
    _recon_start, exec_start = _starts(args)
    watchdog = _start_watchdog(args)
    backend = _open_backend(args)
    try:
        _preflight_or_exit(backend, args)
        ok = _run_mission(args, backend, frame, str(mission_path), exec_start,
                          watchdog=watchdog)
        return 0 if ok else 1
    finally:
        backend.close()
        if watchdog is not None:
            watchdog.stop()


def cmd_demo(args) -> int:
    """Recon, CV, mission: the full pipeline in one process."""
    frame, _meta = _require_align(args)
    camera_info = _camera_info(args)
    recon_start, exec_start = _starts(args)
    watchdog = _start_watchdog(args)
    backend = _open_backend(args)
    try:
        _preflight_or_exit(backend, args)
        ok, run_dir = _run_recon(args, backend, frame, camera_info,
                                 recon_start, exec_start, watchdog=watchdog)
        if not ok:
            return 1
        mission = _run_cv(run_dir, args.budget)
        if not mission:
            return 1
        if args.recon_only:
            print("[demo] остановка после разведки (--recon-only)")
            return 0
        ok = _run_mission(args, backend, frame, mission, exec_start,
                          watchdog=watchdog)
        return 0 if ok else 1
    finally:
        backend.close()
        if watchdog is not None:
            watchdog.stop()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _common(parser: argparse.ArgumentParser, *, flight: bool) -> None:
    parser.add_argument("--backend", default="pioneer",
                        choices=("pioneer", "fake"),
                        help="pioneer — реальный борт, fake — стенд без железа")
    parser.add_argument("--tcp", default="10.42.0.1:20556",
                        help="адрес SDK автопилота (по USB 10.42.1.1:20556, "
                             "на борту 127.0.0.1:20556)")
    parser.add_argument("--camera-ip", default=None,
                        help="адрес камеры host:port (по умолчанию хост из --tcp, порт 8554)")
    parser.add_argument("--no-camera", action="store_true",
                        help="не открывать видеопоток")
    parser.add_argument("--no-led", action="store_true",
                        help="не проверять светодиод на предполётной")
    parser.add_argument("--gimbal", type=float, default=-80.0,
                        help="угол сервокамеры для проверки, градусы")
    if not flight:
        return
    parser.add_argument("--align", default=None,
                        help="файл привязки (по умолчанию state/real_align.json)")
    parser.add_argument("--intrinsics", default=None,
                        help="файл калибровки камеры (state/camera_intrinsics.json)")
    parser.add_argument("--allow-nominal-camera", action="store_true",
                        help="стенд: считать камеру номинальной 70° (геометрия врёт)")
    parser.add_argument("--watchdog", default="10.42.0.1",
                        help="IP бортового сторожа; пусто — без сторожа")
    parser.add_argument("--watchdog-port", type=int, default=9999)
    parser.add_argument("--no-watchdog", action="store_true",
                        help="разрешить полёт без сторожа (только стенд)")
    parser.add_argument("--no-preflight", action="store_true")
    parser.add_argument("--start", nargs=2, type=float, metavar=("X", "Y"),
                        help="точка старта разведки в F")
    parser.add_argument("--exec-start", nargs=2, type=float, metavar=("X", "Y"),
                        help="точка старта исполнителя в F")
    parser.add_argument("--budget", type=float, default=EXEC_LIMIT_SECONDS,
                        help="бюджет миссии, с")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Полёт на реальном дроне (адаптер AT11-2)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("preflight", help="предполётная проверка без полёта")
    _common(p, flight=False)
    p.set_defaults(func=cmd_preflight)

    p = sub.add_parser("align", help="измерить привязку L -> F на точке")
    _common(p, flight=False)
    p.add_argument("--point", nargs=2, type=float, required=True,
                   metavar=("X", "Y"), help="точка в F, над которой висит дрон")
    p.add_argument("--heading", type=float, required=True,
                   help="куда смотрит нос, градусы F (0 = +y, 90 = +x)")
    p.set_defaults(func=cmd_align)

    p = sub.add_parser("drift", help="проверить дрейф OPT по лазерной разметке")
    _common(p, flight=True)
    p.add_argument("--alt", type=float, default=ALT_NOMINAL)
    p.set_defaults(func=cmd_drift)

    p = sub.add_parser("camera-calib", help="калибровка камеры по шахматной доске")
    _common(p, flight=False)
    p.add_argument("--capture", type=int, default=0, help="снять N кадров")
    p.add_argument("--solve", action="store_true", help="решить по снятым кадрам")
    p.add_argument("--dir", default=None, help="каталог кадров")
    p.add_argument("--out", default=None, help="куда записать intrinsics")
    p.add_argument("--cols", type=int, default=8)
    p.add_argument("--rows", type=int, default=6)
    p.add_argument("--square", type=float, default=0.025,
                   help="сторона клетки, м")
    p.set_defaults(func=cmd_camera_calib)

    p = sub.add_parser("heartbeat", help="проверить связь с бортовым сторожем")
    p.add_argument("--host", default="10.42.0.1")
    p.add_argument("--port", type=int, default=9999)
    p.set_defaults(func=cmd_heartbeat)

    p = sub.add_parser("recon", help="разведка + CV, без исполнителя")
    _common(p, flight=True)
    p.set_defaults(func=cmd_recon)

    p = sub.add_parser("mission", help="исполнитель по готовой миссии")
    _common(p, flight=True)
    p.add_argument("--mission", default=None)
    p.set_defaults(func=cmd_mission)

    p = sub.add_parser("demo", help="разведка + CV + исполнитель")
    _common(p, flight=True)
    p.add_argument("--recon-only", action="store_true",
                   help="остановиться после разведки и CV")
    p.set_defaults(func=cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\n[real] остановлено оператором")
        return 130


if __name__ == "__main__":
    sys.exit(main())
