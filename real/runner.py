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
from real import fleet
from real import link as wifi_link
from real.backends import make_backend
from real.calib_camera import CALIB_DIR, INTRINSICS_PATH, capture, load_intrinsics, solve
from real.drift import run_drift
from real.drone import POSE_FRESH_SECONDS, RealDrone
from real.flight_frames import ALIGN_KIND, CALIB_KIND, RECON_KIND, FlightFrames
from real.grabber import RealFrameGrabber
from real.heartbeat import HeartbeatLink
from real.preflight import run_preflight
from real.safety import SafetySupervisor
from real.viz_link import launch_for_flight, open_bridge
from shared.contracts import new_id, write_json
from shared.frames import LocalFrame
from shared.profile import BASE_PROFILE, PROFILES, FieldProfile, get_profile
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
def _profile(args) -> FieldProfile:
    name = getattr(args, "profile", None)
    if not name:
        role = getattr(args, "role", None)
        if getattr(args, "backend", "pioneer") == "pioneer" or role in {"recon", "executor"}:
            name = "final_3x3"
        else:
            name = "base"
    return get_profile(name)


def _starts(args) -> tuple[tuple[float, float], tuple[float, float]]:
    """Take-off points in F.

    ``data/layout.json`` is deliberately **not** read here: it is a simulator
    artefact that is regenerated on every run, and a stale copy would move the
    real take-off point without anyone noticing.  The defaults come from the
    selected field profile (``--profile``); anything else must be typed.

    For the printed field the legacy points were scaled proportionally:
    recon (0.95, 1.70) -> (0.475, 1.275), exec (3.00, 2.00) -> (1.500, 1.500).
    """
    prof = _profile(args)
    defaults = dict(FALLBACK_STARTS)
    defaults.update(getattr(prof, "starts", {}) or {})
    recon = tuple(args.start) if args.start else tuple(defaults["recon"])
    executor = tuple(args.exec_start) if args.exec_start else tuple(defaults["executor"])
    return recon, executor


def _role(args) -> str | None:
    return getattr(args, "role", None)


def _align_path(args) -> Path:
    """Never let a bench run overwrite the alignment measured on hardware."""
    explicit = getattr(args, "align", None)
    if explicit:
        return Path(explicit)
    role = _role(args)
    if role:
        if args.backend == "fake":
            return STATE_DIR / f"real_align_{role}.fake.json"
        return fleet.align_path(role)
    return STATE_DIR / ("real_align.fake.json" if args.backend == "fake"
                        else "real_align.json")


def _intrinsics_path(args) -> Path:
    if getattr(args, "intrinsics", None):
        return Path(args.intrinsics)
    role = _role(args)
    if role:
        return fleet.intrinsics_path(role)
    return INTRINSICS_PATH


def _verify_align_live(backend, meta: dict, role: str | None = None) -> None:
    """The alignment must belong to the current boot and to this airframe."""
    from datetime import datetime, timezone
    saved_at = meta.get("saved_at")
    if saved_at:
        try:
            stamp = datetime.fromisoformat(str(saved_at).replace("Z", "+00:00"))
        except ValueError as exc:
            raise SystemExit(f"в файле привязки неверная дата saved_at: {saved_at}") from exc
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        if (datetime.now(timezone.utc) - stamp).total_seconds() < -300:
            raise SystemExit("дата привязки в будущем — проверьте часы ноутбука и повторите align")
    if getattr(backend, "name", "") != "pioneer":
        return
    if meta.get("backend") not in (None, "pioneer"):
        raise SystemExit(
            f"привязка снята другим бэкендом ({meta.get('backend')}) — выполните align заново")
    current = backend.boot_count() if hasattr(backend, "boot_count") else None
    saved = meta.get("boot_count")
    if current is None or saved is None:
        raise SystemExit(
            "привязка не привязана к текущей загрузке дрона "
            "(нет bootCount) — выполните align заново на этой загрузке")
    if int(current) != int(saved):
        raise SystemExit(
            f"привязка устарела: дрон перезагружен (bootCount {current} != "
            f"{saved} в файле) — выполните align заново на площадке")
    if role:
        start = fleet.spec(role).get("start")
        point = meta.get("point_f")
        if start and isinstance(point, dict):
            off = math.hypot(float(point.get("x", 0.0)) - float(start[0]),
                             float(point.get("y", 0.0)) - float(start[1]))
            if off > 0.15:
                raise SystemExit(
                    f"привязка снята на точке ({point.get('x')}, {point.get('y')}), "
                    f"а старт роли {role} ({start[0]}, {start[1]}); "
                    "выполните align на своей стартовой точке")


def _require_align(args) -> tuple[LocalFrame, dict]:
    path = _align_path(args)
    try:
        return load_align(path)
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(
            "нет актуальной измеренной привязки систем координат.\n"
            "Поставьте дрон на размеченную точку и выполните:\n"
            "  python run_real.py align --point X Y --heading H\n"
            f"({exc})") from exc


def _camera_info(args) -> dict:
    """Intrinsics for the CV pipeline, in analysis pixels.

    Without a measured focal length the pipeline would use the simulator's
    70 deg field of view, which is not this camera.  A real survey therefore
    refuses to start unless the operator explicitly accepts the nominal model.
    """
    path = _intrinsics_path(args)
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
        "cx": analysis.cx,
        "cy": analysis.cy,
        "hfov_deg": analysis.hfov_deg,
        "source": "chessboard",
        "native": native.as_dict(),
        "dist": list(native.dist),
    }


def _frames(args, kind: str | None = None) -> tuple[FlightFrames, Path | None]:
    """One archive folder per command; its subfolder for the current stage."""
    archive = getattr(args, "_flight_frames", None)
    if archive is None:
        archive = FlightFrames(logger=print)
        try:
            setattr(args, "_flight_frames", archive)
        except Exception:
            pass
        print(f"[frames] кадры сохраняются в: {archive.dir}")
    sub = archive.subdir(kind) if kind else None
    if sub is not None:
        print(f"[frames] {kind}: {sub}")
    return archive, sub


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


def _prepare_onboard(args, profile=None, *, watchdog: bool = True) -> None:
    """Bring the onboard helpers up over SSH before the flight.

    Camera relay (RTSP), the heartbeat watchdog and the camera servo are all
    board-local.  With ``--no-onboard`` or a non-pioneer backend nothing is
    touched; without SSH the steps are only reported.
    """
    if getattr(args, "backend", "pioneer") != "pioneer":
        return
    if getattr(args, "no_onboard", False):
        print("[onboard] пропущено по --no-onboard")
        return
    opts = _ssh_opts(args)
    from real import remote
    stream = (getattr(args, "camera_stream", None)
              or (fleet.spec(_role(args)).get("camera_stream") if _role(args) else None)
              or "maincamera")
    kh = opts["known_hosts"]
    if not getattr(args, "no_camera", False) or profile is not None:
        remote.ensure_stream(host=opts["host"], user=opts["user"], key=opts["key"],
                             stream=stream, known_hosts=kh)
    if watchdog and not getattr(args, "no_watchdog", False) and getattr(args, "watchdog", ""):
        remote.ensure_watchdog(host=opts["host"], user=opts["user"], key=opts["key"],
                               port=args.watchdog_port, known_hosts=kh)
    if profile is not None and profile.gimbal_deg is not None:
        remote.set_gimbal(host=opts["host"], user=opts["user"], key=opts["key"],
                          angle=profile.gimbal_deg, known_hosts=kh)


def _ssh_opts(args) -> dict:
    role = _role(args)
    spec = fleet.spec(role) if role else {}
    ssh = spec.get("ssh") or {}
    host = ssh.get("host") or str(getattr(args, "tcp", "10.42.0.1:20556")).split(":")[0]
    default_kh = str(Path.home() / ".ssh" / f"at11_known_hosts_{role}") if role else None
    return {"host": host,
            "user": ssh.get("user") or "pioneermini",
            "key": ssh.get("key") or None,
            "known_hosts": ssh.get("known_hosts") or default_kh}


def _gimbal_hook(args):
    if getattr(args, "backend", "pioneer") != "pioneer":
        return None
    opts = _ssh_opts(args)

    def hook(deg: float) -> bool:
        from real import remote
        return remote.set_gimbal(host=opts["host"], user=opts["user"],
                                 key=opts["key"], angle=deg,
                                 known_hosts=opts["known_hosts"])
    return hook


def _open_backend(args, profile=None):
    if getattr(args, "backend", "pioneer") == "pioneer":
        spec = fleet.spec(_role(args)) if _role(args) else {}
        name = spec.get("board_config")
        if name:
            from real import board
            try:
                board.install(str(name))
            except Exception as exc:
                print(f"[board] не удалось установить board_config {name!r}: {exc}")
    last_error = None
    for attempt in range(1, 4):
        backend = make_backend(args.backend, tcp=args.tcp,
                               camera_ip=args.camera_ip,
                               camera=not args.no_camera, logger=print,
                               gimbal_hook=_gimbal_hook(args))
        try:
            backend.connect()
            return backend
        except Exception as exc:
            last_error = exc
            if attempt < 3:
                print(f"[real] подключение не удалось ({attempt}/3): {exc} — повтор")
                try:
                    backend.close()
                except Exception:
                    pass
                time.sleep(1.0)
    raise last_error


def _preflight_or_exit(backend, args, profile=None) -> dict:
    if getattr(args, "no_preflight", False):
        print("[preflight] пропущен по --no-preflight")
        return {"ok": True, "skipped": True}
    gimbal_pitch = getattr(args, "gimbal", -80.0)
    if profile is not None and profile.gimbal_deg is not None:
        gimbal_pitch = profile.gimbal_deg
    role = _role(args)
    save_path = (fleet.preflight_path(role, backend.name)
                 if role else STATE_DIR / f"preflight_{backend.name}.json")
    report = run_preflight(backend, led=not getattr(args, "no_led", False),
                           gimbal_pitch=gimbal_pitch, save_path=save_path)
    if not report.get("ok"):
        for item in report.get("checks", []):
            if not item.get("ok") and item.get("required", True):
                print(f"[preflight] НЕ ПРОЙДЕНО: {item['name']} — {item['detail']}")
        raise SystemExit(
            "предполётная проверка не пройдена; полёт отменён.\n"
            f"отчёт: {save_path}")
    return report


def _stop_run(run, reason: str) -> None:
    """Tell the mission object why it ends, whichever API it exposes."""
    stopper = getattr(run, "abort", None) or run.cancel
    try:
        stopper(reason)
    except Exception as exc:                     # the record must not stop the landing
        print(f"[real] не удалось записать причину остановки: {exc}")


def _start_link_monitor(args):
    if getattr(args, "backend", "pioneer") != "pioneer":
        return None
    role = _role(args)
    spec = fleet.spec(role) if role else {}
    ssid = str(spec.get("ssid") or "")
    if not ssid:
        return None
    monitor = wifi_link.LinkMonitor(ssid, str(spec.get("bssid") or ""))
    monitor.start()
    return monitor


def _set_drone_guards(drone, profile, margin: float = 0.15) -> None:
    """Keep the real aircraft inside the sheet and out of the no-fly zone."""
    if profile is None:
        return
    drone.safe_bounds = (float(margin), float(profile.field_w) - float(margin),
                         float(margin), float(profile.field_h) - float(margin))
    drone.safe_no_fly = [(float(x), float(y)) for x, y in (profile.no_fly or ())]


def _pilot(run, drone: RealDrone, supervisor: SafetySupervisor, label: str,
           watchdog=None, link_monitor=None, viz=None) -> bool:
    def emit(final: bool = False) -> None:
        if viz is not None:
            try:
                viz.state(run, drone, label, final=final)
            except Exception:
                pass
    """Step a mission object until it ends, with the live safety supervisor.

    Any exception from the adapter is a reason to land *now* and only then
    re-raise: an airborne aircraft must never be left with a closed connection
    because Python printed a traceback.  A watchdog that stops answering while
    the aircraft is flying is treated the same way: the second safety layer is
    a precondition, not a decoration.
    """
    last = time.monotonic()
    watchdog_lost_at: float | None = None
    emit()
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
                    emit(final=True)
                    return False
            if link_monitor is not None and not link_monitor.ok and drone.flying:
                print(f"[{label}] Wi-Fi: {link_monitor.reason} — посадка на месте")
                _stop_run(run, link_monitor.reason or "wifi_changed")
                drone.land_in_place()
                _wait_landed(drone)
                emit(final=True)
                return False
            decision = supervisor.step(drone, now)
            if decision.action == "land":
                detail = ""
                if supervisor.events:
                    detail = str(supervisor.events[-1].get("detail") or "")
                print(f"[{label}] безопасность: {decision.reason}"
                      + (f" ({detail})" if detail else "") + " — посадка на месте")
                _stop_run(run, decision.reason)
                # Battery/altitude aborts with a live fix must not come down
                # on the garden beds: fly back to the pad and land there.
                if (decision.reason in {"battery_low", "battery_hot", "altitude_low"}
                        and not getattr(drone, "stale", False)
                        and getattr(drone, "link_alive", False)
                        and hasattr(run, "home_l")):
                    try:
                        hx, hy = run.frame.to_field(*run.home_l)
                        print(f"[{label}] возврат на старт ({hx:.2f}, {hy:.2f}) перед посадкой")
                        drone.goto(hx, hy, ALT_NOMINAL)
                        deadline = time.monotonic() + 15.0
                        while time.monotonic() < deadline:
                            drone.update(0.05)
                            if drone.arrived and drone.alt_reached:
                                break
                            time.sleep(0.05)
                    except Exception as exc:
                        print(f"[{label}] возврат на старт не удался: {exc} — посадка на месте")
                drone.land_in_place()
                _wait_landed(drone)
                emit(final=True)
                return False
            run.step(dt)
            emit()
            time.sleep(0.02)
    except BaseException as exc:                # includes KeyboardInterrupt
        print(f"[{label}] сбой адаптера: {exc} — посадка на месте")
        _stop_run(run, f"adapter_error: {exc}")
        drone.land_in_place()
        _wait_landed(drone)
        emit(final=True)
        raise
    if getattr(run, "error", None) and drone.flying:
        print(f"[{label}] миссия прервана ({run.error}) — посадка на месте")
        drone.land_in_place()
        _wait_landed(drone)
    emit(final=True)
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
    profile = _profile(args)
    _prepare_onboard(args, profile, watchdog=False)
    backend = _open_backend(args, profile)
    try:
        gimbal_pitch = profile.gimbal_deg if profile.gimbal_deg is not None else args.gimbal
        role = _role(args)
        save_path = (fleet.preflight_path(role, backend.name)
                     if role else STATE_DIR / f"preflight_{backend.name}.json")
        report = run_preflight(backend, led=not args.no_led,
                               gimbal_pitch=gimbal_pitch, save_path=save_path)
        print("\n[preflight] ИТОГ:", "ГОТОВ" if report.get("ok") else "НЕ ГОТОВ")
        return 0 if report.get("ok") else 1
    finally:
        backend.close()


def cmd_align(args) -> int:
    point = tuple(args.point)
    profile = _profile(args)
    # Restart the on-board watchdog and send heartbeats during align too.  A
    # watchdog left over from an earlier recon/preflight attempt already has
    # an old last_seen timestamp; without heartbeats it switches the autopilot
    # to LAND about two seconds after every take-off.
    _prepare_onboard(args, profile)
    watchdog = None
    backend = _open_backend(args)
    try:
        _preflight_or_exit(backend, args, profile)
        watchdog = _start_watchdog(args)
        gimbal_deg = profile.gimbal_deg
        if gimbal_deg is not None:
            backend.set_gimbal(gimbal_deg)
        deadline = time.monotonic() + 5.0
        while True:
            snap = backend.snapshot()
            if snap.fly_state != "unknown" or time.monotonic() >= deadline:
                break
            time.sleep(0.05)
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
        # Take-off mode has no horizontal setpoint and drifts forward ~25 cm
        # in 3 s.  Give it only a moment to clear the pad, then immediately
        # command the origin/hover altitude instead of letting it sail on.
        time.sleep(0.6)
        snap = backend.snapshot()
        if snap.pose is None:
            raise SystemExit("нет локальной позиции: OPT не отдаёт координаты")
        pose = snap.pose
        z_hold = 1.0
        print(f"[align] возврат над стартом: снос {math.hypot(pose.x, pose.y):.3f} м")
        backend.fly_to(0.0, 0.0, z_hold, 0.30, yaw=0.0, time_s=4)
        deadline_hold = time.monotonic() + 10.0
        stable = 0
        hover_ok = False
        while time.monotonic() < deadline_hold:
            time.sleep(0.15)
            snap = backend.snapshot()
            pose = snap.pose
            if pose is None:
                stable = 0
                continue
            if (math.hypot(pose.x, pose.y) <= 0.06
                    and abs(pose.alt_m - z_hold) <= 0.12
                    and snap.fly_state in {"sky", "in_sky"}):
                stable += 1
                if stable >= 3:
                    hover_ok = True
                    break
            else:
                stable = 0
        if pose is None:
            raise SystemExit("нет локальной позиции после возврата над стартом")
        if not hover_ok or pose.alt_m < 0.50:
            raise SystemExit(
                f"зависание для align не подтверждено: alt={pose.alt_m:.2f} м "
                f"при цели {z_hold:.2f} м, состояние {snap.fly_state}; "
                "привязка не сохранена")
        try:
            frame_img = backend.grab_frame(timeout=3.0)
            if frame_img is not None:
                import cv2
                ok, buf = cv2.imencode(".png", frame_img)
                if ok:
                    role = _role(args)
                    hover_path = STATE_DIR / f"real_align_hover_{role or backend.name}.png"
                    hover_path.write_bytes(buf.tobytes())
                    print(f"[align] кадр зависания: {hover_path}")
                    archive, _ = _frames(args, ALIGN_KIND)
                    copy_path = archive.save(hover_path, ALIGN_KIND)
                    if copy_path is not None:
                        print(f"[align] копия кадра зависания: {copy_path}")
        except Exception as exc:
            print(f"[align] кадр зависания не снят: {exc}")
        frame = compute_frame(pose, point, args.heading)
        residual = math.hypot(*frame.to_local(*point))  # hover drift from the pad
        print(f"[align] снос после возврата: {residual:.3f} м")
        if residual > 0.10:
            raise SystemExit(
                f"снос при старте слишком большой: {residual:.3f} м "
                "(дрон не вернулся над меткой; привязка не сохранена)")
        boot_count = backend.boot_count() if hasattr(backend, "boot_count") else None
        save_align(frame, {
            "backend": backend.name,
            "boot_count": boot_count,
            "pose_l": {"x": round(pose.x, 4), "y": round(pose.y, 4),
                       "yaw_deg": round(pose.yaw_deg, 2),
                       "alt_m": round(pose.alt_m, 3),
                       "age_s": round(snap.age_s, 3)},
            "point_f": {"x": point[0], "y": point[1]},
            "heading_f": float(args.heading),
            "residual_m": round(residual, 4),
            "method": "return over local origin, then one hover sample",
        }, path=_align_path(args))
        print(f"[align] локальная поза: x={pose.x:+.3f} y={pose.y:+.3f} "
              f"yaw={pose.yaw_deg:+.1f}° alt={pose.alt_m:.2f} м")
        print(f"[align] привязка сохранена: origin={frame.origin} "
              f"yaw={frame.yaw_deg:+.1f}° bootCount={boot_count}")
        print("[align] проверьте привязку командой drift: она сравнивает "
              "координаты дрона с лазерной разметкой.")
        return 0
    finally:
        backend.land()
        _wait_backend_landed(backend)
        try:
            role = _role(args)
            diag = backend.describe()
            write_json(STATE_DIR / f"real_align_diag_{role or backend.name}.json",
                       diag)
        except Exception:
            pass
        backend.close()
        if watchdog is not None:
            watchdog.stop()


def cmd_drift(args) -> int:
    frame, align_meta = _require_align(args)
    watchdog = _start_watchdog(args)
    backend = _open_backend(args)
    _verify_align_live(backend, align_meta, _role(args))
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
                        out=args.out or _intrinsics_path(args))
        return 0 if payload else 1
    _prepare_onboard(args, _profile(args), watchdog=False)
    _, calib_dir = _frames(args, CALIB_KIND) if args.capture else (None, None)
    backend = _open_backend(args)
    try:
        capture(backend, out_dir=args.dir or CALIB_DIR, count=args.capture,
                mirror_dir=calib_dir)
    finally:
        backend.close()
    if args.solve:
        solve(pattern=(args.cols, args.rows), square_m=args.square,
              out=args.out or _intrinsics_path(args))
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
               recon_start, exec_start, watchdog=None, profile=None
               ) -> tuple[bool, Path]:
    drone = RealDrone(backend, frame, logger=print)
    drone.connect()
    drone.role = _role(args)
    _set_drone_guards(drone, profile or BASE_PROFILE)
    archive, recon_dir = _frames(args, RECON_KIND)
    grabber = RealFrameGrabber(backend, logger=print, mirror_dir=recon_dir)
    run_id = new_id("real_recon")
    run_dir = RUNS_DIR / run_id
    print(f"[recon] {run_id}: кадры в {run_dir}")
    run = ReconRun(drone, grabber, run_dir, frame=frame,
                   start=recon_start, executor_start=exec_start,
                   camera_info=camera_info, profile=profile)
    viz = open_bridge(args)
    if viz is not None:
        prof = profile or run.profile
        viz.start("recon", drone.role, prof.name, {
            "starts": {"recon": list(recon_start), "executor": list(exec_start)},
            "scan": [list(p) for p in prof.scan_path],
            "calib_point": list(prof.calib_point),
            "alt": prof.alt_nominal,
            "calib_alt": prof.calib_alt if prof.calib_alt is not None else prof.alt_nominal,
            "plot_classes": dict(prof.plot_classes),
        })
    supervisor = SafetySupervisor()
    monitor = _start_link_monitor(args)
    try:
        ok = _pilot(run, drone, supervisor, "recon", watchdog=watchdog,
                    link_monitor=monitor, viz=viz)
    finally:
        if monitor is not None:
            monitor.stop()
        if viz is not None:
            viz.close()
        archive.copy_json(run_dir / "frames", RECON_KIND)
    role = _role(args)
    record = _flight_record("recon", run, drone, supervisor,
                            {"frames": run.capture_count,
                             "expected_frames": run.expected_captures,
                             "role": role,
                             "drone_label": fleet.spec(role).get("label", "") if role else ""})
    write_json(run_dir / "real_flight.json", record)
    if not ok:
        print(f"[recon] не завершена: {run.error}")
        return False, run_dir
    print(f"[recon] кадров {run.capture_count}/{run.expected_captures}, "
          f"{run.t:.0f} с")
    return True, run_dir


def _run_cv(run_dir: Path, budget_s: float, profile=None, anchor=None,
            allow_failed: bool = False) -> str | None:
    print("[cv] обработка кадров ...")
    payload = run_pipeline_safe(run_dir, progress=lambda stage, f:
                                print(f"[cv] {f:4.0%} {stage}"),
                                budget_s=budget_s, profile=profile, anchor=anchor,
                                allow_failed=allow_failed)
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
                 exec_start, watchdog=None, profile=None) -> bool:
    drone = RealDrone(backend, frame, logger=print)
    drone.connect()
    REAL_STATE.mkdir(parents=True, exist_ok=True)
    run_dir = RUNS_DIR / new_id("real_exec")
    print(f"[exec] {Path(mission_path).name} -> {run_dir}")
    role = _role(args)
    drone.role = role
    _set_drone_guards(drone, profile or BASE_PROFILE)
    run = ExecutorRun(
        drone, mission_path, run_dir, frame=frame, start=exec_start,
        registry_path=fleet.action_registry_path(role),
        navigation_source=lambda: (drone.pose_age_s, drone.link_alive),
        localization_timeout_s=POSE_FRESH_SECONDS,
        profile=profile)
    viz = open_bridge(args)
    if viz is not None:
        prof = profile or run.profile
        viz.start("exec", role, prof.name, {
            "starts": {"executor": list(exec_start), "recon": list(prof.starts.get("recon", (0.475, 1.0)))},
            "mission": run.mission,
            "plan": run.plan,
            "targets": list((run.plan or {}).get("targets", [])),
            "route": list((run.plan or {}).get("route", [])),
            "order": list((run.plan or {}).get("order", [])),
            "plot_classes": dict(prof.plot_classes),
        })
    supervisor = SafetySupervisor()
    monitor = _start_link_monitor(args)
    try:
        ok = _pilot(run, drone, supervisor, "exec", watchdog=watchdog,
                    link_monitor=monitor, viz=viz)
    finally:
        if monitor is not None:
            monitor.stop()
        if viz is not None:
            viz.close()
    record = _flight_record("exec", run, drone, supervisor, {
        "mission_path": str(mission_path),
        "role": role,
        "drone_label": fleet.spec(role).get("label", "") if role else "",
        "confirmed": [a.get("target_id") for a in run.actions
                      if a.get("status") == "confirmed"],
    })
    write_json(run_dir / "real_flight.json", record)
    confirmed = record["confirmed"]
    print(f"[exec] подтверждено {len(confirmed)}, "
          f"режим {run.abort_mode or '—'}, {run.t:.0f} с")
    return ok


def cmd_recon(args) -> int:
    frame, align_meta = _require_align(args)
    camera_info = _camera_info(args)
    recon_start, exec_start = _starts(args)
    profile = _profile(args)
    launch_for_flight(args)
    _prepare_onboard(args, profile)
    watchdog = None
    backend = None
    try:
        backend = _open_backend(args, profile)
        _verify_align_live(backend, align_meta, _role(args))
        _preflight_or_exit(backend, args, profile)
        # Start heartbeats only when the aircraft is actually about to fly;
        # long SDK connects/preflight C calls must not starve the pulse file.
        watchdog = _start_watchdog(args)
        ok, run_dir = _run_recon(args, backend, frame, camera_info,
                                 recon_start, exec_start, watchdog=watchdog,
                                 profile=profile)
        all_frames = False
        if not ok:
            try:
                from shared.contracts import read_json
                meta = read_json(run_dir / "run.json")
                expected = 1 + len(profile.scan_path or ())
                all_frames = len(meta.get("frames", [])) >= expected
            except Exception:
                all_frames = False
            if not all_frames:
                return 1
            print("[recon] кадры сняты полностью до посадки — продолжаю CV")
        mission = _run_cv(run_dir, args.budget, profile=profile, anchor=frame,
                          allow_failed=not ok)
        return 0 if mission else 1
    finally:
        if backend is not None:
            backend.close()
        if watchdog is not None:
            watchdog.stop()


def cmd_mission(args) -> int:
    frame, align_meta = _require_align(args)
    mission_path = Path(args.mission) if args.mission else MISSIONS_DIR / "latest_valid.json"
    if not mission_path.exists():
        raise SystemExit(f"нет файла миссии: {mission_path}")
    _recon_start, exec_start = _starts(args)
    profile = _profile(args)
    launch_for_flight(args)
    _prepare_onboard(args, profile)
    watchdog = None
    backend = None
    try:
        backend = _open_backend(args, profile)
        _verify_align_live(backend, align_meta, _role(args))
        _preflight_or_exit(backend, args, profile)
        watchdog = _start_watchdog(args)
        ok = _run_mission(args, backend, frame, str(mission_path), exec_start,
                          watchdog=watchdog, profile=profile)
        return 0 if ok else 1
    finally:
        if backend is not None:
            backend.close()
        if watchdog is not None:
            watchdog.stop()


def cmd_demo(args) -> int:
    """Recon, CV, mission: the full pipeline in one process."""
    frame, align_meta = _require_align(args)
    camera_info = _camera_info(args)
    recon_start, exec_start = _starts(args)
    profile = _profile(args)
    launch_for_flight(args)
    _prepare_onboard(args, profile)
    watchdog = _start_watchdog(args)
    backend = _open_backend(args, profile)
    try:
        _verify_align_live(backend, align_meta, _role(args))
        _preflight_or_exit(backend, args, profile)
        ok, run_dir = _run_recon(args, backend, frame, camera_info,
                                 recon_start, exec_start, watchdog=watchdog,
                                 profile=profile)
        if not ok:
            return 1
        mission = _run_cv(run_dir, args.budget, profile=profile, anchor=frame)
        if not mission:
            return 1
        if args.recon_only:
            print("[demo] остановка после разведки (--recon-only)")
            return 0
        ok = _run_mission(args, backend, frame, mission, exec_start,
                          watchdog=watchdog, profile=profile)
        return 0 if ok else 1
    finally:
        backend.close()
        if watchdog is not None:
            watchdog.stop()


def cmd_field(args) -> int:
    """Print the selected field profile (geometry the real run will use)."""
    prof = _profile(args)
    import json
    print(json.dumps(prof.to_dict(), ensure_ascii=False, indent=2))
    print("starts:", {k: tuple(v) for k, v in prof.starts.items()})
    print("scan:", prof.scan_path or "lanes")
    print("calib point:", prof.calib_point, "alt:", prof.calib_alt)
    return 0


def cmd_link(args) -> int:
    """Show the Wi-Fi association, or switch it to one role's access point."""
    status = wifi_link.wifi_status()
    print(f"[link] Wi-Fi: {status.state} «{status.ssid}» bssid={status.bssid} "
          f"signal={status.signal}")
    roles = fleet.load().get("roles", {})
    if roles:
        for role, entry in roles.items():
            spec = fleet.spec(role)
            if not spec.get("ssid"):
                continue
            match = (status.ssid == spec["ssid"]
                     and (not spec.get("bssid") or status.bssid.lower()
                          == str(spec["bssid"]).lower()))
            print(f"[link]   {role} ({spec.get('label') or '—'}): ssid={spec['ssid']} "
                  f"bssid={spec.get('bssid') or '—'}"
                  + ("  <- подключено" if match else ""))
    target = getattr(args, "to", None)
    if target:
        spec = fleet.spec(target)
        if not spec.get("ssid"):
            raise SystemExit(f"роль {target}: не задан ssid в state/drones.json")
        result = wifi_link.ensure(spec)
        print("[link]", "готово" if result.get("ok") else result.get("error"))
        return 0 if result.get("ok") else 1
    return 0


def _phase_namespace(args, role: str, profile_name: str | None,
                     mission_path: str | None = None) -> argparse.Namespace:
    """Per-role copy of the CLI args: connection, starts and artefacts."""
    spec = fleet.spec(role)
    ns = argparse.Namespace(**vars(args))
    ns.role = role
    ns.profile = profile_name
    ns.tcp = spec.get("tcp") or args.tcp
    ns.camera_ip = spec.get("camera_ip") or args.camera_ip
    ns.camera_stream = args.camera_stream or spec.get("camera_stream") or "maincamera"
    ns.align = None
    ns.intrinsics = None
    ns.mission = mission_path
    return ns


def cmd_phase(args) -> int:
    """The whole two-airframe demo on one laptop: recon, CV, executor.

    The laptop is associated with the recon drone's access point, flies the
    survey, computes the mission, then switches its Wi-Fi to the executor
    drone's access point (SSID/BSSID from ``state/drones.json``) and flies the
    same mission.  Both airframes use the same field frame F.
    """
    registry = fleet.load()
    if not registry.get("roles"):
        raise SystemExit(
            "нет реестра бортов: state/drones.json.\n"
            "Опишите оба борта (ssid, bssid, start) — см. docs/15_final_field_3x3.md")
    launch_for_flight(args)
    # One folder for the whole two-airframe session (align + recon).
    _frames(args)
    base_profile = getattr(args, "profile", None)
    recon_spec = fleet.spec("recon")
    exec_spec = fleet.spec("executor")

    mission_path: str | None = None
    for role in ("recon", "executor"):
        spec = recon_spec if role == "recon" else exec_spec
        if args.backend == "pioneer":
            result = wifi_link.ensure(spec)
            if not result.get("ok"):
                print(f"[phase] {role}: {result.get('error')}")
                return 1
        prof_name = (base_profile or spec.get("profile")
                     or ("final_3x3" if args.backend == "pioneer" else None))
        ns = _phase_namespace(args, role, prof_name, mission_path)

        # take-off points in F: the role's own pad from the registry, else
        # the profile defaults (args overrides win)
        prof = get_profile(prof_name) if prof_name else BASE_PROFILE
        defaults = dict(FALLBACK_STARTS)
        defaults.update(getattr(prof, "starts", {}) or {})
        if role == "recon":
            ns.start = tuple(args.start) if args.start else tuple(
                recon_spec.get("start") or defaults["recon"])
            ns.exec_start = tuple(args.exec_start) if args.exec_start else tuple(
                exec_spec.get("start") or defaults["executor"])
        else:
            ns.start = tuple(args.start) if args.start else tuple(
                recon_spec.get("start") or defaults["recon"])
            ns.exec_start = tuple(args.exec_start) if args.exec_start else tuple(
                exec_spec.get("start") or defaults["executor"])

        # alignment for this airframe: reuse the measured file, optionally
        # measure it now if it is missing (the drone must stand on the pad)
        if not _align_path(ns).exists():
            if not getattr(args, "auto_align", False):
                print(f"[phase] {role}: нет привязки {_align_path(ns)}; "
                      "выполните align для этого борта или добавьте --auto-align")
                return 1
            heading = float(spec.get("heading") or 0.0)
            print(f"[phase] {role}: измеряю привязку на точке {ns.exec_start if role == 'executor' else ns.start} "
                  f"курс {heading:+.0f}°")
            align_ns = argparse.Namespace(**vars(ns))
            align_ns.point = list(ns.exec_start if role == "executor" else ns.start)
            align_ns.heading = heading
            if cmd_align(align_ns) != 0:
                return 1

        print(f"[phase] === {role} ({spec.get('label') or '—'}) ===")
        if role == "recon":
            rc = cmd_recon(ns)
            if rc != 0:
                return rc
            latest = MISSIONS_DIR / "latest_valid.json"
            if not latest.exists():
                print("[phase] миссия не построена")
                return 1
            mission_path = str(latest)
            print(f"[phase] разведка готова: {mission_path}")
            if getattr(args, "recon_only", False):
                return 0
        else:
            if mission_path is None:
                mission_path = str(MISSIONS_DIR / "latest_valid.json")
            rc = cmd_mission(ns)
            if rc != 0:
                return rc
            print("[phase] исполнитель отлетал")
    return 0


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
    parser.add_argument("--profile", default=None, choices=sorted(PROFILES),
                        help="профиль поля: base (6x4, симулятор) или "
                             "final_3x3 (печатное поле 3x3)")
    parser.add_argument("--role", default=None, choices=fleet.ROLES,
                        help="роль борта в реестре state/drones.json: свои файлы "
                             "привязки, калибровки и реестра действий")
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
    parser.add_argument("--no-onboard", action="store_true",
                        help="не трогать борт по SSH (поток, сторож, серва)")
    parser.add_argument("--camera-stream", default=None,
                        help="имя RTSP-потока на борту (по умолчанию maincamera)")
    parser.add_argument("--start", nargs=2, type=float, metavar=("X", "Y"),
                        help="точка старта разведки в F")
    parser.add_argument("--exec-start", nargs=2, type=float, metavar=("X", "Y"),
                        help="точка старта исполнителя в F")
    parser.add_argument("--budget", type=float, default=EXEC_LIMIT_SECONDS,
                        help="бюджет миссии, с")
    parser.add_argument("--viz", dest="viz", action="store_true", default=True,
                        help="окно визуализации Ursina запускается параллельно "
                             "полёту (по умолчанию включено)")
    parser.add_argument("--no-viz", dest="viz", action="store_false",
                        help="не запускать окно визуализации")
    parser.add_argument("--viz-port", type=int, default=20560,
                        help="UDP-порт визуализации (по умолчанию 20560)")
    parser.add_argument("--viz-python", default=None,
                        help="Python с установленной ursina (по умолчанию .venv)")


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
    p.add_argument("--watchdog", default="10.42.0.1",
                   help="IP сторожа на борту; пусто — не трогать")
    p.add_argument("--watchdog-port", type=int, default=9999)
    p.add_argument("--no-watchdog", action="store_true",
                   help="разрешить взлёт без сторожа (только стенд)")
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

    p = sub.add_parser("field", help="показать профиль поля (геометрия F)")
    _common(p, flight=False)
    p.set_defaults(func=cmd_field)

    p = sub.add_parser("link", help="показать/переключить Wi-Fi на борт из реестра")
    _common(p, flight=False)
    p.add_argument("--to", default=None, choices=fleet.ROLES,
                   help="переключить Wi-Fi на точку доступа этого борта")
    p.set_defaults(func=cmd_link)

    p = sub.add_parser("phase", help="два борта подряд на одном ноутбуке: "
                                     "разведка → CV → исполнитель")
    _common(p, flight=True)
    p.add_argument("--auto-align", action="store_true",
                   help="измерить привязку, если файла ещё нет (дрон стоит на площадке)")
    p.add_argument("--recon-only", action="store_true",
                   help="остановиться после разведки и CV")
    p.set_defaults(func=cmd_phase)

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
