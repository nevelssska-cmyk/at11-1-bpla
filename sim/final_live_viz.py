"""Live Ursina view of our printed 3x3 m field during a real flight.

Run this window before flying::

    .\\.venv\\Scripts\\python sim\\final_live_viz.py

Then start the real flight in the flight environment with ``--viz``::

    .\\.venv312\\Scripts\\python run_real.py recon --role recon --profile final_3x3 --viz
    .\\.venv312\\Scripts\\python run_real.py mission --role executor --profile final_3x3 --viz

The window listens on UDP 127.0.0.1:20560 and mirrors the real drone pose,
role, LED, phase and the current mission.  It is receive-only: the flight
loop never waits for it.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from panda3d.core import Filename, PNMImage  # noqa: E402
from ursina import (  # noqa: E402
    Entity, Mesh, Sky, Texture, Ursina, Vec3, application, camera, color,
    destroy, time as ursina_time, window,
)

from shared.profile import FINAL_3X3  # noqa: E402
from sim import ui  # noqa: E402
from sim.drone import DroneRig, ROLE_COLORS  # noqa: E402
from sim.field import class_texture_paths, route_number_texture  # noqa: E402

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 20560
LOST_AFTER_S = 2.0


def _wrap_deg(value: float) -> float:
    return (value + 180.0) % 360.0 - 180.0


class FinalLiveVisualizer:
    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT):
        ui.configure_fonts()
        self.ursina = Ursina(
            title="BPLA AT11-2 — наша миссия 3×3 · онлайн",
            size=ui.DESIGN_SIZE,
            borderless=False,
            development_mode=False,
            editor_ui_enabled=False,
            show_ursina_splash=False,
        )
        editor_input = getattr(window, "input_entity", None)
        if editor_input is not None:
            editor_input.input = None
        ui.create_canvas()
        window.color = color.rgb32(128, 176, 222)
        Sky()

        self.field = FINAL_3X3
        self.role = "neutral"
        self.kind: str | None = None
        self.state: dict | None = None
        self.last_packet_at = 0.0
        self.have_telemetry = False
        self.final_seen = False
        self.cur = [0.0, 0.0, 0.0, 0.0]  # x, y, alt, yaw
        self.pose_ready = False
        self.trail_points: list[Vec3] = []
        self.overlay_entities: list[Entity] = []
        self.target_rings: dict[str, Entity] = {}

        self._build_field()
        self.rig = DroneRig()
        self.rig.set_role("neutral")
        self.rig.set_led(False)
        recon_start = self.field.starts.get("recon", (0.475, 1.0))
        self.rig.set_pose(float(recon_start[0]), float(recon_start[1]), 0.04, 0.0)
        self.trail_mesh = Mesh(vertices=[Vec3(0, 0, 0), Vec3(0, 0, 0)],
                               mode="line", thickness=3)
        self.trail = Entity(model=self.trail_mesh, color=color.rgb32(255, 210, 70))
        self._build_ui()
        self._set_camera("oblique")

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((host, int(port)))
        self.sock.setblocking(False)
        try:
            from real.viz_link import LOCK_PATH, _write_lock
            _write_lock(os.getpid(), int(port), LOCK_PATH)
        except Exception:
            pass
        self.host, self.port = host, int(port)

    # ------------------------------------------------------------------ #
    def _build_field(self) -> None:
        f = self.field
        w, h = f.field_w, f.field_h
        Entity(model="plane", scale=(30, 1, 30), position=(w / 2, -0.02, h / 2),
               color=color.rgb32(92, 118, 76))
        Entity(model="quad", color=color.rgb32(166, 154, 132),
               scale=(w, h), position=(w / 2, 0, h / 2),
               rotation_x=90, double_sided=True, name="field")
        for x, z, sx, sz in [
            (w / 2, -0.015, w, 0.03), (w / 2, h + 0.015, w, 0.03),
            (-0.015, h / 2, 0.03, h), (w + 0.015, h / 2, 0.03, h),
        ]:
            Entity(model="cube", color=color.rgb32(232, 232, 232),
                   scale=(sx, 0.01, sz), position=(x, 0.004, z))
        for gx in (1, 2):
            Entity(model="cube", color=color.rgba32(255, 255, 255, 50),
                   scale=(0.01, 0.002, h), position=(gx, 0.003, h / 2))
            Entity(model="cube", color=color.rgba32(255, 255, 255, 50),
                   scale=(w, 0.002, 0.01), position=(w / 2, 0.003, gx))

        # Plots: the old conditional simulator textures at our real sizes.
        textures = {k: Texture(str(p)) for k, p in class_texture_paths().items()}
        for plot in f.plots:
            pid = str(plot["id"])
            klass = str(f.plot_classes.get(pid, "A"))
            Entity(
                model="quad", texture=textures.get(klass, textures["A"]),
                scale=(float(plot.get("outer_w", f.plot_size)),
                       float(plot.get("outer_h", f.plot_size))),
                position=(float(plot["x"]), 0.006, float(plot["y"])),
                rotation_x=90, double_sided=True, name=f"plot_{pid}",
            )

        # Printed fiducial markers O1-O4 / K1-K2: white square 0.12 m, two
        # black cells in opposite corners; figure is 180-degree symmetric.
        msize = float(f.marker_size or 0.12)
        cell = msize * 0.40
        marks = {**f.calib_markers, **f.check_markers}
        for name, (mx, my, _rgb) in marks.items():
            Entity(model="quad", color=color.rgb32(18, 18, 18),
                   scale=(msize + 0.012, msize + 0.012),
                   position=(float(mx), 0.008, float(my)),
                   rotation_x=90, double_sided=True, name=f"marker_{name}")
            Entity(model="quad", color=color.rgb32(248, 248, 246),
                   scale=(msize, msize),
                   position=(float(mx), 0.009, float(my)),
                   rotation_x=90, double_sided=True)
            for dx, dy in ((-(msize - cell) / 2, (msize - cell) / 2),
                           ((msize - cell) / 2, -(msize - cell) / 2)):
                Entity(model="quad", color=color.rgb32(14, 14, 14),
                       scale=(cell, cell),
                       position=(float(mx) + dx, 0.010, float(my) + dy),
                       rotation_x=90, double_sided=True)

        # No-fly zone of our printed field (fill under the plots, outline above).
        verts = [Vec3(float(x), 0.0045, float(y)) for x, y in f.no_fly]
        if len(verts) >= 3:
            tris = [(0, i, i + 1) for i in range(1, len(verts) - 1)]
            Entity(model=Mesh(vertices=verts, triangles=tris, mode="triangle"),
                   color=color.rgba32(210, 50, 50, 70), double_sided=True)
            ring = [Vec3(float(x), 0.011, float(y)) for x, y in f.no_fly]
            ring.append(ring[0])
            Entity(model=Mesh(vertices=ring, mode="line", thickness=3),
                   color=color.rgb32(235, 60, 60))

        # Take-off pads: recon (yellow) and executor (blue).
        for role, (sx, sy) in f.starts.items():
            Entity(model="circle", rotation_x=90, double_sided=True,
                   scale=0.24, position=(float(sx), 0.014, float(sy)),
                   color=color.rgb32(*ROLE_COLORS.get(role, ROLE_COLORS["neutral"])),
                   name=f"start_{role}")

    def _build_ui(self) -> None:
        ui.panel(None, (0.0, 0.455), (1.72, 0.062),
                 tint=color.rgba32(8, 12, 20, 235), name="viz_top")
        ui.label(None, "НАША МИССИЯ · ПОЛЕ 3×3 · ОНЛАЙН",
                 (-0.84, 0.470), scale=0.62, tint=ui.ACCENT)
        self.state_label = ui.label(None, "ОЖИДАНИЕ ТЕЛЕМЕТРИИ",
                                    (0.84, 0.470), origin=(0.5, 0.5),
                                    scale=0.58, tint=ui.MUTED, max_width=0.65)

        ui.panel(None, (0.0, -0.422), (1.72, 0.105),
                 tint=color.rgba32(8, 12, 20, 225), name="viz_bottom")
        self.line1 = ui.label(None, "телеметрия не поступала — запустите полёт с --viz",
                              (-0.84, -0.397), scale=0.52, tint=ui.INK,
                              max_width=1.60)
        self.line2 = ui.label(None, "1 — обзор, 2 — сверху, C — очистить след, Esc — выход",
                              (-0.84, -0.432), scale=0.44, tint=ui.MUTED)

    # ------------------------------------------------------------------ #
    def _set_camera(self, mode: str) -> None:
        if mode == "top":
            camera.position = (1.5, 6.0, 1.5)
            camera.rotation = (90.0, 0.0, 0.0)
            camera.fov = 55.0
            return
        camera.position = (3.4, 4.0, -2.9)
        target = (1.5, 0.10, 1.5)
        dx = target[0] - camera.position[0]
        dy = target[1] - camera.position[1]
        dz = target[2] - camera.position[2]
        yaw = math.degrees(math.atan2(dx, dz))
        pitch = -math.degrees(math.atan2(dy, math.hypot(dx, dz)))
        camera.rotation = (pitch, yaw, 0.0)
        camera.fov = 55.0

    # ------------------------------------------------------------------ #
    def _clear_overlay(self) -> None:
        for entity in self.overlay_entities:
            destroy(entity)
        self.overlay_entities.clear()
        self.target_rings.clear()

    def _apply_start(self, packet: dict) -> None:
        self.kind = packet.get("kind")
        self.role = packet.get("role") or self.kind or "recon"
        self.state = None
        self.pose_ready = False
        self.final_seen = False
        self.have_telemetry = True
        self.last_packet_at = time.monotonic()
        self.trail_points.clear()
        self.trail_mesh.vertices = [Vec3(0, 0, 0), Vec3(0, 0, 0)]
        self.trail_mesh.generate()
        self.rig.set_role(self.role if self.role in ROLE_COLORS else "neutral")
        self.rig.set_led(False)
        self._clear_overlay()
        payload = packet.get("payload") or {}
        try:
            self._draw_payload(payload)
        except Exception:
            pass

    def _add_overlay(self, entity: Entity) -> Entity:
        self.overlay_entities.append(entity)
        return entity

    def _draw_payload(self, payload: dict) -> None:
        starts = payload.get("starts") or {}
        kind = self.kind
        if kind == "recon":
            scan = payload.get("scan") or [list(p) for p in self.field.scan_path]
            pts = [(float(p[0]), float(p[1])) for p in scan]
            if len(pts) >= 2:
                verts = [Vec3(x, 0.030, y) for x, y in pts]
                self._add_overlay(Entity(
                    model=Mesh(vertices=verts, mode="line", thickness=3),
                    color=color.rgba32(90, 220, 255, 210), name="recon_scan"))
            for x, y in pts:
                self._add_overlay(Entity(
                    model="circle", rotation_x=90, double_sided=True,
                    scale=0.085, position=(x, 0.031, y),
                    color=color.rgb32(245, 196, 48)))
            cp = payload.get("calib_point") or list(self.field.calib_point)
            self._add_overlay(Entity(
                model="circle", rotation_x=90, double_sided=True,
                scale=0.13, position=(float(cp[0]), 0.032, float(cp[1])),
                color=color.rgb32(255, 120, 240)))
            return

        # Executor: mission route, numbered badges, targets, rejected plots.
        route = payload.get("route") or []
        pts = []
        for p in route:
            if isinstance(p, dict):
                pts.append((float(p.get("x", 0.0)), float(p.get("y", 0.0))))
            elif isinstance(p, (list, tuple)) and len(p) >= 2:
                pts.append((float(p[0]), float(p[1])))
        if len(pts) >= 2:
            verts = [Vec3(x, 0.034, y) for x, y in pts]
            self._add_overlay(Entity(
                model=Mesh(vertices=verts, mode="line", thickness=5),
                color=color.rgb32(80, 230, 255), name="exec_route"))

        targets = payload.get("targets") or []
        mission = payload.get("mission") or {}
        if not targets and isinstance(mission, dict):
            targets = mission.get("targets") or []
        by_id: dict[str, tuple[float, float, str]] = {}
        for t in targets:
            if not isinstance(t, dict):
                continue
            pt = t.get("point") or {}
            try:
                x, y = float(pt.get("x", t.get("x"))), float(pt.get("y", t.get("y")))
            except (TypeError, ValueError):
                continue
            tid = str(t.get("target_id", "?"))
            by_id[tid] = (x, y, str(t.get("klass", "A")))
        order = payload.get("order") or [str(t.get("target_id")) for t in targets
                                         if isinstance(t, dict)]
        for index, tid in enumerate(order, 1):
            if str(tid) not in by_id:
                continue
            x, y, _klass = by_id[str(tid)]
            ring = self._add_overlay(Entity(
                model="circle", rotation_x=90, double_sided=True,
                scale=0.24, position=(x, 0.036, y),
                color=color.rgba32(80, 230, 255, 220), name=f"target_{tid}"))
            self.target_rings[str(tid)] = ring
            try:
                tex = Texture(str(route_number_texture(index)))
                self._add_overlay(Entity(
                    model="quad", texture=tex, scale=0.25,
                    position=(x, 0.45, y), billboard=True,
                    name=f"badge_{index}"))
            except Exception:
                pass

        rejected = mission.get("rejected") if isinstance(mission, dict) else []
        for item in rejected or []:
            if not isinstance(item, dict):
                continue
            try:
                x, y = float(item["x"]), float(item["y"])
            except (KeyError, TypeError, ValueError):
                continue
            for angle in (45, -45):
                self._add_overlay(Entity(
                    model="cube", scale=(0.38, 0.01, 0.045),
                    position=(x, 0.037, y), rotation_y=angle,
                    color=color.rgb32(255, 70, 210)))

    # ------------------------------------------------------------------ #
    def _apply_state(self, packet: dict) -> None:
        self.state = packet
        self.have_telemetry = True
        self.last_packet_at = time.monotonic()
        if packet.get("final") or packet.get("done"):
            self.final_seen = True
        role = packet.get("role")
        kind = packet.get("kind")
        want_role = role if role in ("recon", "executor") else (
            "executor" if kind == "exec" else "recon")
        if want_role != self.role:
            self.role = want_role
        self.rig.set_role(self.role if self.role in ROLE_COLORS else "neutral")
        if packet.get("led"):
            if packet.get("led_mission"):
                self.rig.set_mission_led(True)
            else:
                self.rig.set_led(True)
        else:
            self.rig.set_mission_led(False)
        try:
            tx = float(packet.get("x", 0.0))
            ty = float(packet.get("y", 0.0))
            alt = float(packet.get("alt", 0.0))
            yaw = float(packet.get("yaw", 0.0))
        except (TypeError, ValueError):
            return
        if not self.pose_ready:
            self.cur = [tx, ty, alt, yaw]
            self.pose_ready = True
        else:
            self.cur[0], self.cur[1], self.cur[2], self.cur[3] = tx, ty, alt, yaw

    def _read_packets(self) -> None:
        for _ in range(64):
            try:
                data, _addr = self.sock.recvfrom(65535)
            except BlockingIOError:
                break
            except OSError:
                break
            try:
                packet = json.loads(data.decode("utf-8"))
            except Exception:
                continue
            if not isinstance(packet, dict):
                continue
            if packet.get("type") == "start":
                self._apply_start(packet)
            elif packet.get("type") == "state":
                self._apply_state(packet)

    # ------------------------------------------------------------------ #
    def update(self) -> None:
        self._read_packets()
        dt = min(float(ursina_time.dt), 0.10)

        x, y, alt, yaw = self.cur
        self.rig.set_pose(x, y, alt, yaw)
        self.rig.spin(dt)
        if self.pose_ready:
            flat = Vec3(x, 0.04, y)
            if not self.trail_points or (flat - self.trail_points[-1]).length() > 0.035:
                self.trail_points.append(flat)
                if len(self.trail_points) > 2500:
                    self.trail_points = self.trail_points[-2000:]
                if len(self.trail_points) >= 2:
                    self.trail_mesh.vertices = list(self.trail_points)
                    self.trail_mesh.generate()

        # Highlight the current executor target.
        if self.state is not None:
            active = self.state.get("current_target")
            for tid, ring in self.target_rings.items():
                try:
                    ring.color = (color.rgb32(255, 70, 70) if tid == active
                                  else color.rgba32(80, 230, 255, 220))
                except Exception:
                    pass

        age = time.monotonic() - self.last_packet_at if self.last_packet_at else 1e9
        self._refresh_ui(age)

    def _refresh_ui(self, age: float) -> None:
        st = self.state
        if st is None:
            if self.have_telemetry and self.kind:
                phase = "ИСПОЛНИТЕЛЬ" if self.kind == "exec" else "РАЗВЕДКА"
                self.state_label.text = f"СТАРТ: {phase} · ожидание позы"
                self.state_label.color = ui.WARN
            else:
                self.state_label.text = "ОЖИДАНИЕ ТЕЛЕМЕТРИИ"
                self.state_label.color = ui.MUTED
            self.line1.text = ("запустите run_real.py recon|mission ... --viz "
                               f"(UDP {self.host}:{self.port})")
            return

        kind = "РАЗВЕДКА" if st.get("kind") == "recon" else "ИСПОЛНИТЕЛЬ"
        if age > LOST_AFTER_S:
            self.state_label.text = "ТЕЛЕМЕТРИЯ ПОТЕРЯНА · ждём пакеты"
            self.state_label.color = ui.BAD
        elif self.final_seen or st.get("done"):
            err = st.get("error") or st.get("abort_reason")
            if err:
                self.state_label.text = f"{kind} · ПРЕРВАНО: {err}"
                self.state_label.color = ui.BAD
            else:
                self.state_label.text = f"{kind} · ЗАВЕРШЕНО"
                self.state_label.color = ui.GOOD
        else:
            phase = st.get("phase") or "—"
            self.state_label.text = f"{kind} · {phase} · t={float(st.get('t', 0.0)):.1f} с"
            self.state_label.color = (ui.WARN if st.get("kind") == "recon" else ui.ACCENT)

        led = "LED: красный (операция)" if st.get("led_mission") else (
            "LED: включён" if st.get("led") else "LED: выключен")
        link = "связь OK" if st.get("link_alive") else "связь потеряна"
        stale = " · ПОЗА УСТАРЕЛА" if st.get("stale") else ""
        extra = ""
        if st.get("kind") == "recon":
            extra = f" · кадры {st.get('frames', 0)}/{st.get('expected_frames', 0)}"
        elif st.get("kind") == "exec":
            extra = (f" · цель {st.get('current_target') or '—'}"
                     f" · подтверждено {st.get('confirmed', 0)}")
        self.line1.text = (
            f"x={float(st.get('x', 0.0)):.3f} y={float(st.get('y', 0.0)):.3f} "
            f"h={float(st.get('alt', 0.0)):.2f} м · {led} · {link}{stale}{extra}"
        )

    def input(self, key: str) -> None:
        if key == "1":
            self._set_camera("oblique")
        elif key == "2":
            self._set_camera("top")
        elif key == "c":
            self.trail_points.clear()
            self.trail_mesh.vertices = [Vec3(0, 0, 0), Vec3(0, 0, 0)]
            self.trail_mesh.generate()
        elif key == "escape":
            application.quit()

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass
        try:
            from real.viz_link import LOCK_PATH, _clear_lock, _read_lock
            lock = _read_lock(LOCK_PATH)
            if lock and int(lock.get("pid", 0)) == os.getpid():
                _clear_lock(LOCK_PATH)
        except Exception:
            pass


# Module-level hooks required by Ursina ------------------------------------ #
APP: FinalLiveVisualizer | None = None


def update() -> None:
    if APP is not None:
        APP.update()


def input(key: str) -> None:  # noqa: A001
    if APP is not None:
        APP.input(key)


def main(argv: list[str] | None = None) -> int:
    global APP
    parser = argparse.ArgumentParser(description="Live Ursina view of our 3x3 field")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--shot", default=None, help="save a screenshot and exit")
    args = parser.parse_args(argv)
    try:
        APP = FinalLiveVisualizer(host=args.host, port=args.port)
    except OSError as exc:
        print(f"[viz] не удалось открыть окно/порт {args.host}:{args.port}: {exc}")
        return 1
    if args.shot:
        for _ in range(8):
            APP.ursina.step()
        path = Path(args.shot)
        path.parent.mkdir(parents=True, exist_ok=True)
        pnm = PNMImage()
        base.win.getScreenshot(pnm)
        pnm.write(Filename.fromOsSpecific(str(path.resolve())))
        print("saved:", path)
        APP.close()
        base.userExit()
        return 0
    print(f"[viz] слушаю UDP {args.host}:{args.port}")
    APP.ursina.run()
    APP.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
