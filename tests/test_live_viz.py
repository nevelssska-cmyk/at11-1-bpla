"""Tests for the live flight -> Ursina telemetry bridge (no hardware/window)."""
from __future__ import annotations

import json
import os
import socket
from types import SimpleNamespace

from real.viz_link import (
    DEFAULT_VIZ_PORT, LOCK_PATH, VizBridge, build_start, build_state,
    ensure_viz_window, launch_for_flight, open_bridge,
)


def test_build_state_for_recon_and_executor():
    drone = SimpleNamespace(x=0.475, y=1.0, alt=1.25, yaw=0.0, flying=True,
                            stale=False, link_alive=True, led_on=False,
                            led_mission=False, role="recon")
    recon = SimpleNamespace(phase="capture_calib", t=4.2, capture_count=1,
                            expected_captures=10, done=False)
    state = build_state(recon, drone, "recon")
    assert state["type"] == "state" and state["kind"] == "recon"
    assert (state["x"], state["y"], state["alt"]) == (0.475, 1.0, 1.25)
    assert state["frames"] == 1 and state["expected_frames"] == 10
    assert state["led"] is False and state["led_mission"] is False

    drone.role = "executor"
    drone.led_on = drone.led_mission = True
    exec_run = SimpleNamespace(
        phase="led", t=21.5, current_target={"target_id": "T03"},
        actions=[{"status": "confirmed"}, {"status": "blocked"}],
        aborted=False, error=None, done=False,
    )
    state = build_state(exec_run, drone, "exec")
    assert state["kind"] == "exec"
    assert state["current_target"] == "T03"
    assert state["confirmed"] == 1
    assert state["led"] is True and state["led_mission"] is True
    assert state["frames"] == 0 and state["expected_frames"] == 0


def test_start_packet_is_json_serialisable():
    packet = build_start("recon", "recon", "final_3x3",
                         {"starts": {"recon": (0.475, 1.0)},
                          "scan": [(0.62, 0.4)]})
    encoded = json.dumps(packet, ensure_ascii=False)
    assert json.loads(encoded)["payload"]["starts"]["recon"] == [0.475, 1.0]


def test_bridge_sends_udp_and_swallows_missing_receiver():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.settimeout(1.0)
    port = sock.getsockname()[1]
    try:
        bridge = VizBridge(port=port)
        assert bridge.send(build_start("exec", "executor", "final_3x3", {}))
        data, _ = sock.recvfrom(65535)
        assert json.loads(data.decode("utf-8"))["type"] == "start"

        drone = SimpleNamespace(x=1.0, y=1.5, alt=1.2, yaw=0.0, flying=True,
                                stale=False, link_alive=True, led_on=True,
                                led_mission=True, role="executor")
        run = SimpleNamespace(phase="led", t=3.0, done=False)
        assert bridge.state(run, drone, "exec", final=True) is True
        data, _ = sock.recvfrom(65535)
        packet = json.loads(data.decode("utf-8"))
        assert packet["type"] == "state" and packet["final"] is True
        assert packet["led_mission"] is True
        bridge.close()
    finally:
        sock.close()

    # No receiver / closed socket: sending must simply return False.
    bridge = VizBridge(port=DEFAULT_VIZ_PORT + 1)
    bridge.close()
    assert bridge.send({"type": "state"}) is False


def test_open_bridge_requires_viz_flag():
    assert open_bridge(SimpleNamespace(viz=False)) is None
    bridge = open_bridge(SimpleNamespace(viz=True, viz_port=23456))
    assert isinstance(bridge, VizBridge) and bridge.port == 23456
    bridge.close()


def test_auto_launch_spawns_reuses_and_never_raises(tmp_path):
    lock = tmp_path / "lock.json"
    log = tmp_path / "viz.log"
    script = tmp_path / "fake_viz.py"
    script.write_text("print('viz')\n", encoding="utf-8")
    calls = []

    class FakeProc:
        pid = 4242

    def fake_popen(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return FakeProc()

    args = SimpleNamespace(viz=True, viz_port=20560, viz_python=None)
    # Non-existent override falls back to a real Python; fake script link check uses script path.
    res = ensure_viz_window(args, lock_path=lock, log_path=log, script=script,
                            popen=fake_popen)
    assert res["status"] == "started" and res["pid"] == 4242
    assert calls and "--port" in calls[0][0] and "20560" in calls[0][0]
    assert lock.exists()

    # An alive pid (our own) in the lock means the window is reused, not spawned.
    lock.write_text(json.dumps({"pid": os.getpid(), "port": 20599}), encoding="utf-8")
    res = ensure_viz_window(args, lock_path=lock, log_path=log, script=script,
                            popen=fake_popen)
    assert res["status"] == "reused" and res["port"] == 20599
    assert args.viz_port == 20599
    assert len(calls) == 1

    # Broken launch is reported as failed and never raises.
    lock.unlink(missing_ok=True)
    res = ensure_viz_window(args, lock_path=lock, log_path=log, script=script,
                            popen=lambda *a, **k: (_ for _ in ()).throw(OSError("no display")))
    assert res["status"] == "failed"
    assert "no display" in res["error"]

    # --no-viz: nothing is launched at all.
    off = SimpleNamespace(viz=False)
    assert launch_for_flight(off, logger=lambda *a: None) is None


def test_real_drone_tracks_led_state():
    from real.drone import RealDrone
    from shared.frames import LocalFrame

    calls = []

    class Backend:
        name = "fake"

        def connect(self):
            calls.append(("connect",))

        def set_led(self, on):
            calls.append(("led", on))

        def set_mission_led(self, on):
            calls.append(("mission_led", on))

        def stop(self):
            pass

    frame = LocalFrame("L", (0.0, 0.0), 0.0)
    drone = RealDrone(Backend(), frame)
    assert drone.led_on is False and drone.led_mission is False
    drone.set_led(True)
    assert drone.led_on is True and drone.led_mission is False
    drone.set_mission_led(True)
    assert drone.led_on is True and drone.led_mission is True
    drone.set_mission_led(False)
    assert drone.led_on is False and drone.led_mission is False
    assert ("mission_led", True) in calls and ("led", True) in calls
