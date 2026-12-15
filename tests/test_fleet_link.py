"""Tests for the two-airframe registry and the Wi-Fi link helpers."""
from __future__ import annotations

import json

from real import fleet
from real.link import WifiStatus, parse_interfaces, tcp_open


NETSH_RU = """\
There is 1 interface on the system:

    Name                   : Беспроводная сеть
    Description            : Realtek 8821CE Wireless LAN 802.11ac PCI-E NIC
    State                  : connected
    SSID                   : mini2-7
    AP BSSID               : 88:00:33:77:dc:92
    Band                   : 5 GHz
    Channel                : 36
    Signal                 : 100%
"""

NETSH_EN_DISCONNECTED = """\
    Name                   : Wi-Fi
    State                  : disconnected
"""


def test_parse_interfaces_reads_the_russian_netsh_output():
    st = parse_interfaces(NETSH_RU)
    assert st.connected
    assert st.ssid == "mini2-7"
    assert st.bssid == "88:00:33:77:dc:92"
    assert st.signal == "100%"


def test_parse_interfaces_handles_disconnected_adapter():
    st = parse_interfaces(NETSH_EN_DISCONNECTED)
    assert not st.connected
    assert st.ssid == ""
    assert isinstance(st, WifiStatus)


def test_registry_merges_role_defaults_and_artefact_names(tmp_path):
    path = tmp_path / "drones.json"
    path.write_text(json.dumps({"roles": {
        "recon": {"label": "A", "ssid": "mini2-7", "start": [0.475, 1.275]},
        "executor": {"label": "B", "ssid": "mini2-x"},
    }}), encoding="utf-8")
    recon = fleet.spec("recon", path)
    assert recon["label"] == "A" and recon["ssid"] == "mini2-7"
    assert recon["tcp"] == "10.42.0.1:20556"          # default
    assert recon["role"] == "recon"
    assert fleet.spec("executor", path)["label"] == "B"
    assert fleet.has("recon", path) and not fleet.has("nobody", path)

    assert fleet.align_path("recon").name == "real_align_recon.json"
    assert fleet.align_path("executor").name == "real_align_executor.json"
    assert fleet.align_path(None).name == "real_align.json"
    assert fleet.intrinsics_path("recon").name == "camera_intrinsics_recon.json"
    assert fleet.action_registry_path("executor").name == "action_registry_executor.json"
    assert fleet.preflight_path("recon", "pioneer").name == "preflight_recon_pioneer.json"


def test_registry_template_is_created_and_is_usable(tmp_path):
    path = fleet.write_template(tmp_path / "drones.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert set(data["roles"]) == {"recon", "executor"}
    assert fleet.spec("recon", path)["watchdog"] == "10.42.0.1"


def test_tcp_open_is_false_for_a_closed_port():
    assert tcp_open("127.0.0.1", 1, timeout=0.2) is False
