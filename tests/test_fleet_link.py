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


def test_parse_interfaces_reads_localized_russian_state():
    text = (
        "В системе 1 интерфейс:\n"
        "    Имя:                                Беспроводная сеть\n"
        "    Состояние:                     Подключено\n"
        "    SSID                   : mini2-7\n"
        "    AP BSSID               : 88:00:33:77:4a:21\n"
        "    Сигнал:                                     99%\n"
    )
    st = parse_interfaces(text)
    assert st.connected
    assert st.ssid == "mini2-7"
    assert st.bssid == "88:00:33:77:4a:21"
    assert st.signal == "99%"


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


def test_link_identity_is_the_ssid_only():
    """The AP BSSID changes across a Mini 2 reboot; the SSID is stable."""
    from real import link

    status = link.WifiStatus(state="connected", ssid="mini2-7",
                             bssid="88:00:33:77:8a:91")
    assert link._matches(status, "mini2-7")
    assert not link._matches(status, "mini-5")
    assert not link._matches(link.WifiStatus(state="disconnected", ssid="mini2-7"),
                             "mini2-7")


def test_link_monitor_baselines_bssid_per_flight_and_catches_ap_change():
    from real import link

    mon = link.LinkMonitor("mini2-7", bssid="88:00:33:77:dc:92")  # stale registry value
    mon._update(link.WifiStatus(state="connected", ssid="mini2-7",
                                bssid="88:00:33:77:8a:91"))
    assert mon.ok and mon.baseline_bssid == "88:00:33:77:8a:91"
    # same SSID, but the laptop hopped to another access point mid-flight
    mon._update(link.WifiStatus(state="connected", ssid="mini2-7",
                                bssid="88:00:33:77:59:b1"))
    assert not mon.ok and "wifi_ap_changed" in (mon.reason or "")
    # switched to the other drone's network
    mon._update(link.WifiStatus(state="connected", ssid="mini-5",
                                bssid="88:00:33:77:59:b1"))
    assert not mon.ok and "wifi_other_network" in (mon.reason or "")
    # disconnected counts as a lost link
    mon._update(link.WifiStatus(state="disconnected"))
    assert not mon.ok and mon.reason == "wifi_disconnected"
