#!/usr/bin/env python3
"""Publish an onboard camera to mediamtx over RTSP.

Pioneer Mini 2 produces its camera frames into shared memory
(``/tmp/maincamera``, ``/tmp/optcamera``) and its ``pioneer_sdk2`` camera
driver is GStreamer-based.  The laptop SDK, however, is an RTSP client and
expects ``rtsp://<drone>:8554/maincamera``.  Nothing publishes that path on
the stock image, so this relay closes the gap:

    shmsrc (/tmp/maincamera) -> mpph264enc -> rtspclientsink (mediamtx path)

Run on the drone (``pioneermini`` user):

    nohup python3 rtsp_relay.py --camera main >/tmp/at11_relay.log 2>&1 &

The script needs PyGObject's GStreamer bindings, which are present on the
Pioneer Mini 2 image (they are what ``pioneer_sdk2.camera_driver.gstreamer``
uses).  It is safe to stop and restart at any time; write a watchdog or a
``systemd --user`` unit around it if the stream must survive reboots.
"""
from __future__ import annotations

import argparse
import signal
import sys

import gi

gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst  # noqa: E402

CAMERAS = {
    "main": ("maincamera", 1080, 720, 30),
    "opt": ("optcamera", 1280, 800, 30),
}
QUEUE = dict(max_size_buffers=2, leaky=2, max_size_time=0, max_size_bytes=0)


def _make(factory: str, name: str | None = None):
    el = Gst.ElementFactory.make(factory, name)
    if el is None:
        raise SystemExit(f"gstreamer element not found: {factory}")
    return el


def build(camera: str, location: str, bitrate: int) -> Gst.Pipeline:
    shm_name, width, height, fps = CAMERAS[camera]
    pipe = Gst.Pipeline.new("at11-relay")

    src = _make("shmsrc")
    src.set_property("socket-path", f"/tmp/{shm_name}")
    src.set_property("do-timestamp", True)
    src.set_property("is-live", True)

    caps = _make("capsfilter")
    caps.set_property(
        "caps",
        Gst.Caps.from_string(
            f"video/x-raw,format=NV12,width={width},height={height},framerate={fps}/1"
        ),
    )

    q1 = _make("queue")
    for key, value in QUEUE.items():
        q1.set_property(key.replace("_", "-"), value)

    enc = _make("mpph264enc")
    enc.set_property("profile", 100)
    enc.set_property("bps", bitrate)
    enc.set_property("bps-max", int(bitrate * 1.25))
    enc.set_property("bps-min", int(bitrate * 0.75))
    enc.set_property("rc-mode", 0)
    enc.set_property("header-mode", 1)

    q2 = _make("queue")
    for key, value in QUEUE.items():
        q2.set_property(key.replace("_", "-"), value)

    parse = _make("h264parse")
    pay = _make("rtph264pay")
    pay.set_property("config-interval", 1)
    pay.set_property("pt", 96)

    sink = _make("rtspclientsink")
    sink.set_property("location", location)

    for el in (src, caps, q1, enc, q2, parse, pay, sink):
        pipe.add(el)
    if not src.link(caps):
        raise SystemExit("cannot link shmsrc -> capsfilter")
    if not caps.link(q1):
        raise SystemExit("cannot link capsfilter -> queue")
    if not q1.link(enc):
        raise SystemExit("cannot link queue -> mpph264enc")
    if not enc.link(q2):
        raise SystemExit("cannot link mpph264enc -> queue")
    if not q2.link(parse):
        raise SystemExit("cannot link queue -> h264parse")
    if not parse.link(pay):
        raise SystemExit("cannot link h264parse -> rtph264pay")

    request = getattr(sink, "request_pad_simple", None) or sink.get_request_pad
    pad = request("sink_0")
    if pad is None:
        raise SystemExit("rtspclientsink has no sink_0 request pad")
    if pay.get_static_pad("src").link(pad) != Gst.PadLinkReturn.OK:
        raise SystemExit("cannot link rtph264pay -> rtspclientsink")
    return pipe


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", default="main", choices=sorted(CAMERAS))
    parser.add_argument("--location", default=None,
                        help="RTSP URL to publish (default rtsp://127.0.0.1:8554/<camera>)")
    parser.add_argument("--bitrate", type=int, default=4_000_000)
    args = parser.parse_args(argv)

    shm_name = CAMERAS[args.camera][0]
    location = args.location or f"rtsp://127.0.0.1:8554/{shm_name}"

    Gst.init(None)
    pipe = build(args.camera, location, args.bitrate)
    loop = GLib.MainLoop()
    bus = pipe.get_bus()
    bus.add_signal_watch()

    def on_message(_bus, message):
        kind = message.type
        if kind == Gst.MessageType.ERROR:
            err, debug = message.parse_error()
            print(f"ERROR: {err.message} ({debug})", flush=True)
            loop.quit()
        elif kind == Gst.MessageType.EOS:
            loop.quit()
        elif kind == Gst.MessageType.WARNING:
            warn, _debug = message.parse_warning()
            print(f"WARN: {warn.message}", flush=True)

    bus.connect("message", on_message)

    def stop(*_args):
        loop.quit()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    pipe.set_state(Gst.State.PLAYING)
    print(f"publishing {shm_name} -> {location}", flush=True)
    try:
        loop.run()
    finally:
        pipe.set_state(Gst.State.NULL)
    return 0


if __name__ == "__main__":
    sys.exit(main())
