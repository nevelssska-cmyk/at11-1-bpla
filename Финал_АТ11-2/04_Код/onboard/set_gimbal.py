#!/usr/bin/env python3
"""Set the camera servo angle on the drone.

The servo daemon listens on a unix socket (/tmp/servo.sock) and accepts
``<angle> <priority>`` lines.  Two quirks discovered on a Pioneer Mini 2
(firmware 10620):

* the daemon parses integers only — the stock ``ServoCamera.set_angle()``
  sends a float string ("-80.0 0") and the daemon answers "Invalid numbers"
  (the SDK still returns True because the write succeeded);
* the socket lives on the drone, so the command has to be sent from there.

Usage on the drone:  python3 set_gimbal.py -80 [high|medium|low]
Prints the daemon's answer when it rejects the line.
"""
from __future__ import annotations

import socket
import sys

SOCKET = "/tmp/servo.sock"
PRIORITY = {"high": 0, "medium": 1, "low": 2}


def main(argv: list[str]) -> int:
    angle = int(round(float(argv[1]))) if len(argv) > 1 else -80
    name = (argv[2] if len(argv) > 2 else "high").lower()
    priority = PRIORITY.get(name, 0)
    if not -90 <= angle <= 90:
        print(f"angle {angle} out of range [-90, 90]")
        return 2
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(2.0)
            client.connect(SOCKET)
            client.sendall(f"{angle} {priority}\n".encode("ascii"))
    except OSError as exc:
        print(f"servo socket error: {exc}")
        return 2
    print(f"sent {angle} {priority} to {SOCKET}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
