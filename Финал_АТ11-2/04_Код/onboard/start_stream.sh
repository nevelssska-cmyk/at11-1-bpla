#!/usr/bin/env bash
# Start the RTSP relay that publishes an onboard camera to mediamtx.
#
# Pioneer Mini 2 has no RTSP publisher for its cameras out of the box: mediamtx
# paths only run the shared-memory camera producers (/tmp/maincamera,
# /tmp/optcamera).  The laptop SDK is an RTSP client, so the stream has to be
# bridged: shmsrc -> mpph264enc -> h264parse -> rtspclientsink.
#
# Usage:  onboard/start_stream.sh [main|opt] [bitrate]
# Stop:   pkill -f "[r]tspclientsink location=rtsp://127.0.0.1:8554/"
#
# The shared-memory producer is restarted first: a GStreamer shmsink serves one
# reader at a time, and after the previous reader disconnects the next one gets
# "Error reading control data: -4" until the producer is re-created.
set -u

CAM="${1:-main}"
BPS="${2:-4000000}"

case "$CAM" in
  main) SHM="maincamera"; W=1080; H=720; DEV="/dev/video44" ;;
  opt)  SHM="optcamera";  W=1280; H=800; DEV="/dev/video47" ;;
  *) echo "unknown camera: $CAM (expected main or opt)" >&2; exit 2 ;;
esac

LOCATION="rtsp://127.0.0.1:8554/${SHM}"
LOG="/tmp/at11_relay_${CAM}.log"

# 1. Drop the previous relay (bracket keeps pkill from matching this script).
pkill -f "[r]tspclientsink location=${LOCATION}" 2>/dev/null || true
sleep 0.3

# 2. Re-create the camera producer. mediamtx has runOnInitRestart: yes, so it
#    brings the producer back within a second or two.
OLD_PID="$(pgrep -f "[v]4l2src device=${DEV}" | head -1)"
pkill -f "[v]4l2src device=${DEV}" 2>/dev/null || true
NEW_PID=""
for _ in $(seq 1 40); do
  sleep 0.4
  CAND="$(pgrep -f "[v]4l2src device=${DEV}" | head -1)"
  if [ -n "$CAND" ] && [ "$CAND" != "$OLD_PID" ] && [ -S "/tmp/${SHM}" ]; then
    NEW_PID="$CAND"
    break
  fi
done
if [ -z "$NEW_PID" ]; then
  echo "camera producer ${SHM} did not come back" >&2
  exit 1
fi
sleep 1.5   # let the new producer start streaming into shared memory

# 3. Relay: camera shm -> H.264 -> mediamtx RTSP path.
nohup gst-launch-1.0 \
  shmsrc socket-path="/tmp/${SHM}" do-timestamp=true is-live=true ! \
  video/x-raw,format=NV12,width=${W},height=${H},framerate=30/1 ! \
  queue max-size-buffers=2 leaky=downstream max-size-time=0 max-size-bytes=0 ! \
  mpph264enc profile=100 bps=${BPS} bps-max=$((BPS + BPS / 4)) bps-min=$((BPS - BPS / 4)) rc-mode=0 header-mode=1 ! \
  h264parse ! \
  rtspclientsink location="${LOCATION}" \
  > "${LOG}" 2>&1 < /dev/null &

sleep 3
if pgrep -f "[r]tspclientsink location=${LOCATION}" >/dev/null 2>&1; then
  echo "relay started: ${LOCATION} (log ${LOG})"
  exit 0
fi
echo "relay FAILED to start, see ${LOG}:" >&2
tail -20 "${LOG}" >&2
exit 1
