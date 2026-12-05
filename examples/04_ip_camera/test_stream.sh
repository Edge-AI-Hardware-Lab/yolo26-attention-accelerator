#!/bin/bash
# test_stream.sh -- Serves a video file in a loop as an HTTP MJPEG stream on the Kria, a stand-in IP camera for example 4.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: bash 04_ip_camera/test_stream.sh http <video.mp4>
MODE=${1:?http}; V=${2:?video file}
[ -f "$V" ] || { echo "no such file $V"; exit 1; }
case "$MODE" in
  http)
    echo "serving $V at http://127.0.0.1:8090/camera.mjpg (Ctrl+C to stop)"
    exec /usr/bin/ffmpeg -hide_banner -loglevel error -re -stream_loop -1 -i "$V" -an -c:v mjpeg -q:v 5 \
         -f mpjpeg -listen 1 http://0.0.0.0:8090/camera.mjpg ;;
  *) echo "usage: bash $0 http <video.mp4>"; exit 2 ;;
esac
