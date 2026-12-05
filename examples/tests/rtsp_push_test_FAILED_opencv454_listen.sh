#!/bin/bash
# rtsp_push_test_FAILED_opencv454_listen.sh -- Failed attempt, kept for reference: RTSP check of example 4 with the detector listening for a pushed stream, which OpenCV 4.5.4 does not support.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
source "$(dirname "$0")/../common/kv260_env.sh"
need_root "$@"
O=${O:-$EX/tests/out_$(date +%Y%m%d)}; mkdir -p $O/logs
pynq_env
env OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_flags;listen" bash $EX/cpp/detect.sh --source rtsp://127.0.0.1:8554/live --model yolo26s \
    --threads 4 --seconds 12 --reconnect 0 --show 0 > $O/logs/ex4_rtsp_cpp.log 2>&1 &
D=$!
sleep 4
bash $EX/04_ip_camera/test_stream.sh rtsp-push $EX/tests/test_clip.mp4 > $O/logs/ex4_rtsp_pusher.log 2>&1 &
wait $D; rc=$?
pkill -f "ffmpeg.*8554" 2>/dev/null
grep "^INPUT\|^SUMMARY\|^ENGINE_END\|^FATAL\|^stopped" $O/logs/ex4_rtsp_cpp.log
[ $rc = 0 ] && echo "RTSP_PUSH_TEST_PASS" || echo "RTSP_PUSH_TEST_FAIL rc $rc"
python3 $EX/common/restore_stock_overlay.py $STOCK_OVERLAY | tail -1
