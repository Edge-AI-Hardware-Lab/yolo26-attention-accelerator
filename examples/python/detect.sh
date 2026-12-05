#!/bin/bash
# detect.sh -- Runs the Python (PYNQ) detector on the Kria (examples 1 to 5).
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: sudo bash python/detect.sh --source <image | folder | video | /dev/video0 | rtsp://...> [--model yolo26s] [--conf 0.25] ...
source "$(dirname "$0")/../common/kv260_env.sh"
need_root "$@"
check_files
pynq_env
display_env
exec python3 "$EX/python/yolo26_detect.py" --models_file "$EX/common/models.txt" --models_dir "$MODELS_DIR" \
     --bit "$OVERLAY" --eng_mhz "$ENGINE_MHZ" "$@"
