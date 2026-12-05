#!/bin/bash
# detect.sh -- Runs the C++ detector on the Kria (examples 1 to 5): loads the overlay, sets the FPGA clock and starts build/yolo26_detect.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: sudo bash cpp/detect.sh --source <image | folder | video | /dev/video0 | rtsp://...> [--model yolo26s] [--conf 0.25] ...
source "$(dirname "$0")/../common/kv260_env.sh"
need_root "$@"
BIN=$EX/cpp/build/yolo26_detect
[ -x "$BIN" ] || { echo "Build first:  bash $EX/cpp/build.sh"; exit 1; }
case " $* " in *" --help "*|*" -h "*|*" --list_models "*)
  exec "$BIN" --models_file "$EX/common/models.txt" --models_dir "$MODELS_DIR" "$@";; esac
check_files
pynq_env
display_env
exec python3 "$EX/common/launch.py" --bit "$OVERLAY" --fclk0_mhz 100 -- "$BIN" \
     --models_file "$EX/common/models.txt" --models_dir "$MODELS_DIR" --eng_mhz "$ENGINE_MHZ" "$@"
