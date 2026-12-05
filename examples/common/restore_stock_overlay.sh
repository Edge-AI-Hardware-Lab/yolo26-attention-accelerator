#!/bin/bash
# restore_stock_overlay.sh -- Loads AMD's stock DPU-PYNQ overlay back on the FPGA.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: sudo bash common/restore_stock_overlay.sh
source "$(dirname "$0")/kv260_env.sh"
need_root
pynq_env
exec python3 "$EX/common/restore_stock_overlay.py" "$STOCK_OVERLAY"
