#!/bin/bash
# run_py.sh -- Runs a Python script as root inside the PYNQ venv with the XRT environment.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: sudo bash run_py.sh <script.py> [args]
source /etc/profile.d/pynq_venv.sh > /dev/null 2>&1
export XILINX_XRT=/usr LD_LIBRARY_PATH=/usr/lib BOARD=KV260
cd /home/ubuntu/yolo26_amd
exec python3 "$@"
