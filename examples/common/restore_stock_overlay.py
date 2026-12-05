#!/usr/bin/env python3
# restore_stock_overlay.py -- Loads AMD's stock DPU-PYNQ overlay back on the FPGA, the state the board boots in.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
Run through:  sudo bash common/restore_stock_overlay.sh
"""
import sys

sys.path.insert(0, "/usr/lib/python3.10/site-packages")
sys.path.insert(0, "/home/ubuntu/DPU-PYNQ/build/lib")

bit = sys.argv[1] if len(sys.argv) > 1 else "/home/ubuntu/DPU-PYNQ/build/lib/pynq_dpu/dpu.bit"
import pynq  # noqa: E402
from pynq_dpu import DpuOverlay  # noqa: E402

DpuOverlay(bit)
print("RESTORED stock overlay %s (fclk0 %.3f MHz, as PYNQ sets it)" % (bit, float(pynq.Clocks.fclk0_mhz)), flush=True)
