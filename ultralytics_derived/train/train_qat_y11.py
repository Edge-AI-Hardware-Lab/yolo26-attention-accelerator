#!/usr/bin/env python3
# train_qat_y11.py -- train_qat.py for a YOLO11 base, using the YOLO11 split model of y11_split.py.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
usage: same arguments as train_qat.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import train_qat as tq  # noqa: E402
import y11_split  # noqa: E402
HARN = os.path.abspath(os.path.join(HERE, "..", "harness"))
if HARN not in sys.path:
    sys.path.insert(0, HARN)
import y26_common as yc  # noqa: E402

if __name__ == "__main__":
    y11_split.apply(tq, yc)   # also patch the decoder; otherwise the in-QAT eval uses the YOLO26 decode and fails in split_levels
    tq.main()
