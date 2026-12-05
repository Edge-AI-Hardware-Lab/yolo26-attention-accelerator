#!/usr/bin/env python3
# train_qat_l3.py -- train_qat.py for a YOLO26 with more than one PSABlock in its C2PSA (YOLO26l / YOLO26x), using the split model of split3.py.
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
import split3  # noqa: E402

if __name__ == "__main__":
    split3.apply(tq)
    tq.main()
