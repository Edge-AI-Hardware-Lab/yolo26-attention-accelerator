#!/usr/bin/env python3
# eval_coco_l3.py -- eval_coco.py for a YOLO26 with more than one PSABlock in its C2PSA (YOLO26l / YOLO26x), using the split model of split3.py.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
usage: same arguments as eval_coco.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.abspath(os.path.join(HERE, "..", "train"))
for p in (HERE, TRAIN):
    if p not in sys.path:
        sys.path.insert(0, p)

if __name__ == "__main__":
    if "--mode" in sys.argv and sys.argv[sys.argv.index("--mode") + 1] == "quant":
        import train_qat as tq
        import split3
        split3.apply(tq)
    import eval_coco
    eval_coco.main()
