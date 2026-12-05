#!/usr/bin/env python3
# eval_coco_y11.py -- eval_coco.py for a YOLO11 base, with the YOLO11 split model and the DFL decode of y11_decode.py.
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
import y26_common as yc  # noqa: E402

if __name__ == "__main__":
    if "--mode" in sys.argv and sys.argv[sys.argv.index("--mode") + 1] != "dets":
        import train_qat as tq
        import y11_split
        y11_split.apply(tq, yc)
    else:                                   # dets mode: decode is not used, nothing else to swap
        pass
    import eval_coco
    eval_coco.main()
