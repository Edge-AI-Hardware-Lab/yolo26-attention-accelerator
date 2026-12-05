#!/usr/bin/env python3
# gate_py_ref_zoo.py -- Reference side of the C++ correctness gate for the AMD zoo detectors (yolov5, YOLOX and YOLOv6 families).
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
Run on the Kria as root in the PYNQ venv:  bash harness/run_py.sh kria_session/g13/gate_py_ref_zoo.py ...
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = "/home/ubuntu/yolo26_amd"
for p in (os.path.join(ROOT, "harness"),):
    if p not in sys.path:
        sys.path.insert(0, p)
import y26_common as yc  # noqa: E402
import bench_board as bb  # noqa: E402
import cv2  # noqa: E402


def dets_arr(b, s, c):
    if s.size == 0:
        return np.zeros((0, 6), np.float32)
    return np.concatenate([b.astype(np.float32), s.astype(np.float32)[:, None], c.astype(np.float32)[:, None]], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["yolov5", "yolox", "yolov6"], required=True)
    ap.add_argument("--xmodel", required=True)
    ap.add_argument("--prototxt", required=True)
    ap.add_argument("--rgb", type=int, default=1)
    ap.add_argument("--lb_center", type=int, default=-1)
    ap.add_argument("--images", required=True)
    ap.add_argument("--ann", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--bit", required=True)
    ap.add_argument("--pypath", default="/usr/lib/python3.10/site-packages:/home/ubuntu/DPU-PYNQ/build/lib")
    ap.add_argument("--fclk0_mhz", type=float, default=100.0)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--conf2", type=float, default=0.001)
    ap.add_argument("--max_det", type=int, default=300)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    a = json.load(open(args.ann))
    items = [(int(d["id"]), os.path.join(args.images, d["file_name"])) for d in sorted(a["images"], key=lambda d: d["id"])][:args.n]
    del a
    print("REF opencv %s numpy %s images %d" % (cv2.__version__, np.__version__, len(items)), flush=True)
    sa = argparse.Namespace(pypath=args.pypath, bit=args.bit, fclk0_mhz=args.fclk0_mhz, xmodel=args.xmodel, runner="vart")
    new_runner, fp, _graph, _ov = bb.setup_runtime(sa)
    r = new_runner(0)
    margs = argparse.Namespace(family=args.family, conf=args.conf, iou=-1.0, max_det=args.max_det, rgb=args.rgb, pad=114,
                               lb_center=args.lb_center, multi_label=1, prototxt=args.prototxt, in_round="half_up", late_npz="")
    model = bb.Model(r, margs)
    inp = [np.empty(model.ish, dtype=np.int8)]
    out = [np.empty(s, dtype=np.int8) for s in model.oshs]
    for iid, path in items:
        img = cv2.imdecode(np.frombuffer(open(path, "rb").read(), np.uint8), cv2.IMREAD_COLOR)
        gain, pad = model.pre(img, inp[0])
        r.wait(r.execute_async(inp, out))
        d = {}
        for key, conf in (("dets", args.conf), ("dets2", args.conf2)):
            model.conf = conf
            b, s, c = model.post(out)
            b = yc.unletterbox(b, gain, pad, img.shape[1], img.shape[0])
            d[key] = dets_arr(b, s, c)
        np.savez(os.path.join(args.out, "%d.npz" % iid), bgr=img, inp=inp[0], gain=gain, pad=np.asarray(pad),
                 **{"out%d" % k: o for k, o in enumerate(out)}, **d)
        print("REF image %d %dx%d dets %d dets2 %d" % (iid, img.shape[1], img.shape[0], d["dets"].shape[0], d["dets2"].shape[0]),
              flush=True)
    print("REF_DONE", flush=True)


if __name__ == "__main__":
    main()
