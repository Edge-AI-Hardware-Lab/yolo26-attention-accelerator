#!/usr/bin/env python3
# gate_py_ref.py -- Reference side of the C++ correctness gate: the Python pipeline on the first val2017 images with every tensor and the detections saved per image.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
Run on the Kria as root in the PYNQ venv:  bash harness/run_py.sh cpp/gate_py_ref.py --family ... --out <dir>
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (os.path.join(ROOT, "harness"), os.path.join(ROOT, "e2e")):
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
    ap.add_argument("--family", choices=["y26", "yolov5"], required=True)
    ap.add_argument("--xmodel", default="")
    ap.add_argument("--prototxt", default="")
    ap.add_argument("--segA", default="")
    ap.add_argument("--segB", default="")
    ap.add_argument("--segC", default="")
    ap.add_argument("--images", required=True)
    ap.add_argument("--ann", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--bit", required=True)
    ap.add_argument("--pypath", default="/usr/lib/python3.10/site-packages:/home/ubuntu/DPU-PYNQ/build/lib")
    ap.add_argument("--fclk0_mhz", type=float, default=100.0)
    ap.add_argument("--eng_mhz", type=float, default=150.0)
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

    if args.family == "yolov5":
        sa = argparse.Namespace(pypath=args.pypath, bit=args.bit, fclk0_mhz=args.fclk0_mhz, xmodel=args.xmodel, runner="vart")
        new_runner, fp, _graph, _ov = bb.setup_runtime(sa)
        r = new_runner(0)
        margs = argparse.Namespace(family="yolov5", conf=args.conf, iou=-1.0, max_det=args.max_det, rgb=1, pad=114,
                                   lb_center=-1, multi_label=1, prototxt=args.prototxt, in_round="half_up", late_npz="")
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
        return

    import bench_e2e as be
    bs = be.bs
    for p in args.pypath.split(":"):
        if p and p not in sys.path:
            sys.path.insert(0, p)
    import pynq
    import xir
    import vart
    from pynq_dpu import DpuOverlay
    ov = DpuOverlay(args.bit)
    fclk0 = bb.set_pl_clock(args.fclk0_mhz)
    import time
    time.sleep(0.5)
    if abs(fclk0 - args.fclk0_mhz) > 0.5:
        raise SystemExit("fclk0 reads %.3f" % fclk0)
    os.environ["XLNX_VART_FIRMWARE"] = os.path.splitext(args.bit)[0] + ".xclbin"
    eng_mhz = args.eng_mhz * fclk0 / 100.0
    segs = [bs.Seg(p, xir) for p in (args.segA, args.segB, args.segC)]
    first = [vart.Runner.create_runner(s.sg, "run") for s in segs]
    for s, r, nm in zip(segs, first, "ABC"):
        s.bind(r)
        s.describe("Seg" + nm)
    margs = argparse.Namespace(family="y26", conf=args.conf, iou=-1.0, max_det=args.max_det, rgb=1, pad=114,
                               lb_center=-1, multi_label=1, prototxt="", in_round="half_up", late_npz="")
    model = bb.Model(first[0], margs)
    bs.requant_selfcheck()
    cfgs = [bs.attn_cfg(segs[0].out_shapes[segs[0].qkv[0]][3]), bs.attn_cfg(segs[1].out_shapes[segs[1].qkv[0]][3])]
    eng = be.Engine(eng_mhz, wait="sleep")
    pargs = argparse.Namespace(zero_copy=1, overlap=1, buf_cacheable=1, conf=args.conf, max_det=args.max_det)
    P = be.Pipe(segs, first, model, pargs, cfgs, eng, "engine")
    P.describe("thread0")
    for b in P.blk:
        eng.configure_checked(b["job"])
    bad = 0
    for iid, path in items:
        img = cv2.imdecode(np.frombuffer(open(path, "rb").read(), np.uint8), cv2.IMREAD_COLOR)
        b, s, c = P.frame(img, be.new_t())
        d = {"dets": dets_arr(b, s, c)}
        _, gain, pad = yc.letterbox(img, model.size, model.pad, center=model.center)
        lv = yc.split_levels(P.head_t, P.head_s, imgsz=model.size, nc=80)
        b2, s2, c2 = yc.decode_e2e(lv, conf=args.conf2, max_det=args.max_det, nc=80)
        d["dets2"] = dets_arr(yc.unletterbox(b2, gain, pad, img.shape[1], img.shape[0]), s2, c2)
        t = {}
        for k in (0, 1):
            q, o, v = P.tensors(k)
            nb, do, dv, ok = P.golden_check(k)
            bad += do + dv + (0 if ok else 1)
            t.update({"qkv%d" % (k + 1): q, "o%d" % (k + 1): o, "v%d" % (k + 1): v, "chk%d" % (k + 1): np.uint32(P.chk[k])})
        np.savez(os.path.join(args.out, "%d.npz" % iid), bgr=img, inp=np.array(P.iA[0]), gain=gain, pad=np.asarray(pad),
                 **{"head%d" % k: np.array(h) for k, h in enumerate(P.head_t)}, **t, **d)
        print("REF image %d %dx%d dets %d dets2 %d chk 0x%08x 0x%08x python golden differences so far %d" %
              (iid, img.shape[1], img.shape[0], d["dets"].shape[0], d["dets2"].shape[0], P.chk[0], P.chk[1], bad), flush=True)
    print("REF_ENGINE_VS_PYTHON_GOLDEN %s (%d engine runs)" % ("BIT_EXACT" if bad == 0 else "DIFFERENT", 2 * len(items)), flush=True)
    print("REF_DONE", flush=True)


if __name__ == "__main__":
    main()
