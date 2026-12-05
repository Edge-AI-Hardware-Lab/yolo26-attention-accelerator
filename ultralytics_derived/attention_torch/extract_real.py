#!/usr/bin/env python3
# extract_real.py -- Captures real qkv tensors and static fix points of the YOLO26 attention blocks for the golden vectors.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
usage: extract_real.py --sizes n,s,m --weights_dir <dir> --coco_zips <dir> --harness <dir of y26_common.py> --out <dir>
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import y26_attn_torch as yt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="n,s,m")
    ap.add_argument("--weights_dir", required=True)
    ap.add_argument("--coco_zips", required=True)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_calib", type=int, default=64)
    ap.add_argument("--n_vec", type=int, default=4)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()
    torch.set_num_threads(1)
    sys.path.insert(0, args.harness)
    import y26_common as yc
    import ultralytics
    from ultralytics import YOLO
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    calib = yt.zip_blobs(os.path.join(args.coco_zips, "train2017.zip"), args.n_calib)
    vec = yt.zip_blobs(os.path.join(args.coco_zips, "val2017.zip"), args.n_vec)
    print("IMAGES calib=%d (train2017) vec=%d (val2017) read in %.0fs ultralytics=%s torch=%s" %
          (len(calib), len(vec), time.time() - t0, ultralytics.__version__, torch.__version__), flush=True)
    cal_batches = [yt.to_batch(yc, calib[i:i + 8], args.imgsz) for i in range(0, len(calib), 8)]
    xv = yt.to_batch(yc, vec, args.imgsz)
    for size in args.sizes.split(","):
        pt = os.path.join(args.weights_dir, "yolo26%s.pt" % size)
        net = YOLO(pt).model.float().eval()
        mods = yt.attention_modules(net)
        cfg = yt.calibrate(net, cal_batches)
        store = [[] for _ in mods]
        hooks = [m.qkv.register_forward_hook(lambda mod, inp, out, i=i: store[i].append(out.detach().float().cpu()))
                 for i, m in enumerate(mods)]
        with torch.no_grad():
            net(xv)
        for h in hooks:
            h.remove()
        arrays = {}
        for i, c in enumerate(cfg):
            qkv = store[i][0]                                      # [K, C, H, W]
            K, C, H, W = qkv.shape
            arrays["qkv_b%d" % i] = qkv.permute(0, 2, 3, 1).reshape(K, H * W, C).numpy().astype(np.float32)
            print("ATTN yolo26%s block=%d heads=%d key_dim=%d head_dim=%d tokens=%d (%dx%d) qkv_channels=%d scale=%.6f "
                  "absmax qkv=%.3f o=%.3f v=%.3f | mse fq=%d fo=%d fv=%d | noclip fq=%d fo=%d fv=%d" %
                  (size, i, c["heads"], c["key_dim"], c["head_dim"], c["tokens"], H, W, C, c["scale"],
                   c["qkv_absmax"], c["o_absmax"], c["v_absmax"], c["fq_mse"], c["fo_mse"], c["fv_mse"],
                   c["fq_noclip"], c["fo_noclip"], c["fv_noclip"]), flush=True)
        meta = dict(size=size, weights=pt, imgsz=args.imgsz, blocks=cfg,
                    calib_images=[nm for nm, _ in calib], vec_images=[nm for nm, _ in vec],
                    ultralytics=ultralytics.__version__, torch=torch.__version__)
        out = os.path.join(args.out, "real_%s.npz" % size)
        np.savez_compressed(out, meta=np.array(json.dumps(meta)), **arrays)
        print("REAL_WRITTEN %s blocks=%d seconds=%.0f" % (out, len(cfg), time.time() - t0), flush=True)
    print("EXTRACT_DONE")


if __name__ == "__main__":
    main()
