#!/usr/bin/env python3
# eval_int_attn.py -- COCO val2017 mAP of a stock YOLO26 model with the engine's integer attention patched into Ultralytics' Attention.forward.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
usage: eval_int_attn.py --size n --base <yolo26n.pt> --harness <dir> --coco <root> --train_zip <train2017.zip> --out <dir> [--runs float,int_eb8,...]
"""
import argparse
import json
import os
import runpy
import shutil
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import attn_golden as ag  # noqa: E402
import y26_attn_torch as yt  # noqa: E402

STATE = dict(mode="float", eb=8, rule="mse", cfg=None, counter=0, calls=0)


def patched_forward(self, x):
    B, C, H, W = x.shape
    qkv = self.qkv(x)
    if not hasattr(self, "_y26_idx"):
        self._y26_idx = STATE["counter"]            # forward order: layer 10 first, then layer 22
        STATE["counter"] += 1
    c = STATE["cfg"][self._y26_idx]
    nh, scale = int(self.num_heads), float(self.scale)
    assert nh == c["heads"] and abs(scale - c["scale"]) < 1e-12
    STATE["calls"] += 1
    mode = STATE["mode"]
    if mode == "float":
        o, v = yt.float_core(qkv, nh, scale)
    else:
        rule = STATE["rule"]
        fq, fo, fv = c["fq_" + rule], c["fo_" + rule], c["fv_" + rule]
        qi = yt.quant_t(qkv, fq)
        if mode == "int8io":
            of, vf = yt.float_core(qi.double() * 2.0 ** -fq, nh, scale)
            o = (yt.quant_t(of, fo).double() * 2.0 ** -fo).to(qkv.dtype)
            v = (yt.quant_t(vf, fv).double() * 2.0 ** -fv).to(qkv.dtype)
        else:
            kmul, ksh = ag.kmul_ksh(scale, fq)
            oi, wi = yt.int_core(qi, nh, kmul, ksh, fo - fq, fv - fq, STATE["eb"])
            o = (oi.double() * 2.0 ** -fo).to(qkv.dtype)
            v = (wi.double() * 2.0 ** -fv).to(qkv.dtype)
    y = o.reshape(B, C, H, W) + self.pe(v.reshape(B, C, H, W))
    return self.proj(y)


RUNS = {"float": ("float", 8, "mse"), "int8io": ("int8io", 8, "mse"), "int_eb8": ("int", 8, "mse"),
        "int_eb10": ("int", 10, "mse"), "int_eb10_nc": ("int", 10, "noclip"), "int_eb8_nc": ("int", 8, "noclip")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--harness", required=True, help="folder with eval_coco.py and y26_common.py")
    ap.add_argument("--coco", required=True)
    ap.add_argument("--train_zip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scratch", default="", help="folder for the large detections JSON (deleted by the job)")
    ap.add_argument("--runs", default="float,int8io,int_eb8,int_eb10,int_eb10_nc")
    ap.add_argument("--n_calib", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    scratch = args.scratch or args.out
    os.makedirs(scratch, exist_ok=True)
    sys.path.insert(0, args.harness)
    import y26_common as yc
    import ultralytics
    from ultralytics import YOLO
    import ultralytics.nn.modules.block as blk

    yt.check_against_golden()
    # ---- static fix_points from train2017 images, unpatched float model
    t0 = time.time()
    net = YOLO(args.base).model.float().eval()
    calib = yt.zip_blobs(args.train_zip, args.n_calib)
    cfg = yt.calibrate(net, [yt.to_batch(yc, calib[i:i + 16]) for i in range(0, len(calib), 16)])
    del net
    STATE["cfg"] = cfg
    for c in cfg:
        print("CALIB block=%d heads=%d tokens=%d absmax qkv=%.3f o=%.3f v=%.3f | mse fq=%d fo=%d fv=%d | noclip fq=%d fo=%d fv=%d" %
              (c["index"], c["heads"], c["tokens"], c["qkv_absmax"], c["o_absmax"], c["v_absmax"],
               c["fq_mse"], c["fo_mse"], c["fv_mse"], c["fq_noclip"], c["fo_noclip"], c["fv_noclip"]), flush=True)
    print("CALIB_DONE images=%d seconds=%.0f" % (len(calib), time.time() - t0), flush=True)

    blk.Attention.forward = patched_forward
    results = {}
    for run in args.runs.split(","):
        mode, eb, rule = RUNS[run]
        STATE.update(mode=mode, eb=eb, rule=rule, counter=0, calls=0)
        out_json = os.path.join(scratch, "dets_%s_%s.json" % (args.size, run))
        argv = ["eval_coco.py", "--mode", "pt", "--stock", "--base", args.base,
                "--imgs", os.path.join(args.coco, "images", "val2017"),
                "--ann", os.path.join(args.coco, "annotations", "instances_val2017.json"),
                "--out_json", out_json, "--device", "cpu", "--batch", str(args.batch)]
        if args.limit:
            argv += ["--limit", str(args.limit)]
        old = sys.argv
        sys.argv = argv
        t1 = time.time()
        try:
            runpy.run_path(os.path.join(args.harness, "eval_coco.py"), run_name="__main__")
        finally:
            sys.argv = old
        meta = json.load(open(out_json + ".meta.json"))
        assert STATE["counter"] == len(cfg), "expected %d attention blocks, the model called %d" % (len(cfg), STATE["counter"])
        results[run] = dict(mode=mode, eb=eb, rule=rule, seconds=round(time.time() - t1, 1), attention_calls=STATE["calls"],
                            stats=meta["stats"], n_images=meta.get("n_images"))
        print("MAP_RESULT size=%s run=%s mAP50-95=%.2f mAP50=%.2f AP75=%.2f seconds=%.0f" %
              (args.size, run, meta["stats"]["AP"], meta["stats"]["AP50"], meta["stats"]["AP75"], time.time() - t1), flush=True)
        for ext in ("", ".ids.json"):
            try:
                os.remove(out_json + ext)
            except OSError:
                pass
        shutil.copyfile(out_json + ".meta.json", os.path.join(args.out, "meta_%s_%s.json" % (args.size, run)))   # scratch and /dpc are different devices
        os.remove(out_json + ".meta.json")
    summary = dict(size=args.size, base=args.base, ultralytics=ultralytics.__version__, torch=torch.__version__,
                   threads=torch.get_num_threads(), calib=cfg, runs=results, limit=args.limit)
    if "float" in results:
        for run, r in results.items():
            r["delta_mAP50_95_vs_float"] = round(r["stats"]["AP"] - results["float"]["stats"]["AP"], 3)
    with open(os.path.join(args.out, "map_summary_%s.json" % args.size), "w") as f:
        json.dump(summary, f, indent=1)
    print("MAP_SUMMARY " + json.dumps({k: (v["stats"]["AP"], v.get("delta_mAP50_95_vs_float")) for k, v in results.items()}))
    print("MAP_DONE")


if __name__ == "__main__":
    main()
