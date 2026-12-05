#!/usr/bin/env python3
# eval_coco.py -- COCO val2017 accuracy through one path (letterbox, NMS-free decode, pycocotools) for a float model, its vai_q_pytorch quantized model or a board detections JSON.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
usage: eval_coco.py --mode pt|quant|dets ...   (python3 eval_coco.py --help lists the options)
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import y26_common as yc  # noqa: E402


def _md5(path):
    if not path or not os.path.isfile(path):
        return ""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def load_image_list(ann, imgs_dir, limit=0):
    with open(ann) as f:
        a = json.load(f)
    imgs = sorted(a["images"], key=lambda d: d["id"])
    if limit:
        imgs = imgs[:limit]
    return [(int(d["id"]), os.path.join(imgs_dir, d["file_name"])) for d in imgs]


def rect_plan(ann, imgs_dir, limit, batch, imgsz, stride=32, pad=0.5):
    """Ultralytics 8.4.0 rectangular val batches (data/base.py set_rectangle): images sorted by
    aspect ratio h/w, cut into batches, every batch padded to its own minimum rectangle
    ceil(shape * imgsz / stride + pad) * stride. Returns [(items, (H, W))]. Harness proof only."""
    with open(ann) as f:
        a = json.load(f)
    imgs = sorted(a["images"], key=lambda d: d["id"])
    if limit:
        imgs = imgs[:limit]
    items = [(int(d["id"]), os.path.join(imgs_dir, d["file_name"])) for d in imgs]
    ar = np.array([d["height"] for d in imgs], dtype=np.float64) / np.array([d["width"] for d in imgs], dtype=np.float64)
    irect = ar.argsort()
    ar = ar[irect]
    plan = []
    for s in range(0, len(items), batch):
        ari = ar[s:s + batch]
        mini, maxi = ari.min(), ari.max()
        shp = [1.0, 1.0]
        if maxi < 1:
            shp = [maxi, 1.0]
        elif mini > 1:
            shp = [1.0, 1.0 / mini]
        hw = np.ceil(np.array(shp) * imgsz / stride + pad).astype(int) * stride
        plan.append(([items[i] for i in irect[s:s + batch]], (int(hw[0]), int(hw[1]))))
    return plan


def cat_ids_of(ann, nc):
    """Category id of class index 0, 1, ... for a dataset that is not COCO (Pascal VOC and
    KITTI): the sorted category ids of the ground-truth JSON (y26_ds_build.py writes them as 1..nc).
    nc 0 or 80 = COCO: returns None, and y26_common.to_coco uses its 80 -> 91 table as before."""
    if not nc or int(nc) == 80:
        return None
    with open(ann) as f:
        cats = sorted(int(c["id"]) for c in json.load(f)["categories"])
    assert len(cats) == int(nc), "--nc %d but %s has %d categories" % (int(nc), ann, len(cats))
    return cats


def ultra_eval(ann, dets_json, img_ids=None, cat_ids=None):
    """mAP by the Ultralytics rule, on the SAME detections JSON and ground truth as y26_common.coco_eval.
    It is the rule of ultralytics 8.4.0 `yolo val` (DetectionValidator._process_batch + BaseValidator.
    match_predictions: greedy one-to-one matching per IoU threshold, then metrics.ap_per_class, 101-point
    interpolation, mean over the classes that have ground truth). Papers that train and score with Ultralytics
    (Karki et al., arXiv 2607.13106) report this number; pycocotools reads a little differently on the same
    detections, so both are printed. Crowd annotations are left out (Ultralytics labels have none).
    Returns a dict (fractions 0..1)."""
    import torch
    from ultralytics.utils.metrics import ap_per_class, box_iou
    with open(ann) as f:
        a = json.load(f)
    with open(dets_json) as f:
        dets = json.load(f)
    c_of = {int(c): i for i, c in enumerate(yc.COCO80_TO_91 if cat_ids is None else cat_ids)}
    ids = sorted(int(i) for i in img_ids) if img_ids is not None else sorted(int(d["id"]) for d in a["images"])
    gt, dt = {i: [] for i in ids}, {i: [] for i in ids}
    for an in a["annotations"]:
        i = int(an["image_id"])
        if i in gt and not an.get("iscrowd", 0) and int(an["category_id"]) in c_of:
            x, y, w, h = an["bbox"]
            gt[i].append((c_of[int(an["category_id"])], x, y, x + w, y + h))
    for d in dets:
        i = int(d["image_id"])
        if i in dt:
            x, y, w, h = d["bbox"]
            dt[i].append((x, y, x + w, y + h, d["score"], c_of[int(d["category_id"])]))
    iouv = torch.linspace(0.5, 0.95, 10).tolist()            # the validator's thresholds (float32 values)
    tp, conf, pcls, tcls = [], [], [], []
    for i in ids:
        g = np.asarray(gt[i], np.float32).reshape(-1, 5)
        p = np.asarray(dt[i], np.float32).reshape(-1, 6)
        tcls.append(g[:, 0])
        if p.shape[0] == 0:
            continue
        correct = np.zeros((p.shape[0], len(iouv)), dtype=bool)
        if g.shape[0]:
            iou = box_iou(torch.from_numpy(g[:, 1:5].copy()), torch.from_numpy(p[:, :4].copy())).numpy()
            iou = iou * (g[:, 0:1] == p[None, :, 5])         # rows = labels, columns = detections; other classes -> 0
            for k, thr in enumerate(iouv):
                m = np.array(np.nonzero(iou >= thr)).T
                if m.shape[0]:
                    if m.shape[0] > 1:
                        m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
                        m = m[np.unique(m[:, 1], return_index=True)[1]]
                        m = m[np.unique(m[:, 0], return_index=True)[1]]
                    correct[m[:, 1].astype(int), k] = True
        tp.append(correct)
        conf.append(p[:, 4])
        pcls.append(p[:, 5])
    n_gt = int(sum(t.shape[0] for t in tcls))
    if not tp or n_gt == 0:
        return {"mAP50-95": 0.0, "mAP50": 0.0, "mAP75": 0.0, "P": 0.0, "R": 0.0, "classes_with_gt": 0,
                "images": len(ids), "labels": n_gt, "detections": 0, "per_class_AP": {}}
    res = ap_per_class(np.concatenate(tp), np.concatenate(conf), np.concatenate(pcls), np.concatenate(tcls), plot=False)
    p_, r_, ap, ucls = res[2], res[3], res[5], res[6]
    return {"mAP50-95": float(ap.mean()), "mAP50": float(ap[:, 0].mean()), "mAP75": float(ap[:, 5].mean()),
            "P": float(p_.mean()), "R": float(r_.mean()), "classes_with_gt": int(ap.shape[0]), "images": len(ids),
            "labels": n_gt, "detections": int(sum(t.shape[0] for t in tp)),
            "per_class_AP": {int(c): round(float(v) * 100, 3) for c, v in zip(ucls, ap.mean(1))}}


def _ultra_report(args, cat_ids, extra, ids="file"):
    """--ultra 1: the Ultralytics-rule score of the detections just written, into the log and the meta file.
    ids: the image ids that were run; "file" = read <out_json>.ids.json (written by evaluate)."""
    if isinstance(ids, str):
        ids = json.load(open(args.out_json + ".ids.json"))
    u = ultra_eval(args.ann, args.out_json, ids, cat_ids)
    extra["ultralytics_rule"] = {k: (round(v * 100, 3) if isinstance(v, float) else v) for k, v in u.items()}
    print("RESULT_ULTRA mode=%s mAP50-95=%.2f mAP50=%.2f mAP75=%.2f P=%.2f R=%.2f classes_with_gt=%d images=%d "
          "labels=%d detections=%d (Ultralytics val rule on the same detections)" %
          (args.mode, u["mAP50-95"] * 100, u["mAP50"] * 100, u["mAP75"] * 100, u["P"] * 100, u["R"] * 100,
           u["classes_with_gt"], u["images"], u["labels"], u["detections"]), flush=True)


def evaluate(run_fn, imgs_dir, ann, out_json, imgsz=640, limit=0, batch=32, device=None,
             conf=0.001, max_det=300, score=True, rect=False, nc=80, cat_ids=None, exact=False):
    """run_fn(tensor [B,3,S,S] float RGB 0..1) -> list over scales of (box [B,4,H,W],
    cls [B,80,H,W]) torch tensors. Returns the 12 COCO stats (or None when score=False).
    rect=True feeds Ultralytics' rectangular val batches instead of the 640 square (float
    models only; it exists to compare this harness with Ultralytics val, see --rect).
    nc / cat_ids: number of classes and category ids of a dataset that is not COCO (cat_ids_of);
    the defaults are COCO, unchanged.
    exact=True maps the boxes back to the original image with the scale of each axis (y26_common.
    letterbox_gain_xy) instead of the single height ratio; default False = the path of every COCO number."""
    import cv2
    import torch
    if rect:
        plan = rect_plan(ann, imgs_dir, limit, batch, imgsz)
    else:
        items = load_image_list(ann, imgs_dir, limit)
        plan = [(items[s:s + batch], (imgsz, imgsz)) for s in range(0, len(items), batch)]
    n_items = sum(len(c) for c, _ in plan)
    rows, ids, t0 = [], [], time.time()
    for s, (chunk, hw) in enumerate(plan):
        metas, arrs = [], []
        for iid, path in chunk:
            im = cv2.imread(path, cv2.IMREAD_COLOR)
            if im is None:
                raise RuntimeError("cannot read %s" % path)
            h0, w0 = im.shape[:2]
            lb, gain, pad = yc.letterbox(im, hw, long_side=imgsz) if rect else yc.letterbox(im, imgsz)
            if exact:
                gain = yc.letterbox_gain_xy(h0, w0, imgsz)
            arrs.append(np.ascontiguousarray(lb[:, :, ::-1].transpose(2, 0, 1)))
            metas.append((iid, gain, pad, w0, h0))
        x = torch.from_numpy(np.stack(arrs)).float().div_(255.0)
        if device is not None:
            x = x.to(device)
        with torch.no_grad():
            outs = run_fn(x)
        outs = [(b.detach().float().cpu().numpy(), c.detach().float().cpu().numpy()) for b, c in outs]
        for bi, (iid, gain, pad, w0, h0) in enumerate(metas):
            tensors, scales = [], []
            for b, c in outs:
                tensors += [b[bi].transpose(1, 2, 0), c[bi].transpose(1, 2, 0)]
                scales += [1.0, 1.0]
            levels = yc.split_levels(tensors, scales, imgsz=hw if rect else imgsz, nc=nc)
            boxes, sc, cl = yc.decode_e2e(levels, conf=conf, max_det=max_det, nc=nc)
            rows += yc.to_coco(iid, yc.unletterbox(boxes, gain, pad, w0, h0), sc, cl, cat_ids)
            ids.append(iid)
        if s % 20 == 0:
            print("EVAL %d/%d dets=%d %.0fs" % (len(ids), n_items, len(rows), time.time() - t0), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(rows, f)
    with open(out_json + ".ids.json", "w") as f:
        json.dump(ids, f)
    print("DETS_WRITTEN %d rows %d images -> %s" % (len(rows), len(ids), out_json), flush=True)
    if not score:
        return None
    return yc.coco_eval(ann, out_json, ids)


def _report(stats, args, extra):
    names = ["AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10", "AR100", "ARs", "ARm", "ARl"]
    rec = {"mode": args.mode, "date": time.strftime("%Y-%m-%d %H:%M:%S"), "imgsz": args.imgsz,
           "conf": args.conf, "max_det": args.max_det, "limit": args.limit, "ann": args.ann,
           "harness_md5": {"y26_common.py": _md5(os.path.join(HERE, "y26_common.py")),
                           "eval_coco.py": _md5(os.path.abspath(__file__))},
           "stats": {n: round(v * 100, 3) for n, v in zip(names, stats)}}
    rec.update(extra)
    with open(args.out_json + ".meta.json", "w") as f:
        json.dump(rec, f, indent=1)
    print("RESULT mode=%s mAP50-95=%.2f mAP50=%.2f AP75=%.2f APs=%.2f APm=%.2f APl=%.2f images=%s" %
          (args.mode, stats[0] * 100, stats[1] * 100, stats[2] * 100, stats[3] * 100, stats[4] * 100,
           stats[5] * 100, extra.get("n_images", "all")), flush=True)
    print("META_WRITTEN", args.out_json + ".meta.json", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["pt", "quant", "dets"])
    ap.add_argument("--ann", required=True, help="instances_val2017.json")
    ap.add_argument("--imgs", default="", help="val2017 image folder (pt / quant)")
    ap.add_argument("--out_json", default="", help="detections JSON to write (pt / quant)")
    ap.add_argument("--dets", default="", help="dets mode: detections JSON from the board")
    ap.add_argument("--ids", default="", help="dets mode: JSON list of the image ids that were run "
                                               "(default <dets>.ids.json if present, else every image)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--max_det", type=int, default=300)
    ap.add_argument("--stock", action="store_true", help="pt: unmodified Ultralytics checkpoint given by --base")
    ap.add_argument("--rect", action="store_true",
                    help="pt only, harness proof: Ultralytics' rectangular val batches (use --batch 16 to get the "
                         "batches of `yolo val`). The numbers of record use the 640 square the DPU sees.")
    ap.add_argument("--fuse", action="store_true", help="pt: fold BatchNorm into the convs before scoring, as Ultralytics val does")
    ap.add_argument("--stock_act", default="silu", choices=["silu", "leaky", "leaky_all", "relu", "hswish", "relu6"],
                    help="pt with --stock: swap the activation of the UNTRAINED stock weights (no-training "
                         "feasibility number only, e.g. SiLU -> LeakyReLU 26/256; never a model of record)")
    ap.add_argument("--save_state", default="",
                    help="pt with --stock: also write the state_dict of the scored model to this file, so the "
                         "same untrained weights can be given to PTQ/selftest as --ckpt (feasibility runs)")
    ap.add_argument("--train_dir_py", default=os.path.join(HERE, "..", "train"),
                    help="folder holding train_qat.py (model builders)")
    ap.add_argument("--quant", choices=["ptq", "qat"], default="ptq")
    ap.add_argument("--qat_ckpt", default="")
    ap.add_argument("--recalib", action="store_true", help="quant ptq: recalibrate even if quant_info.json exists")
    ap.add_argument("--fast_ft", action="store_true")
    ap.add_argument("--exact_unletterbox", type=int, default=0,
                    help="pt / quant: 1 = boxes go back to the original image with the scale of each axis "
                         "(y26_common.letterbox_gain_xy). Default 0 = one gain, the path of every COCO number of record. "
                         "Used for KITTI and VOC (2026-11-23): a 1242 x 375 frame loses about 1 mAP50-95 point with one gain")
    ap.add_argument("--ultra", type=int, default=0,
                    help="1 = also score the detections by the Ultralytics val rule (ultra_eval; line RESULT_ULTRA "
                         "and key ultralytics_rule of the meta file). Default 0: pycocotools only, as before")
    # model arguments shared with train_qat.py (added below when a model is needed)
    known, _ = ap.parse_known_args()

    if known.mode == "dets":
        ap.add_argument("--nc", type=int, default=0, help="classes of the dataset; 0 = COCO (80)")
        args = ap.parse_args()
        assert args.dets and os.path.isfile(args.dets), "--dets <detections JSON> is required"
        args.out_json = args.dets
        ids_path = args.ids or (args.dets + ".ids.json" if os.path.isfile(args.dets + ".ids.json") else "")
        ids = json.load(open(ids_path)) if ids_path else None
        if ids is None:
            print("NOTE no ids file: scoring against every image of the annotation file", flush=True)
        # conditions recorded by bench_board.py next to the JSON (conf, max_det, imgsz, xmodel md5)
        bench = json.load(open(args.dets + ".bench.json")) if os.path.isfile(args.dets + ".bench.json") else {}
        args.imgsz = bench.get("imgsz", 640)
        args.conf = bench.get("conf", args.conf)
        args.max_det = bench.get("max_det", args.max_det)
        if bench and bench.get("mode") != "map":
            print("WARNING this JSON was written in bench mode '%s' (conf %s), not in map mode: the mAP is "
                  "not comparable with the conf 0.001 rows" % (bench.get("mode"), bench.get("conf")), flush=True)
        stats = yc.coco_eval(args.ann, args.dets, ids)
        extra = {"dets": args.dets, "dets_md5": _md5(args.dets), "bench": bench,
                 "n_images": len(ids) if ids is not None else "all"}
        if args.nc and int(args.nc) != 80:
            extra["nc"] = int(args.nc)
        if args.ultra:
            _ultra_report(args, cat_ids_of(args.ann, args.nc), extra, ids=ids)
        _report(stats, args, extra)
        return

    sys.path.insert(0, os.path.abspath(known.train_dir_py))
    import torch
    import train_qat as tq
    tq.add_common_args(ap)
    args = ap.parse_args()
    tq.HEAD_SEG = args.head_seg                   # where the head convs of the split model live (train_qat.py)
    tq.TAPS = bool(args.taps)
    assert args.imgs and args.out_json, "--imgs and --out_json are required"
    args.out = os.path.abspath(args.out)          # nndct work folders are entered with chdir (train_qat.py)
    args.out_json = os.path.abspath(args.out_json)
    dev = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    args.device = str(dev)
    nc = int(args.nc) or 80                       # --nc 0 (default) = the 80 COCO classes of the stock checkpoint
    cat_ids = cat_ids_of(args.ann, nc)            # None for COCO
    if args.mode == "pt":
        # without a trained checkpoint the modified model has the stock weights behind a swapped
        # activation or a fresh surrogate: it runs and scores, and the number means nothing
        assert args.stock or args.ckpt, "--ckpt <trained state_dict> is required (or --stock for the unmodified model)"
        act = args.stock_act if args.stock else args.act
        variant = "split" if args.stock else args.variant          # "split" = no surgery
        net = tq.build_float_model(variant, args.base, "" if args.stock else args.ckpt, act,
                                   args.dpu_block_dir, fuse=bool(args.fuse), nc=args.nc)
        if args.stock and args.save_state:
            assert not args.fuse, "--save_state needs the unfused model (the keys PTQ loads)"
            torch.save({"state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                        "note": "UNTRAINED stock weights of %s with activation %s" % (os.path.basename(args.base), act)},
                       args.save_state)
            print("STATE_SAVED", args.save_state, "md5", _md5(args.save_state), flush=True)
        raw = tq.RawNet(net).to(dev).eval()

        def run(x):
            return raw(x)[0]
        extra = {"variant": "stock" if args.stock else args.variant, "act": act, "base": args.base,
                 "ckpt": args.ckpt, "ckpt_md5": _md5(args.ckpt), "base_md5": _md5(args.base),
                 "rect": bool(args.rect), "fused": bool(args.fuse), "batch": args.batch}
    else:
        run = tq.load_eval_model(args, dev)
        extra = {"variant": args.variant, "act": args.act, "quant": args.quant, "head_out": args.head_out,
                 "head_seg": args.head_seg if args.variant == "split" else "-",
                 "attn_ebits": args.attn_ebits, "arch": args.arch, "ckpt": args.ckpt, "ckpt_md5": _md5(args.ckpt),
                 "qat_ckpt": args.qat_ckpt, "qat_ckpt_md5": _md5(args.qat_ckpt), "calib_n": args.calib_n,
                 "calib_dir": args.calib_dir, "quant_dir": args.out}
    stats = evaluate(run, args.imgs, args.ann, args.out_json, imgsz=args.imgsz, limit=args.limit,
                     batch=args.batch, device=dev, conf=args.conf, max_det=args.max_det,
                     rect=bool(args.rect) and args.mode == "pt", nc=nc, cat_ids=cat_ids,
                     exact=bool(args.exact_unletterbox))
    extra["n_images"] = args.limit or "all"
    if args.exact_unletterbox:
        extra["exact_unletterbox"] = True
    if nc != 80:
        extra["nc"] = nc
    if args.ultra:
        _ultra_report(args, cat_ids, extra)
    _report(stats, args, extra)


if __name__ == "__main__":
    main()
