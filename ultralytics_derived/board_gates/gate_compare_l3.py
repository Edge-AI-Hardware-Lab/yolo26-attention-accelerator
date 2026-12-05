#!/usr/bin/env python3
# gate_compare_l3.py -- C++ correctness gate of gate_compare_g13.py with the YOLO26l split model (three engine blocks) added.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
usage: python3 gate_compare_l3.py --family y26l --ref <dir> --cpp <dir> --out <json> [--selftest 1]
"""
import argparse
import glob
import json
import os

import numpy as np


def load_cpp(d, iid, family):
    b = os.path.join(d, str(iid))
    meta = {}
    for ln in open(b + "_meta.txt"):
        k, v = ln.split()
        meta[k] = float(v)
    t = {"bgr": np.fromfile(b + "_bgr.u8", np.uint8), "inp": np.fromfile(b + "_in.i8", np.int8)}
    if family in ("yolov5", "yolox", "yolov6"):
        names = ["out%d" % k for k in range(8)]
    elif family == "y26f":
        names = ["out%d" % k for k in range(6)]
    elif family == "y11":
        names = ["qkv1", "o1", "v1"] + ["head%d" % k for k in range(6)]
    elif family == "y26l":                                    # l3: three engine blocks
        names = ["qkv1", "o1", "v1", "qkv2", "o2", "v2", "qkv3", "o3", "v3"] + ["head%d" % k for k in range(6)]
    else:
        names = ["qkv1", "o1", "v1", "qkv2", "o2", "v2"] + ["head%d" % k for k in range(6)]
    for n in names:
        p = b + "_" + n + ".i8"
        if os.path.exists(p):
            t[n] = np.fromfile(p, np.int8)
    for n in ("dets", "dets2"):
        p = b + "_" + n + ".f32"
        t[n] = np.fromfile(p, np.float32).reshape(-1, 6) if os.path.exists(p) else np.zeros((0, 6), np.float32)
    return t, meta


def pair(py, cp):
    """Rows [x1, y1, x2, y2, score, cls]. Returns a dict of counts and maxima."""
    r = dict(n_py=int(py.shape[0]), n_cpp=int(cp.shape[0]), box_identical=0, unpaired_py=0, unpaired_cpp=0,
             coord_max=0.0, score_max=0.0, same_order=0)
    if py.shape == cp.shape and py.shape[0]:
        r["same_order"] = int(np.array_equal(py[:, :4], cp[:, :4]) and np.array_equal(py[:, 5], cp[:, 5]))
    used = np.zeros(py.shape[0], bool)
    key = {}
    for i, row in enumerate(py):
        key.setdefault((float(row[5]),) + tuple(row[:4].tolist()), []).append(i)
    left = []
    for j, row in enumerate(cp):
        k = (float(row[5]),) + tuple(row[:4].tolist())
        lst = key.get(k)
        if lst:
            i = lst.pop(0)
            used[i] = True
            r["box_identical"] += 1
            r["score_max"] = max(r["score_max"], abs(float(row[4]) - float(py[i, 4])))
        else:
            left.append(j)
    r["tie_subst"] = 0
    if left and py.shape == cp.shape and len(left) == int((~used).sum()):
        # tie substitution at the max_det cut (see the file header): judged on the bit-identical pairing only
        lo = float(py[:, 4].min())
        if np.array_equal(np.sort(py[:, 4]), np.sort(cp[:, 4])) and all(float(cp[j, 4]) == lo for j in left) and \
                all(float(x) == lo for x in py[~used, 4]):
            r["tie_subst"] = len(left)
            return r
    for j in left:                                   # not bit-identical: nearest unused row of the same class
        row = cp[j]
        cand = np.nonzero((~used) & (py[:, 5] == row[5]))[0]
        if cand.size:
            dd = np.abs(py[cand, :4].astype(np.float64) - row[:4].astype(np.float64)).max(axis=1)
            i = cand[int(dd.argmin())]
            if dd.min() <= 0.5:
                used[i] = True
                r["coord_max"] = max(r["coord_max"], float(dd.min()))
                r["score_max"] = max(r["score_max"], abs(float(row[4]) - float(py[i, 4])))
                continue
        r["unpaired_cpp"] += 1
    r["unpaired_py"] = int((~used).sum())
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["y26", "yolov5", "y11", "y26f", "yolox", "yolov6", "y26l"], required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--cpp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--selftest", type=int, default=0)
    args = ap.parse_args()
    ids = sorted(int(os.path.basename(p)[:-4]) for p in glob.glob(os.path.join(args.ref, "*.npz")))
    assert ids, "no reference files in %s" % args.ref
    tot = {}
    dsum = {k: dict(n_py=0, n_cpp=0, box_identical=0, unpaired_py=0, unpaired_cpp=0, tie_subst=0, coord_max=0.0, score_max=0.0,
                    same_order=0) for k in ("dets", "dets2")}
    rows = []
    chk_bad = 0
    for n_img, iid in enumerate(ids):
        ref = np.load(os.path.join(args.ref, "%d.npz" % iid))
        cp, meta = load_cpp(args.cpp, iid, args.family)
        if args.selftest and n_img == 0:
            name = {"yolov5": "out1", "yolox": "out1", "yolov6": "out1", "y26f": "out1", "y11": "o1"}.get(args.family, "o2")
            cp[name] = cp[name].copy()
            cp[name][11] ^= 1
            if cp["dets"].shape[0]:
                cp["dets"] = cp["dets"].copy()
                cp["dets"][0, 4] += 1e-3
        row = dict(image_id=iid)
        for name in ref.files:
            if name in ("dets", "dets2", "gain", "pad", "chk1", "chk2", "chk3"):
                continue
            a, b = ref[name].ravel(), cp.get(name)
            t = tot.setdefault(name, dict(bytes=0, differ=0, size_mismatch=0, max_abs=0))
            if b is None or a.size != b.size:
                t["size_mismatch"] += 1
                row[name + "_differ"] = -1
                continue
            dif = a != b.view(a.dtype)
            nd = int(np.count_nonzero(dif))
            t["bytes"] += int(a.size)
            t["differ"] += nd
            if nd:
                t["max_abs"] = max(t["max_abs"], int(np.abs(a.astype(np.int16) - b.view(a.dtype).astype(np.int16)).max()))
            row[name + "_differ"] = nd
        if args.family in ("y26", "y11", "y26l"):
            for k in {"y11": (1,), "y26l": (1, 2, 3)}.get(args.family, (1, 2)):
                ok = int(ref["chk%d" % k]) == int(meta["chk%d" % k])
                chk_bad += 0 if ok else 1
                row["chk%d_equal" % k] = int(ok)
        g_ok = abs(float(ref["gain"]) - meta["gain"]) < 1e-15 and int(ref["pad"][0]) == int(meta["left"]) and \
            int(ref["pad"][1]) == int(meta["top"])
        row["letterbox_equal"] = int(g_ok)
        for k in ("dets", "dets2"):
            r = pair(ref[k], cp[k])
            for f in ("n_py", "n_cpp", "box_identical", "unpaired_py", "unpaired_cpp", "tie_subst", "same_order"):
                dsum[k][f] += r[f]
            for f in ("coord_max", "score_max"):
                dsum[k][f] = max(dsum[k][f], r[f])
            row.update({k + "_" + f: v for f, v in r.items()})
        rows.append(row)
        print("GATE image %d | tensors differing: %s | dets %d/%d identical boxes %d unpaired %d+%d | dets2 %d/%d identical %d "
              "unpaired %d+%d" % (iid, {n: row[n + "_differ"] for n in tot if row.get(n + "_differ")} or "none",
                                  row["dets_n_py"], row["dets_n_cpp"], row["dets_box_identical"], row["dets_unpaired_py"],
                                  row["dets_unpaired_cpp"], row["dets2_n_py"], row["dets2_n_cpp"], row["dets2_box_identical"],
                                  row["dets2_unpaired_py"], row["dets2_unpaired_cpp"]), flush=True)
    t_ok = all(t["differ"] == 0 and t["size_mismatch"] == 0 for t in tot.values()) and chk_bad == 0
    lb_ok = all(r["letterbox_equal"] for r in rows)
    d_ok = all(d["unpaired_py"] == 0 and d["unpaired_cpp"] == 0 and d["coord_max"] <= 1e-3 and d["score_max"] <= 1e-5
               for d in dsum.values())
    for name, t in tot.items():
        print("GATE_TENSOR %-6s bytes %d differ %d size_mismatch %d max_abs_diff %d" %
              (name, t["bytes"], t["differ"], t["size_mismatch"], t["max_abs"]), flush=True)
    if args.family in ("y26", "y11", "y26l"):
        print("GATE_CHK register mismatches %d of %d engine runs" % (chk_bad, {"y11": 1, "y26l": 3}.get(args.family, 2) * len(rows)), flush=True)
    for k, d in dsum.items():
        print("GATE_DETS %s: python %d, C++ %d, bit-identical box and class %d, tie substitutions at the max_det cut %d, "
              "unpaired python %d, unpaired C++ %d, max |coordinate difference| %.3g px, max |score difference| %.3g, images in the same order %d of %d" %
              (k, d["n_py"], d["n_cpp"], d["box_identical"], d["tie_subst"], d["unpaired_py"], d["unpaired_cpp"], d["coord_max"],
               d["score_max"], d["same_order"], len(rows)), flush=True)
    ok = t_ok and lb_ok and d_ok
    with open(args.out, "w") as f:
        json.dump(dict(family=args.family, images=len(rows), tensors=tot, chk_mismatch=chk_bad, letterbox_equal=bool(lb_ok),
                       dets=dsum, tensors_identical=bool(t_ok), dets_equal=bool(d_ok), selftest=args.selftest,
                       passed=bool(ok), per_image=rows), f, indent=1)
    print("GATE_CPP_VS_PYTHON %s%s: tensors %s, letterbox %s, detections %s (%d images)" %
          ("PASS" if ok else "FAIL", " [SELFTEST: a FAIL is the expected result]" if args.selftest else "",
           "identical" if t_ok else "DIFFERENT", "equal" if lb_ok else "DIFFERENT", "equal" if d_ok else "DIFFERENT",
           len(rows)), flush=True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
