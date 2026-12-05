#!/usr/bin/env python3
# compare_dets.py -- Row-by-row comparison of two detection files in COCO results format (exact, score tolerance, tie-aware or must-differ modes).
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
usage: compare_dets.py A.json B.json [--tol_score S] [--cut_ties 1] [--filter_cat C] [--must_differ 1]
"""
import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict


def rows_by_image(rows):
    d = defaultdict(list)
    for r in rows:
        d[r["image_id"]].append((r["category_id"], tuple(round(v, 3) for v in r["bbox"]), r["score"]))
    for k in d:
        d[k].sort()
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--tol_score", type=float, default=-1.0)
    ap.add_argument("--filter_cat", type=int, default=-1)
    ap.add_argument("--cut_ties", type=int, default=0)
    ap.add_argument("--max_det", type=int, default=300)
    ap.add_argument("--must_differ", type=int, default=0)
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    ta, tb = open(args.a, "rb").read(), open(args.b, "rb").read()
    ra, rb = json.loads(ta), json.loads(tb)
    if args.filter_cat >= 0:
        rb = [r for r in rb if r["category_id"] == args.filter_cat]
    da, db = rows_by_image(ra), rows_by_image(rb)
    imgs = sorted(set(da) | set(db))
    same_rows = diff_rows = 0
    max_ds = max_db = 0.0
    bad_imgs = []
    for i in imgs:
        x, y = da.get(i, []), db.get(i, [])
        if len(x) != len(y):
            bad_imgs.append(i)
            diff_rows += abs(len(x) - len(y))
        for p, q in zip(x, y):
            dbx = max(abs(u - v) for u, v in zip(p[1], q[1]))
            ds = abs(p[2] - q[2])
            max_db, max_ds = max(max_db, dbx), max(max_ds, ds)
            if p[0] == q[0] and dbx <= 0.001 and ds == 0:
                same_rows += 1
            else:
                diff_rows += 1
                within = p[0] == q[0] and dbx <= 0.001 and args.tol_score >= 0 and ds <= args.tol_score
                if not within and i not in bad_imgs:
                    bad_imgs.append(i)
    identical = ta == tb
    tie_rows = 0
    if args.cut_ties:
        bad_imgs, same_rows, diff_rows = [], 0, 0
        for i in imgs:
            x, y = Counter(da.get(i, [])), Counter(db.get(i, []))
            ox, oy = x - y, y - x
            same_rows += sum((x & y).values())
            if not ox and not oy:
                continue
            n = sum(ox.values()) + sum(oy.values())
            diff_rows += n
            lx, ly = min(r[2] for r in da[i]), min(r[2] for r in db[i])
            ok_i = (len(da[i]) == len(db[i]) == args.max_det and lx == ly and
                    all(r[2] == lx for r in list(ox) + list(oy)))
            if ok_i:
                tie_rows += n
            else:
                bad_imgs.append(i)
        equal = not bad_imgs
    elif args.tol_score >= 0:
        equal = not bad_imgs
    else:
        equal = identical
    ok = (not equal) if args.must_differ else equal
    print("COMPARE_%s %s A=%s (%d rows, md5 %s) B=%s (%d rows%s, md5 %s) images %d | rows equal %d, rows different %d | "
          "byte-identical %s | max |score diff| %.6f, max |box diff| %.4f px | images with a difference %d%s" %
          ("PASS" if ok else "FAIL", args.label, args.a, len(ra), hashlib.md5(ta).hexdigest()[:8], args.b, len(rb),
           (" after category filter %d" % args.filter_cat) if args.filter_cat >= 0 else "", hashlib.md5(tb).hexdigest()[:8],
           len(imgs), same_rows, diff_rows, "yes" if ta == tb else "no", max_ds, max_db, len(bad_imgs),
           " (self-test: the files must differ)" if args.must_differ else "") +
          (" | rows that differ only as ties at the %d-box cut: %d" % (args.max_det, tie_rows) if args.cut_ties else ""))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
