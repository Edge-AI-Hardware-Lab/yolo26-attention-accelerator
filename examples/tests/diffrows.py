# diffrows.py -- Lists, per image, the detection rows found only in A or only in B, with their scores.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
import json, sys
from collections import defaultdict, Counter
A = json.load(open(sys.argv[1])); B = json.load(open(sys.argv[2]))
def g(rows):
    d = defaultdict(list)
    for r in rows: d[r["image_id"]].append((r["category_id"], tuple(r["bbox"]), r["score"]))
    return d
da, db = g(A), g(B)
for i in sorted(set(da) | set(db)):
    ca, cb = Counter(da[i]), Counter(db[i])
    onlya, onlyb = ca - cb, cb - ca
    if onlya or onlyb:
        sa = sorted(r[2] for r in da[i])
        print("image", i, "rows A", len(da[i]), "B", len(db[i]), "| only in A", sum(onlya.values()), "only in B", sum(onlyb.values()),
              "| scores of only-A rows", sorted(set(r[2] for r in onlya))[:5], "... max", max([r[2] for r in onlya] or [0]),
              "| only-B max", max([r[2] for r in onlyb] or [0]), "| lowest kept score", sa[0])
