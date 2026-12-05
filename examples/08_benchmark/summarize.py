#!/usr/bin/env python3
# summarize.py -- Summarizes a benchmark.sh results folder: median FPS per thread count, mAP of the map run and the published values next to them.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
usage: summarize.py <results folder> [model]
"""
import glob
import os
import re
import statistics
import sys

O = sys.argv[1]
MODEL = sys.argv[2] if len(sys.argv) > 2 else "yolo26s"
REF = {"yolo26s": dict(fps_row197=[23.80, 37.60, 50.12, 53.72, 51.81], fps_row179=[23.76, 37.54, 49.33, 53.57, 53.13],
                       threads=[1, 2, 4, 6, 8], map=40.05, map50=56.68, md5="cad2a50c04ba8b9136011871e76773d5")}
ref = REF.get(MODEL)
runs = {}
for f in sorted(glob.glob(os.path.join(O, "logs", "fps_r*.log"))):
    for ln in open(f):
        m = re.match(r"RESULT .*?threads=(\d+) fps=([\d.]+).*W idle=([\d.na]+) active=([\d.na]+) fps/W=([\d.na]+)", ln)
        if m:
            runs.setdefault(int(m.group(1)), []).append((float(m.group(2)), m.group(4), m.group(5)))
print("model %s, results %s" % (MODEL, O))
if runs:
    print("\nSpeed, end to end on real images (median of %d rounds)" % max(len(v) for v in runs.values()))
    print("| threads | FPS median | FPS of each round | board W (median) | FPS/W (median) | published FPS (row 197 / row 179) |")
    print("|---|---|---|---|---|---|")
    for t in sorted(runs):
        f = [x[0] for x in runs[t]]
        w = [float(x[1]) for x in runs[t] if x[1] != "nan"]
        e = [float(x[2]) for x in runs[t] if x[2] != "nan"]
        pub = "-"
        if ref and t in ref["threads"]:
            k = ref["threads"].index(t)
            pub = "%.2f / %.2f" % (ref["fps_row197"][k], ref["fps_row179"][k])
        print("| %d | %.2f | %s | %s | %s | %s |" % (t, statistics.median(f), " ".join("%.2f" % x for x in f),
              "%.2f" % statistics.median(w) if w else "-", "%.2f" % statistics.median(e) if e else "-", pub))
sc = os.path.join(O, "logs", "score_map.log")
if os.path.exists(sc):
    for ln in open(sc):
        if ln.startswith("RESULT"):
            print("\nAccuracy (COCO val2017, pycocotools on the board): " + ln.strip())
    md = os.path.join(O, "dets_md5.txt")
    if os.path.exists(md):
        h = open(md).read().split()[0]
        print("detections md5 %s%s" % (h, (" = the published run (byte-identical)" if ref and h == ref["md5"] else
                                         (" (published run: %s)" % ref["md5"] if ref else ""))))
    if ref:
        print("published: mAP50-95 %.2f, mAP50 %.2f" % (ref["map"], ref["map50"]))
