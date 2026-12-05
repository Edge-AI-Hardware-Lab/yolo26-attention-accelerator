#!/usr/bin/env python3
# selftest_nms.py -- Self-test of the per-class NMS of y26_common against the class-offset reference form on clustered random boxes.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
usage: python3 selftest_nms.py [--break 1]
"""
import argparse
import sys
import time
import numpy as np
import y26_common as yc

ap = argparse.ArgumentParser()
ap.add_argument("--break", dest="brk", type=int, default=0)
a = ap.parse_args()
rs = np.random.RandomState(7)
bad = {"cv2": 0, "numpy": 0}
cases = 0
t_new = {"cv2": 0.0, "numpy": 0.0}
t_ref = 0.0
for case in range(40):
    n = int(rs.choice([1, 2, 7, 50, 400, 3000, 5000]))
    ncls = int(rs.choice([1, 3, 80]))
    ctr = rs.uniform(0, 640, (max(n // 12, 1), 2))                 # clusters, so that boxes overlap
    k = rs.randint(0, ctr.shape[0], n)
    cxy = ctr[k] + rs.normal(0, 6, (n, 2))
    wh = np.abs(rs.normal(60, 25, (n, 2))) + 2
    boxes = np.concatenate([cxy - wh / 2, cxy + wh / 2], 1).astype(np.float32)
    scores = rs.uniform(0.001, 1, n).astype(np.float32)
    if case % 5 == 0:
        scores = np.round(scores, 1)                               # many ties
    cls = rs.randint(0, ncls, n)
    if case % 7 == 0 and n > 2500:
        cls[: n * 3 // 4] = 0                                      # one class above the 1024 matrix limit
    for thr, md in ((0.65, 300), (0.45, 100), (0.65, 30000)):
        t1 = time.perf_counter()
        ref = yc.nms_classwise_ref(boxes, scores, cls, thr, md)
        t_ref += time.perf_counter() - t1
        cases += 1
        for be in ("cv2", "numpy"):
            yc.NMS_BACKEND = be
            t0 = time.perf_counter()
            new = yc.nms_classwise(boxes, scores, cls, thr + (0.05 if a.brk else 0.0), md)
            t_new[be] += time.perf_counter() - t0
            if new.shape != ref.shape or not np.array_equal(new, ref):
                bad[be] += 1
                if bad[be] <= 5:
                    print("MISMATCH backend=%s case=%d n=%d ncls=%d thr=%g max_det=%d kept new=%d ref=%d" %
                          (be, case, n, ncls, thr, md, new.size, ref.size))
print("NMS_SELFTEST cases=%d mismatches cv2=%d numpy=%d time cv2=%.2fs numpy=%.2fs ref=%.2fs cv2.dnn=%s" %
      (cases, bad["cv2"], bad["numpy"], t_new["cv2"], t_new["numpy"], t_ref, hasattr(yc.cv2, "dnn")))
ok = bad["cv2"] == 0 and bad["numpy"] == 0
print("SELFTEST_RESULT", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
