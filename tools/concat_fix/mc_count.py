#!/usr/bin/env python3
# mc_count.py -- Static per-engine instruction counts of a compiled DPUCZDX8G ISA1 xmodel.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
usage: python mc_count.py [--check] <xmodel> [...]
"""
import hashlib
import sys

import numpy as np
import xir

LEN = {0: 5, 1: 6, 2: 5, 4: 5, 7: 1, 8: 5, 9: 4, 13: 3, 14: 3}
MISC_OPS = (1, 2, 13, 14)


def mc_of(path):
    g = xir.Graph.deserialize(path)
    d = [s for s in g.get_root_subgraph().toposort_child_subgraph() if s.has_attr("device") and s.get_attr("device") == "DPU"]
    return len(d), bytes(d[0].get_attr("mc_code"))


def count(b):
    w = np.frombuffer(b, dtype="<u4")
    ops = (w >> 28).astype(np.int64)
    pos, n, h = 0, len(w), {}
    while pos < n:
        op = int(ops[pos])
        if op not in LEN:
            raise ValueError("unknown opcode %d at word %d" % (op, pos))
        h[op] = h.get(op, 0) + 1
        pos += LEN[op]
    if pos != n or int(ops[n - 1]) != 7 or h.get(7, 0) != 1:
        raise ValueError("parse did not end on the single END (pos %d of %d)" % (pos, n))
    return {"LOAD": h.get(0, 0), "CONV": h.get(8, 0) + h.get(9, 0), "SAVE": h.get(4, 0) // 2,
            "MISC": sum(h.get(k, 0) for k in MISC_OPS), "hist": dict(sorted(h.items()))}


def report(path):
    nd, b = mc_of(path)
    c = count(b)
    print("MCCOUNT %s dpu_subgraphs %d mc_code %d md5 %s LOAD %d CONV %d SAVE %d MISC %d hist %s" % (
        path, nd, len(b), hashlib.md5(b).hexdigest(), c["LOAD"], c["CONV"], c["SAVE"], c["MISC"], c["hist"]))
    return c


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--check":
        args = args[1:]
        V = "/work/results/y26_vk_qatL_26s_voc_lky_e100_i512_1669542/compiled_y26s_voc_lky_e100_i512_qatL_Seg%s/y26s_voc_lky_e100_i512_qatL_Seg%s.xmodel"
        C = "/work/results/y26_q_qat_26s_lky_qat_i512_1665525/compiled_y26s_lky_qat_i512_Seg%s/y26s_lky_qat_i512_Seg%s.xmodel"
        board = {(V, "A"): (10715, 2194, 1016, 1023), (V, "B"): (10592, 2469, 1408, 4306), (V, "C"): (1992, 312, 32, 151),
                 (C, "A"): (10491, 2242, 1016, 519), (C, "B"): (9576, 2185, 1064, 3146), (C, "C"): (2052, 318, 32, 151)}
        bad = 0
        for (pat, s), ref in board.items():
            c = report(pat % (s, s))
            got = (c["LOAD"], c["CONV"], c["SAVE"], c["MISC"])
            print("  BOARD %s seg %s board %s static %s %s" % ("voc" if pat == V else "coco", s, ref, got, "PASS" if got == ref else "FAIL"))
            bad += got != ref
        if bad:
            sys.exit("MCCOUNT_CHECK_FAIL %d" % bad)
        print("MCCOUNT_CHECK_PASS 6/6 segments equal to the KV260 DPU counters")
    for p in args:
        report(p)
