#!/usr/bin/env python3
# make_kw_extra.py -- Writes four extra directed test cases for the engine testbench (output and reciprocal clamps, weight cutoff, eight heads).
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
usage:
    cd hw/attention_int8/golden && python make_kw_extra.py --out vectors_kw
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import attn_golden as g  # noqa: E402


def check_slow(name, x, nh, kmul, ksh, osh, eb, o):
    q, k, v = g.split_heads(x, nh)
    n = x.shape[0]
    o3 = o.reshape(n, nh, g.HD)
    for h in range(nh):
        ref = g.attn_head_slow(q[h], k[h], v[h], kmul, ksh, osh, eb, range(n))
        for i in range(n):
            assert [int(a) for a in o3[i, h]] == ref[i], "%s head %d query %d differs from the slow reference" % (name, h, i)
    return n * nh


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="vectors_kw")
    args = ap.parse_args()
    nq = 0
    for eb in (8, 10):
        rng = np.random.default_rng(2611)
        root = os.path.join(args.out, "eb%d" % eb)
        os.makedirs(root, exist_ok=True)
        names = []
        km, ks = g.kmul_ksh(32 ** -0.5, 4)
        for name, n, nh in (("x00_n20_h1_uniform_oshm16", 20, 1), ("x01_n16_h2_uniform_oshm16", 16, 2)):
            x3 = rng.integers(-128, 128, size=(n, nh, g.REC), dtype=np.int64).astype(np.int8)
            x3[:, :, :g.KD] = 0                                  # q = 0: all scores 0, all weights 2^EB
            x = np.ascontiguousarray(x3.reshape(n, nh * g.REC))
            tr = []
            o, w = g.attn_engine(x, nh, km, ks, -16, 0, eb, tr)
            for t in tr:
                assert int(t["Z"].min()) == n << eb and int(t["Z"].max()) == n << eb
                assert int((16 + t["BL"] + 16).min()) > eb + 34, "the shift clamp is not reached"
            assert int(np.abs(o).max()) == 0, "with the clamped shift every output is 0"
            g.write_case(root, name, x, nh, km, ks, -16, 0, eb,
                         "uniform attention, Z = N * 2^EB, OSH -16: output shift clamped at EB + 34", with_trace=True)
            nq += check_slow(name, x, nh, km, ks, -16, eb, o)
            names.append(name)
        name, n, nh = "x02_n8_h1_weight_at_cutoff", 8, 1
        kk = (eb + 1) * 4                                        # 64 * kk = (EB + 1) * 256
        x = rng.integers(-128, 128, size=(n, g.REC), dtype=np.int64).astype(np.int8)
        x[:, :2 * g.KD] = 0
        x[:, 0] = 64                                             # q[i, 0] = 64, the other dimensions 0
        x[:, g.KD] = np.array([kk, 0, kk - 1, 1, kk, -3, kk // 2, 0], dtype=np.int8)   # k[j, 0]
        tr = []
        o, w = g.attn_engine(x, nh, 32768, 15, 6, 0, eb, tr)     # KMUL / 2^KSH = 1: U = T
        u = tr[0]["U"]
        e = tr[0]["E"]
        assert int((u == (eb + 1) * 256).sum()) >= n, "no weight sits at the cut-off"
        assert int(e[u == (eb + 1) * 256].min()) == 1 and int(e[u == (eb + 1) * 256].max()) == 1
        g.write_case(root, name, x, nh, 32768, 15, 6, 0, eb,
                     "U = (EB+1)*256 exactly for two keys of every query: E = 1, the last non-zero weight", with_trace=True)
        nq += check_slow(name, x, nh, 32768, 15, 6, eb, o)
        names.append(name)
        name, n, nh = "x03_n12_h8_gauss", 12, 8                 # the largest head count the register accepts
        x = np.clip(np.round(rng.normal(0.0, 40.0, size=(n, nh * g.REC))), -128, 127).astype(np.int8)
        o, w = g.attn_engine(x, nh, km, ks, 1, -1, eb)
        g.write_case(root, name, x, nh, km, ks, 1, -1, eb, "8 heads (the maximum), OSH 1, VSH -1", with_trace=True)
        nq += check_slow(name, x, nh, km, ks, 1, eb, o)
        names.append(name)
        g.write_list(root, "extra", names)
        with open(os.path.join(root, "index.txt"), "w") as f:
            for nm, cid in sorted(g.CASE_IDS[root].items(), key=lambda kv: kv[1]):
                f.write("c%03d %s\n" % (cid, nm))
    nfiles = g.sha256_tree(args.out, os.path.join(args.out, "SHA256SUMS.txt"))
    print("KW_EXTRA_DONE files=%d queries_checked_against_slow_reference=%d out=%s" % (nfiles, nq, os.path.abspath(args.out)))


if __name__ == "__main__":
    main()
