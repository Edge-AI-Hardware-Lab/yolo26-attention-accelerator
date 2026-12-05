#!/usr/bin/env python3
# make_n256.py -- Writes golden vectors of the engine at the deployed 512 px shape (256 tokens, 4 heads) plus one 400-token case.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
usage:
    cd hw/attention_int8/golden && OMP_NUM_THREADS=1 python3 make_n256.py --out vectors_n256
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
    ap.add_argument("--out", default="vectors_n256")
    args = ap.parse_args()
    eb = 10
    rng = np.random.Generator(np.random.PCG64(2026_11_26))
    root = os.path.join(args.out, "eb%d" % eb)
    os.makedirs(root, exist_ok=True)
    km4, ks4 = g.kmul_ksh(32 ** -0.5, 4)
    km3, ks3 = g.kmul_ksh(32 ** -0.5, 3)
    cases = [
        ("t00_n256_h4_gauss", g.gauss_tensor(rng, 256, 4, 22), 4, km4, ks4, 1, 0,
         "512 px YOLO26s/m (and YOLO11s) block shape, synthetic gauss sigma 22, fq 4"),
        ("t01_n256_h4_gauss_osh0", g.gauss_tensor(rng, 256, 4, 22), 4, km4, ks4, 0, 0,
         "512 px block shape, gauss sigma 22, fq 4, OSH 0 VSH 0 (the fix points of the deployed QAT 26s/26m blocks)"),
        ("t02_n256_h4_uniform", g.rnd_tensor(rng, 256, 4), 4, km3, ks3, 2, 1, "512 px block shape, full-range data"),
        ("t03_n400_h4_gauss", g.gauss_tensor(rng, 400, 4, 22), 4, km4, ks4, 1, 0,
         "640 px YOLO26s/m block shape (400 tokens, 4 heads), reference for the same session"),
    ]
    nq = 0
    names = []
    for name, x, nh, km, ks, osh, vsh, note in cases:
        o, w, chk = g.write_case(root, name, x, nh, km, ks, osh, vsh, eb, note)
        nq += check_slow(name, x, nh, km, ks, osh, eb, o)
        names.append(name)
        print("CASE %s N=%d NH=%d KMUL=%d KSH=%d OSH=%d VSH=%d CHK=%08x" % (name, x.shape[0], nh, km, ks, osh, vsh, chk), flush=True)
    g.write_list(root, "n256", names)
    with open(os.path.join(root, "index.txt"), "w") as f:
        for nm, cid in sorted(g.CASE_IDS[root].items(), key=lambda kv: kv[1]):
            f.write("c%03d %s\n" % (cid, nm))
    nfiles = g.sha256_tree(args.out, os.path.join(args.out, "SHA256SUMS.txt"))
    print("N256_DONE files=%d queries_checked_against_slow_reference=%d out=%s" % (nfiles, nq, os.path.abspath(args.out)))


if __name__ == "__main__":
    main()
