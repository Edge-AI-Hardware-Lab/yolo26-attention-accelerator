#!/usr/bin/env python3
# attn_golden.py -- Bit-exact integer reference of the INT8 attention engine, writer of the test vectors and generator of the exponent table.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
usage:
    python attn_golden.py --selftest
    python attn_golden.py --out vectors --rtl_out rtl_gen --real real_n.npz real_s.npz real_m.npz
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

KD = 32
HD = 64
REC = 2 * KD + HD          # bytes per (token, head) record of the input tensor
FB = 8                     # fraction bits of the base-2 exponent
UMAX = (1 << (FB + 5)) - 1
RMAX = (1 << 17) - 1
MAGIC = 0x59323643         # "Y26C"
I64 = np.int64


# ----------------------------------------------------------------------------- tables
def exp_lut():
    """LUT[f] = round(2^16 * 2^(-f/256)), defined with integers only:
    x is the entry iff (2x-1)^256 <= 2^(4352-f) < (2x+1)^256  (i.e. |x - 2^(16-f/256)| < 1/2).
    Independent of libm and of the platform."""
    out = []
    for f in range(1 << FB):
        x = int(round(65536.0 * 2.0 ** (-f / 256.0)))
        target = 1 << (16 * 256 + 256 - f)            # (2 * 2^(16 - f/256))^256
        while (2 * x - 1) ** 256 > target:
            x -= 1
        while (2 * x + 1) ** 256 <= target:
            x += 1
        assert (2 * x - 1) ** 256 <= target < (2 * x + 1) ** 256
        out.append(x)
    assert out[0] == 65536 and 32768 < out[-1] < 65536 and all(a > b for a, b in zip(out, out[1:]))
    return out


LUT_LIST = exp_lut()
LUT = np.array(LUT_LIST, dtype=I64)


def kmul_ksh(scale, fq):
    """Engine registers for a qkv tensor at fix_point fq (value = int * 2^-fq) and the
    attention scale (key_dim^-0.5). u = T * beta in units of 2^-FB octaves."""
    beta = float(scale) * 2.0 ** (-2 * int(fq)) * math.log2(math.e) * (1 << FB)
    assert beta > 0
    ksh = 15 - int(math.floor(math.log2(beta)))
    ksh = max(0, min(31, ksh))
    kmul = int(round(beta * 2.0 ** ksh))
    if kmul >= 65536 and ksh > 0:
        ksh -= 1
        kmul = int(round(beta * 2.0 ** ksh))
    assert 0 < kmul < 65536, "KMUL out of range for scale %r fq %r (beta %r)" % (scale, fq, beta)
    return kmul, ksh


def bit_length_arr(z):
    """bit_length of every element of a positive int64 array (integer compares only)."""
    bl = np.zeros(z.shape, dtype=I64)
    for b in range(40):
        bl += (z >= (I64(1) << b)).astype(I64)
    return bl


# ----------------------------------------------------------------------------- the definition
def attn_head(q, k, v, kmul, ksh, osh, eb, trace=None):
    """One head. q, k: int8 [N, KD]; v: int8 [N, HD]. Returns o int8 [N, HD]."""
    assert q.dtype == np.int8 and k.dtype == np.int8 and v.dtype == np.int8
    n = q.shape[0]
    assert q.shape == (n, KD) and k.shape == (n, KD) and v.shape == (n, HD)
    assert 0 < kmul < 65536 and 0 <= ksh <= 31 and -16 <= osh <= 15 and 4 <= eb <= 12
    q64, k64, v64 = q.astype(I64), k.astype(I64), v.astype(I64)
    s = q64 @ k64.T                                              # [N, N], row = query
    assert int(np.abs(s).max()) <= (1 << 19)
    m = s.max(axis=1, keepdims=True)
    t = m - s
    assert int(t.min()) >= 0 and int(t.max()) < (1 << 20)
    p = t * I64(kmul)                                            # < 2^36
    u = np.minimum(p >> I64(ksh), I64(UMAX))
    f = u & I64((1 << FB) - 1)
    g = u >> I64(FB)
    she = I64(16 - eb) + g                                       # 16-EB .. 47-EB, always >= 1
    e = (LUT[f] + (I64(1) << (she - 1))) >> she
    e = np.where(g > eb + 1, I64(0), e)
    assert int(e.min()) >= 0 and int(e.max()) <= (1 << eb)
    z = e.sum(axis=1)                                            # [N]
    assert int(z.min()) >= (1 << eb) and int(z.max()) <= n * (1 << eb)
    a = e @ v64                                                  # [N, HD]
    assert int(np.abs(a).max()) <= n * (1 << (eb + 7))
    bl = bit_length_arr(z)
    r = np.minimum((I64(1) << (16 + bl)) // z, I64(RMAX))
    assert int(r.min()) >= 65536
    sho = np.minimum(16 + bl - I64(osh), I64(eb + 34))
    assert int(sho.min()) >= 1
    prod = a * r[:, None]                                        # |prod| < 2^(eb+16+9+17) <= 2^54 for N <= 512, eb <= 12
    assert int(np.abs(prod).max()) < (1 << 60)
    o = (prod + (I64(1) << (sho - 1))[:, None]) >> sho[:, None]
    o = np.clip(o, -128, 127).astype(np.int8)
    if trace is not None:
        trace.update(S=s, M=m[:, 0], U=u, E=e, Z=z, A=a, BL=bl, R=r, SH=sho)
    return o


def requant_v(v, vsh):
    assert -8 <= vsh <= 7
    v64 = v.astype(I64)
    if vsh >= 0:
        r = v64 << I64(vsh)
    else:
        r = (v64 + (I64(1) << I64(-vsh - 1))) >> I64(-vsh)
    return np.clip(r, -128, 127).astype(np.int8)


def split_heads(x, nh):
    """x int8 [N, nh*REC] -> (q [nh,N,KD], k [nh,N,KD], v [nh,N,HD])."""
    n = x.shape[0]
    assert x.dtype == np.int8 and x.shape == (n, nh * REC), x.shape
    t = x.reshape(n, nh, REC).transpose(1, 0, 2)
    return t[:, :, :KD], t[:, :, KD:2 * KD], t[:, :, 2 * KD:]


def attn_engine(x, nh, kmul, ksh, osh, vsh, eb, traces=None):
    """Whole block. x int8 [N, nh*REC]. Returns (o, w) int8 [N, nh*HD] each."""
    q, k, v = split_heads(x, nh)
    n = x.shape[0]
    o = np.zeros((n, nh, HD), dtype=np.int8)
    w = np.zeros((n, nh, HD), dtype=np.int8)
    for h in range(nh):
        tr = {} if traces is not None else None
        o[:, h, :] = attn_head(np.ascontiguousarray(q[h]), np.ascontiguousarray(k[h]),
                               np.ascontiguousarray(v[h]), kmul, ksh, osh, eb, tr)
        w[:, h, :] = requant_v(v[h], vsh)
        if traces is not None:
            traces.append(tr)
    return o.reshape(n, nh * HD), w.reshape(n, nh * HD)


# ----------------------------------------------------------------------------- slow reference
def attn_head_slow(q, k, v, kmul, ksh, osh, eb, rows):
    """Same definition with Python ints, one query at a time, for the queries in `rows`.
    Written from the docstring, not from attn_head(): an independent check."""
    n = len(q)
    ql = [[int(a) for a in row] for row in q]
    kl = [[int(a) for a in row] for row in k]
    vl = [[int(a) for a in row] for row in v]
    out = {}
    for i in rows:
        s = [sum(ql[i][d] * kl[j][d] for d in range(KD)) for j in range(n)]
        mx = max(s)
        e = []
        for j in range(n):
            t = mx - s[j]
            u = (t * kmul) >> ksh
            if u > UMAX:
                u = UMAX
            f, g = u & 255, u >> 8
            if g > eb + 1:
                e.append(0)
            else:
                sh = 16 - eb + g
                e.append((LUT_LIST[f] + (1 << (sh - 1))) >> sh)
        z = sum(e)
        bl = z.bit_length()
        r = min((1 << (16 + bl)) // z, RMAX)
        sh = min(16 + bl - osh, eb + 34)
        row = []
        for c in range(HD):
            a = sum(e[j] * vl[j][c] for j in range(n))
            y = (a * r + (1 << (sh - 1))) >> sh
            row.append(max(-128, min(127, y)))
        out[i] = row
    return out


# ----------------------------------------------------------------------------- float reference
def attn_float(xf, nh, scale):
    """Float64 attention on a float tensor [N, nh*REC]. Returns o float [N, nh*HD]."""
    n = xf.shape[0]
    t = xf.astype(np.float64).reshape(n, nh, REC).transpose(1, 0, 2)
    o = np.zeros((n, nh, HD))
    for h in range(nh):
        q, k, v = t[h, :, :KD], t[h, :, KD:2 * KD], t[h, :, 2 * KD:]
        s = (q @ k.T) * scale
        s = s - s.max(axis=1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(axis=1, keepdims=True)
        o[:, h, :] = p @ v
    return o.reshape(n, nh * HD)


def quant(xf, fp):
    """float -> INT8 at fix_point fp, round half up (vai_q_pytorch activation rounding)."""
    return np.clip(np.floor(xf.astype(np.float64) * 2.0 ** fp + 0.5), -128, 127).astype(np.int8)


def cosine(a, b):
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    den = math.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b) / den if den > 0 else 1.0


# ----------------------------------------------------------------------------- vector files
def words128(byte_arr):
    """int8/uint8 array (any shape, C order) -> list of 32-hex-digit strings, 16 bytes per
    word, byte 0 in bits [7:0] (AXI byte lane 0 = lowest address)."""
    b = np.ascontiguousarray(byte_arr).astype(np.int8).view(np.uint8).ravel()
    assert b.size % 16 == 0
    rows = b.reshape(-1, 16)[:, ::-1]
    return ["".join("%02x" % int(v) for v in row) for row in rows]


def checksum(o, w, nh):
    """CHK register: every W beat in the order the engine sends them (per head: the v
    pass-through of all tokens, then o of all tokens). chk = rotl32(chk,1) ^ fold32(beat)."""
    n = o.shape[0]
    ob = o.view(np.uint8).reshape(n, nh, HD)
    wb = w.view(np.uint8).reshape(n, nh, HD)
    chk = 0
    for h in range(nh):
        for arr in (wb, ob):
            for tok in range(n):
                rec = arr[tok, h]
                for b in range(HD // 16):
                    beat = rec[16 * b:16 * b + 16]
                    fold = 0
                    for wd in range(4):
                        fold ^= int(beat[4 * wd]) | (int(beat[4 * wd + 1]) << 8) | \
                                (int(beat[4 * wd + 2]) << 16) | (int(beat[4 * wd + 3]) << 24)
                    chk = (((chk << 1) | (chk >> 31)) & 0xFFFFFFFF) ^ fold
    return chk


CASE_IDS = {}                              # root -> {case name: index}


def case_id(root, name):
    ids = CASE_IDS.setdefault(root, {})
    if name not in ids:
        ids[name] = len(ids)
    return ids[name]


def write_case(root, name, x, nh, kmul, ksh, osh, vsh, eb, note="", with_trace=False):
    """Files of one case in <root>/c<index>/ : cfg.hex, in.hex, exp_o.hex, exp_v.hex, note.txt."""
    n = x.shape[0]
    traces = [] if with_trace else None
    o, w = attn_engine(x, nh, kmul, ksh, osh, vsh, eb, traces)
    d = os.path.join(root, "c%03d" % case_id(root, name))
    os.makedirs(d, exist_ok=True)
    chk = checksum(o, w, nh)
    cfg = [MAGIC, n, nh, kmul, ksh, osh & 0x1F, vsh & 0xF, eb, chk, n * nh * REC // 16, n * nh * HD // 16, 0]
    with open(os.path.join(d, "cfg.hex"), "w") as f:
        f.write("".join("%08x\n" % c for c in cfg))
    for fn, arr in (("in.hex", x), ("exp_o.hex", o), ("exp_v.hex", w)):
        with open(os.path.join(d, fn), "w") as f:
            f.write("\n".join(words128(arr)) + "\n")
    with open(os.path.join(d, "note.txt"), "w") as f:
        f.write("%s\n%s\nN=%d NH=%d KMUL=%d KSH=%d OSH=%d VSH=%d EB=%d CHK=%08x\n" % (name, note, n, nh, kmul, ksh, osh, vsh, eb, chk))
    if with_trace:
        with open(os.path.join(d, "trace.txt"), "w") as f:
            for h, tr in enumerate(traces):
                for i in range(min(n, 4)):
                    f.write("head %d query %d M=%d Z=%d BL=%d R=%d SH=%d\n" %
                            (h, i, tr["M"][i], tr["Z"][i], tr["BL"][i], tr["R"][i], tr["SH"][i]))
                    f.write("  S[0:8]=%s\n  U[0:8]=%s\n  E[0:8]=%s\n  A[0:8]=%s\n" %
                            (tr["S"][i, :8].tolist(), tr["U"][i, :8].tolist(), tr["E"][i, :8].tolist(), tr["A"][i, :8].tolist()))
    return o, w, chk


# ----------------------------------------------------------------------------- synthetic cases
def rnd_tensor(rng, n, nh, lo=-128, hi=127):
    return rng.integers(lo, hi + 1, size=(n, nh * REC), dtype=np.int64).astype(np.int8)


def gauss_tensor(rng, n, nh, sigma):
    return np.clip(np.round(rng.normal(0.0, sigma, size=(n, nh * REC))), -128, 127).astype(np.int8)


def synthetic_cases(seed=26):
    """(name, x, nh, kmul, ksh, osh, vsh, note, quick). Directed cases first: each one
    names the corner of the definition it exercises."""
    rng = np.random.Generator(np.random.PCG64(seed))
    cases = []
    km4, ks4 = kmul_ksh(32 ** -0.5, 4)
    km3, ks3 = kmul_ksh(32 ** -0.5, 3)
    km5, ks5 = kmul_ksh(32 ** -0.5, 5)
    km1, ks1 = kmul_ksh(32 ** -0.5, 1)
    km7, ks7 = kmul_ksh(32 ** -0.5, 7)

    def add(name, x, nh, kmul, ksh, osh, vsh, note, quick=True):
        cases.append((name, x, nh, kmul, ksh, osh, vsh, note, quick))

    add("q00_n8_h1_gauss", gauss_tensor(rng, 8, 1, 20), 1, km4, ks4, 0, 0, "small, one head, N = 2 batches")
    add("q01_n13_h2_gauss", gauss_tensor(rng, 13, 2, 24), 2, km4, ks4, 2, -1, "N not a multiple of Q_PAR, OSH > 0, VSH < 0")
    x = gauss_tensor(rng, 16, 2, 30)
    x.reshape(16, 2, REC)[:, :, :KD] = 0
    add("q02_n16_h2_qzero", x, 2, km4, ks4, 0, 0, "q = 0: every score ties, E = 2^EB everywhere, Z = 16*2^EB is a power of two (R clamp 131071)")
    add("q03_n20_h3_zero", np.zeros((20, 3 * REC), np.int8), 3, km4, ks4, 0, 0, "all-zero tensor, three heads")
    x = rnd_tensor(rng, 16, 2)
    add("q04_n16_h2_uniform_sat", x, 2, km1, ks1, 6, 3, "full-range uniform data, sharp softmax, o and v saturate (OSH 6, VSH 3)")
    x = np.where(rng.integers(0, 2, size=(12, 2 * REC)) > 0, 127, -128).astype(np.int8)
    add("q05_n12_h2_extremes", x, 2, km3, ks3, 1, 1, "only -128 / +127: extreme S, T, U saturation, accumulator bounds")
    add("q06_n1_h1", gauss_tensor(rng, 1, 1, 40), 1, km4, ks4, 0, 0, "N = 1")
    add("q07_n2_h1", gauss_tensor(rng, 2, 1, 40), 1, km4, ks4, 1, -2, "N = 2")
    add("q08_n3_h2", gauss_tensor(rng, 3, 2, 40), 2, km4, ks4, -1, 2, "N = 3, OSH < 0")
    add("q09_n5_h4", gauss_tensor(rng, 5, 4, 28), 4, km5, ks5, 3, 0, "N = 5, four heads")
    add("q10_n37_h4_soft", gauss_tensor(rng, 37, 4, 12), 4, km7, ks7, -3, -4, "soft attention (fq 7): nearly uniform weights, OSH -3, VSH -4")
    x = gauss_tensor(rng, 24, 2, 26)
    xr = x.reshape(24, 2, REC)
    xr[:, :, KD:2 * KD] = np.clip(xr[:, :, :KD].astype(np.int64) * 2, -128, 127)      # k = 2q: self-match dominates
    add("q11_n24_h2_peaky", x, 2, km3, ks3, 0, 1, "k = 2q: one dominant key per query, long tail of E = 0")
    x = gauss_tensor(rng, 32, 2, 18)
    xr = x.reshape(32, 2, REC)
    xr[0, :, KD:2 * KD] = np.sign(xr[:, :, :KD].astype(np.int64).sum(axis=0)).astype(np.int8) * 100
    add("q12_n32_h2_maxfirst", x, 2, km4, ks4, 1, 0, "key 0 built to give the largest score for most queries: maximum found at j = 0")
    x = gauss_tensor(rng, 32, 2, 18)
    xr = x.reshape(32, 2, REC)
    xr[31, :, KD:2 * KD] = np.sign(xr[:, :, :KD].astype(np.int64).sum(axis=0)).astype(np.int8) * 100
    add("q13_n32_h2_maxlast", x, 2, km4, ks4, 1, 0, "same with key N-1: maximum found at the last j")
    x = np.abs(gauss_tensor(rng, 20, 1, 30)).astype(np.int8)
    x.reshape(20, 1, REC)[:, :, KD:2 * KD] *= -1
    add("q14_n20_h1_negscores", x, 1, km4, ks4, 0, 0, "q > 0 and k < 0: every score negative (maximum register must not start at 0)")
    x = gauss_tensor(rng, 16, 1, 30)
    xr = x.reshape(16, 1, REC)
    xr[:, :, :KD] = 0
    xr[:, :, 2 * KD:] = -128
    add("q15_n16_h1_accmin", x, 1, km4, ks4, 0, 0, "q = 0, v = -128: A = -N*2^(EB+7), the most negative accumulator")
    xr = x.copy().reshape(16, 1, REC)
    xr[:, :, 2 * KD:] = 127
    add("q16_n16_h1_accmax", xr.reshape(16, REC), 1, km4, ks4, 0, 0, "q = 0, v = +127: the most positive accumulator")
    add("q17_n9_h2_ksh0", gauss_tensor(rng, 9, 2, 3), 2, 40000, 0, 0, 0, "KSH = 0 with small data: U saturates for every T >= 1")
    add("q18_n9_h2_ksh31", gauss_tensor(rng, 9, 2, 60), 2, 65535, 31, 0, 0, "KSH = 31: U stays below 32 for every T, nearly uniform weights")
    add("q19_n17_h2_osh15", gauss_tensor(rng, 17, 2, 2), 2, km4, ks4, 15, 7, "OSH = 15, VSH = 7 with small data")
    add("q20_n17_h2_oshm16", gauss_tensor(rng, 17, 2, 50), 2, km4, ks4, -16, -8, "OSH = -16, VSH = -8: everything rounds to 0 or -1")
    add("q21_n64_h2_gauss", gauss_tensor(rng, 64, 2, 22), 2, km4, ks4, 1, 0, "N = 64, 17 sweeps")
    # ---- full-size synthetic (not in the quick list)
    add("f00_n400_h2_gauss", gauss_tensor(rng, 400, 2, 22), 2, km4, ks4, 1, 0, "YOLO26n size, synthetic", False)
    add("f01_n400_h4_gauss", gauss_tensor(rng, 400, 4, 22), 4, km4, ks4, 1, 0, "YOLO26s/m size, synthetic", False)
    add("f02_n400_h2_uniform", rnd_tensor(rng, 400, 2), 2, km3, ks3, 2, 1, "full-range data at N = 400", False)
    x = gauss_tensor(rng, 512, 1, 30)
    xr = x.reshape(512, 1, REC)
    xr[:, :, :KD] = 0
    xr[:, :, 2 * KD:] = -128
    add("f03_n512_h1_accmin", x, 1, km4, ks4, 0, 0, "N = N_MAX = 512, q = 0, v = -128: accumulator and Z at their bounds", False)
    add("f04_n169_h2_gauss", gauss_tensor(rng, 169, 2, 22), 2, km4, ks4, 1, 0, "13 x 13 tokens (416 px input)", False)
    add("f05_n509_h2_gauss", gauss_tensor(rng, 509, 2, 22), 2, km4, ks4, 1, 0, "N = 509: last batch has one valid lane", False)
    return cases


# ----------------------------------------------------------------------------- selftest
def selftest(ebs=(8, 10)):
    t0 = time.time()
    rng = np.random.Generator(np.random.PCG64(7))
    nchk = 0
    for (name, x, nh, kmul, ksh, osh, vsh, note, quick) in synthetic_cases():
        n = x.shape[0]
        for eb in ebs:
            o, w = attn_engine(x, nh, kmul, ksh, osh, vsh, eb)
            q, k, v = split_heads(x, nh)
            rows = list(range(n)) if n <= 64 else sorted(set([0, 1, n - 1] + [int(r) for r in rng.integers(0, n, 3)]))
            for h in range(nh):
                ref = attn_head_slow(q[h], k[h], v[h], kmul, ksh, osh, eb, rows)
                for i in rows:
                    got = o.reshape(n, nh, HD)[i, h].tolist()
                    assert got == ref[i], "SELFTEST MISMATCH case %s eb %d head %d query %d\n got %s\n ref %s" % (name, eb, h, i, got, ref[i])
                    nchk += 1
            # v pass-through against a direct Python loop
            for tok in (0, n - 1):
                for c in (0, HD - 1):
                    vv = int(v[nh - 1][tok, c])
                    r = (vv << vsh) if vsh >= 0 else ((vv + (1 << (-vsh - 1))) >> (-vsh))
                    assert int(w.reshape(n, nh, HD)[tok, nh - 1, c]) == max(-128, min(127, r))
    # softmax sanity against float on a moderate case (not bit-exact: bounded error)
    x = gauss_tensor(rng, 100, 2, 22)
    kmul, ksh = kmul_ksh(32 ** -0.5, 4)
    for eb in ebs:
        o, _ = attn_engine(x, 2, kmul, ksh, 0, 0, eb)
        of = attn_float(x.astype(np.float64) / 16.0, 2, 32 ** -0.5) * 16.0
        err = float(np.abs(o.astype(np.float64) - of).max())
        assert err < 16.0, "integer softmax is far from float: max err %.3f LSB at EB %d" % (err, eb)
        print("SELFTEST float_sanity eb=%d max_err=%.3f LSB cos=%.6f" % (eb, err, cosine(o, of)))
    print("SELFTEST_OK queries_checked=%d seconds=%.1f LUT[0]=%d LUT[128]=%d LUT[255]=%d" %
          (nchk, time.time() - t0, LUT_LIST[0], LUT_LIST[128], LUT_LIST[255]), flush=True)


# ----------------------------------------------------------------------------- RTL table
def write_rtl_lut(path):
    lines = ["`timescale 1ns/1ps",
             "// y26_exp_lut.v -- GENERATED by golden/attn_golden.py (do not edit by hand).",
             "// y = round(2^16 * 2^(-f/256)), f = 0..255. Exact integer construction, see exp_lut().",
             "// sha256 of the 256 decimal values joined by commas: %s" %
             hashlib.sha256(",".join(str(v) for v in LUT_LIST).encode()).hexdigest(),
             "module y26_exp_lut (",
             "    input  wire [7:0]  f,",
             "    output wire [16:0] y",
             ");",
             "    function [16:0] tbl;",
             "        input [7:0] a;",
             "        begin",
             "            case (a)"]
    for f, v in enumerate(LUT_LIST):
        lines.append("                8'd%d: tbl = 17'd%d;" % (f, v))
    lines += ["                default: tbl = 17'd0;",
              "            endcase",
              "        end",
              "    endfunction",
              "    assign y = tbl(f);",
              "endmodule", ""]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        fh.write("\n".join(lines))
    print("RTL_LUT_WRITTEN", path)


# ----------------------------------------------------------------------------- real tensors
def real_cases(npz_paths, ebs, out_root, metrics, n_vec):
    """Real qkv tensors captured by extract_real.py: write vectors and measure the integer
    attention against the float attention."""
    lists = {eb: [] for eb in ebs}
    for path in npz_paths:
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        size = meta["size"]
        for blk in meta["blocks"]:
            bi, nh, scale = blk["index"], blk["heads"], blk["scale"]
            assert blk["key_dim"] == KD and blk["head_dim"] == HD, "engine is built for key_dim 32, head_dim 64"
            xs = z["qkv_b%d" % bi]                                  # [K, N, nh*REC] float32
            for rule in ("mse", "noclip"):
                fq, fo, fv = blk["fq_" + rule], blk["fo_" + rule], blk["fv_" + rule]
                kmul, ksh = kmul_ksh(scale, fq)
                osh, vsh = fo - fq, fv - fq
                for ki in range(xs.shape[0]):
                    xf = xs[ki].astype(np.float64)
                    xi = quant(xf, fq)
                    of_float_in = attn_float(xf, nh, scale)                         # float attention, float input
                    of_same_in = attn_float(xi.astype(np.float64) * 2.0 ** -fq, nh, scale)   # float attention, INT8 input
                    ideal = quant(of_same_in, fo)                                   # best INT8 output for this input
                    for eb in sorted(set(list(ebs) + [6, 8, 10, 12])):
                        o, w = attn_engine(xi, nh, kmul, ksh, osh, vsh, eb)
                        od = o.astype(np.float64)
                        row = dict(size=size, block=bi, image=ki, rule=rule, eb=eb, fq=fq, fo=fo, fv=fv,
                                   kmul=kmul, ksh=ksh, osh=osh, vsh=vsh, heads=nh, tokens=int(xi.shape[0]),
                                   max_err_lsb_vs_float_same_input=float(np.abs(od - of_same_in * 2.0 ** fo).max()),
                                   mean_err_lsb_vs_float_same_input=float(np.abs(od - of_same_in * 2.0 ** fo).mean()),
                                   max_diff_lsb_vs_ideal_int8=int(np.abs(o.astype(np.int64) - ideal.astype(np.int64)).max()),
                                   frac_equal_ideal_int8=float((o == ideal).mean()),
                                   cos_vs_float_same_input=cosine(od, of_same_in),
                                   max_err_lsb_vs_float_float_input=float(np.abs(od - of_float_in * 2.0 ** fo).max()),
                                   mean_err_lsb_vs_float_float_input=float(np.abs(od - of_float_in * 2.0 ** fo).mean()),
                                   cos_vs_float_float_input=cosine(od, of_float_in),
                                   out_absmax=int(np.abs(o.astype(np.int64)).max()),
                                   in_clipped_frac=float((np.abs(xi.astype(np.int64)) >= 127).mean()))
                        metrics.append(row)
                        if eb in ebs and rule == "mse" and ki < n_vec:
                            name = "r_%s_b%d_i%d" % (size, bi, ki)
                            write_case(os.path.join(out_root, "eb%d" % eb), name, xi, nh, kmul, ksh, osh, vsh, eb,
                                       note="real qkv tensor: yolo26%s block %d image %s, fq %d fo %d fv %d (rule mse)" %
                                            (size, bi, meta["vec_images"][ki], fq, fo, fv))
                            lists[eb].append(name)
        print("REAL_DONE", path, flush=True)
    return lists


def summarize(metrics):
    """Per (size, rule, eb): worst case over blocks and images."""
    out = []
    keys = sorted({(m["size"], m["rule"], m["eb"]) for m in metrics})
    for size, rule, eb in keys:
        rows = [m for m in metrics if (m["size"], m["rule"], m["eb"]) == (size, rule, eb)]
        out.append(dict(size=size, rule=rule, eb=eb, cases=len(rows),
                        max_err_lsb_same_input=max(r["max_err_lsb_vs_float_same_input"] for r in rows),
                        mean_err_lsb_same_input=float(np.mean([r["mean_err_lsb_vs_float_same_input"] for r in rows])),
                        max_diff_vs_ideal_int8=max(r["max_diff_lsb_vs_ideal_int8"] for r in rows),
                        min_frac_equal_ideal=min(r["frac_equal_ideal_int8"] for r in rows),
                        min_cos_same_input=min(r["cos_vs_float_same_input"] for r in rows),
                        max_err_lsb_float_input=max(r["max_err_lsb_vs_float_float_input"] for r in rows),
                        mean_err_lsb_float_input=float(np.mean([r["mean_err_lsb_vs_float_float_input"] for r in rows])),
                        min_cos_float_input=min(r["cos_vs_float_float_input"] for r in rows)))
    return out


def sha256_tree(root, out_file):
    rows = []
    for dp, dn, fn in os.walk(root):
        dn.sort()
        for f in sorted(fn):
            p = os.path.join(dp, f)
            if os.path.abspath(p) == os.path.abspath(out_file):
                continue
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for blk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(blk)
            rows.append("%s  %s" % (h.hexdigest(), os.path.relpath(p, root)))
    with open(out_file, "w") as fh:
        fh.write("\n".join(rows) + "\n")
    return len(rows)


def write_list(root, list_name, names):
    """<root>/list_<name>.hex, read by tb_y26_attn.sv with $readmemh: word 0 = number of
    entries, then three words per entry: mode (0 = run, 1 = soft reset after <arg> cycles and
    run again), case index, arg. A readable copy goes to list_<name>.txt."""
    rows = []
    for nm in names:
        mode, name, arg = (1, nm[1], nm[2]) if isinstance(nm, tuple) else (0, nm, 0)
        rows.append((mode, case_id(root, name), arg, name))
    with open(os.path.join(root, "list_%s.hex" % list_name), "w") as f:
        f.write("%08x\n" % len(rows))
        for mode, cid, arg, name in rows:
            f.write("%08x\n%08x\n%08x\n" % (mode, cid, arg))
    with open(os.path.join(root, "list_%s.txt" % list_name), "w") as f:
        f.write("%d entries: mode case_index arg name\n" % len(rows))
        for mode, cid, arg, name in rows:
            f.write("%d c%03d %d %s\n" % (mode, cid, arg, name))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true", help="only run the self-test")
    ap.add_argument("--out", default="vectors", help="vector root (one sub-tree per EB)")
    ap.add_argument("--rtl_out", default="", help="folder for the generated y26_exp_lut.v")
    ap.add_argument("--ebs", default="8,10", help="EB values for which vectors are written")
    ap.add_argument("--real", nargs="*", default=[], help="npz files from extract_real.py")
    ap.add_argument("--n_vec", type=int, default=4, help="real images per block written as vectors")
    args = ap.parse_args()
    ebs = [int(e) for e in args.ebs.split(",")]
    print("ATTN_GOLDEN numpy=%s python=%s threads_env=%s" %
          (np.__version__, sys.version.split()[0], os.environ.get("OMP_NUM_THREADS", "unset")), flush=True)
    selftest(tuple(ebs))
    if args.selftest:
        return
    if args.rtl_out:
        write_rtl_lut(os.path.join(args.rtl_out, "y26_exp_lut.v"))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "exp_lut.txt"), "w") as f:
        f.write("\n".join(str(v) for v in LUT_LIST) + "\n")
    t0 = time.time()
    quick = {eb: [] for eb in ebs}
    full = {eb: [] for eb in ebs}
    for (name, x, nh, kmul, ksh, osh, vsh, note, is_quick) in synthetic_cases():
        for eb in ebs:
            write_case(os.path.join(args.out, "eb%d" % eb), name, x, nh, kmul, ksh, osh, vsh, eb, note, with_trace=is_quick)
            (quick if is_quick else full)[eb].append(name)
    print("SYNTHETIC_DONE cases=%d seconds=%.1f" % (len(quick[ebs[0]]) + len(full[ebs[0]]), time.time() - t0), flush=True)
    metrics = []
    real = real_cases(args.real, ebs, args.out, metrics, args.n_vec) if args.real else {eb: [] for eb in ebs}
    for eb in ebs:
        root = os.path.join(args.out, "eb%d" % eb)
        # quick list: every directed case, plus two soft-reset entries
        qn = list(quick[eb]) + [("S", "q01_n13_h2_gauss", 150), ("S", "q21_n64_h2_gauss", 2500)]
        write_list(root, "quick", qn)
        write_list(root, "full", list(quick[eb]) + full[eb] + real[eb] + [("S", "f00_n400_h2_gauss", 30000)])
        write_list(root, "real", real[eb])
        with open(os.path.join(root, "index.txt"), "w") as f:
            for name, cid in sorted(CASE_IDS[root].items(), key=lambda kv: kv[1]):
                f.write("c%03d %s\n" % (cid, name))
    if metrics:
        summ = summarize(metrics)
        with open(os.path.join(args.out, "metrics.json"), "w") as f:
            json.dump(dict(rows=metrics, summary=summ), f, indent=1)
        print("METRICS size rule eb | max_err_LSB(same input) mean_err ideal_max_diff frac_equal min_cos | max_err_LSB(float input) mean_err min_cos")
        for s in summ:
            print("METRICS %s %-6s %2d | %7.3f %7.4f %3d %7.4f %.6f | %7.3f %7.4f %.6f" %
                  (s["size"], s["rule"], s["eb"], s["max_err_lsb_same_input"], s["mean_err_lsb_same_input"],
                   s["max_diff_vs_ideal_int8"], s["min_frac_equal_ideal"], s["min_cos_same_input"],
                   s["max_err_lsb_float_input"], s["mean_err_lsb_float_input"], s["min_cos_float_input"]))
    nfiles = sha256_tree(args.out, os.path.join(args.out, "SHA256SUMS.txt"))
    print("GOLDEN_DONE files=%d out=%s seconds=%.1f" % (nfiles, os.path.abspath(args.out), time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
