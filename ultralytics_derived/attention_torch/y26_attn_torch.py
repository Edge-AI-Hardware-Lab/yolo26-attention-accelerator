#!/usr/bin/env python3
# y26_attn_torch.py -- Torch port of the engine's integer attention plus helpers for capturing tensors and patching Ultralytics' Attention.forward.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
import math
import os
import sys
import zipfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import attn_golden as ag  # noqa: E402

KD, HD, REC, FB = ag.KD, ag.HD, ag.REC, ag.FB
LUT_T = torch.tensor(ag.LUT_LIST, dtype=torch.int64)


# ----------------------------------------------------------------------------- images
def zip_blobs(zpath, n, skip=0):
    """First n jpg entries (sorted by name, after `skip`) of a COCO zip, read-only."""
    with zipfile.ZipFile(zpath, "r") as zf:
        names = sorted(x for x in zf.namelist() if x.lower().endswith(".jpg"))[skip:skip + n]
        return [(nm, zf.read(nm)) for nm in names]


def to_batch(yc, blobs, imgsz=640):
    """Same preprocessing as harness/eval_coco.py: BGR decode, letterbox to a 640 square
    (y26_common.letterbox), RGB, CHW, /255."""
    import cv2
    arrs = []
    for nm, b in blobs:
        im = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
        assert im is not None, nm
        lb, _, _ = yc.letterbox(im, imgsz)
        arrs.append(np.ascontiguousarray(lb[:, :, ::-1].transpose(2, 0, 1)))
    return torch.from_numpy(np.stack(arrs)).float().div_(255.0)


# ----------------------------------------------------------------------------- float pieces
def float_core(qkv, nh, scale):
    """ultralytics Attention.forward between the qkv conv and '+ pe(v)'.
    qkv [B, nh*REC, H, W] -> o [B, nh*HD, H, W], v [B, nh*HD, H, W]."""
    B, C, H, W = qkv.shape
    assert C == nh * REC, (C, nh)
    N = H * W
    q, k, v = qkv.reshape(B, nh, REC, N).split([KD, KD, HD], dim=2)
    attn = ((q.transpose(-2, -1) @ k) * scale).softmax(dim=-1)
    o = v @ attn.transpose(-2, -1)
    return o.reshape(B, nh * HD, H, W), v.reshape(B, nh * HD, H, W)


def quant_t(x, fp):
    """float -> integer grid at fix_point fp (round half up, clip to INT8), as int64."""
    return torch.clamp(torch.floor(x.double() * (2.0 ** fp) + 0.5), -128, 127).long()


def choose_fp(x, rule="mse"):
    """Power-of-two fix_point for a float tensor. 'noclip': the largest fp that does not clip
    the absolute maximum. 'mse': the fp in [noclip, noclip+3] with the smallest mean squared
    quantisation error (the kind of search vai_q_pytorch does)."""
    amax = float(x.abs().max())
    fp0 = int(math.floor(math.log2(127.0 / amax))) if amax > 0 else 7
    if rule == "noclip":
        return fp0
    best, best_fp = None, fp0
    xd = x.double()
    for fp in range(fp0, fp0 + 4):
        s = 2.0 ** fp
        err = float(((torch.clamp(torch.floor(xd * s + 0.5), -128, 127) / s - xd) ** 2).mean())
        if best is None or err < best:
            best, best_fp = err, fp
    return best_fp


# ----------------------------------------------------------------------------- integer core
def bit_length_t(z):
    bl = torch.zeros_like(z)
    for b in range(40):
        bl += (z >= (1 << b)).long()
    return bl


def int_core(qi, nh, kmul, ksh, osh, vsh, eb):
    """qi int64 [B, nh*REC, H, W] holding INT8 values. Returns (o, w) int64 [B, nh*HD, H, W].
    Line by line the definition of attn_golden.attn_head / requant_v."""
    B, C, H, W = qi.shape
    assert C == nh * REC
    N = H * W
    q, k, v = qi.reshape(B, nh, REC, N).split([KD, KD, HD], dim=2)
    s = (q.double().transpose(-2, -1) @ k.double()).round().long()          # [B, nh, N(i), N(j)]
    t = s.amax(dim=-1, keepdim=True) - s
    u = torch.clamp((t * kmul) >> ksh, max=ag.UMAX)
    f = u & ((1 << FB) - 1)
    g = u >> FB
    she = (16 - eb) + g
    e = (LUT_T.to(qi.device)[f] + (torch.ones_like(she) << (she - 1))) >> she
    e = torch.where(g > eb + 1, torch.zeros_like(e), e)
    z = e.sum(dim=-1)                                                       # [B, nh, N]
    a = (e.double() @ v.double().transpose(-2, -1)).round().long()          # [B, nh, N(i), HD]
    bl = bit_length_t(z)
    r = torch.clamp((torch.ones_like(z) << (16 + bl)) // z, max=ag.RMAX)
    sho = torch.clamp(16 + bl - osh, max=eb + 34)
    o = (a * r.unsqueeze(-1) + (torch.ones_like(sho) << (sho - 1)).unsqueeze(-1)) >> sho.unsqueeze(-1)
    o = torch.clamp(o, -128, 127).permute(0, 1, 3, 2).reshape(B, nh * HD, H, W)
    if vsh >= 0:
        w = v << vsh
    else:
        w = (v + (1 << (-vsh - 1))) >> (-vsh)
    w = torch.clamp(w, -128, 127).reshape(B, nh * HD, H, W)
    return o, w


def check_against_golden(ebs=(8, 10), seed=11):
    """The torch port must equal the numpy definition bit for bit. Raises on any difference."""
    rng = np.random.Generator(np.random.PCG64(seed))
    n_ok = 0
    for (hh, ww, nh, sigma, fq, osh, vsh) in [(4, 5, 2, 22, 4, 1, 0), (7, 7, 4, 30, 3, 2, -1), (20, 20, 2, 20, 4, 0, 1),
                                               (20, 20, 4, 26, 5, 3, 0), (3, 3, 1, 60, 2, -2, 2)]:
        n = hh * ww
        x = np.clip(np.round(rng.normal(0, sigma, size=(n, nh * REC))), -128, 127).astype(np.int8)
        kmul, ksh = ag.kmul_ksh(KD ** -0.5, fq)
        for eb in ebs:
            o_np, w_np = ag.attn_engine(x, nh, kmul, ksh, osh, vsh, eb)
            # token-major [N, C] -> NCHW [1, C, H, W]
            xt = torch.from_numpy(x.astype(np.int64)).reshape(hh, ww, nh * REC).permute(2, 0, 1).unsqueeze(0)
            o_t, w_t = int_core(xt, nh, kmul, ksh, osh, vsh, eb)
            o_t = o_t[0].permute(1, 2, 0).reshape(n, nh * HD).numpy().astype(np.int8)
            w_t = w_t[0].permute(1, 2, 0).reshape(n, nh * HD).numpy().astype(np.int8)
            if not (np.array_equal(o_np, o_t) and np.array_equal(w_np, w_t)):
                raise AssertionError("torch port differs from attn_golden: N=%d nh=%d eb=%d, %d o bytes, %d v bytes" %
                                     (n, nh, eb, int((o_np != o_t).sum()), int((w_np != w_t).sum())))
            n_ok += 1
    print("TORCH_PORT_EQUALS_GOLDEN cases=%d" % n_ok, flush=True)


# ----------------------------------------------------------------------------- model helpers
def attention_modules(net):
    """The Attention modules of an Ultralytics model in forward order (layer 10, then 22)."""
    mods = [m for m in net.modules() if type(m).__name__ == "Attention"]
    assert len(mods) >= 1, "no Attention module found"
    for m in mods:
        assert int(m.key_dim) == KD and int(m.head_dim) == HD, \
            "engine is built for key_dim 32 / head_dim 64, found %d / %d" % (m.key_dim, m.head_dim)
    return mods


def calibrate(net, batches):
    """Static fix_points per attention block from float statistics over `batches` (list of
    image tensors): fq (qkv tensor), fo (attention output), fv (v slice), for both rules."""
    mods = attention_modules(net)
    store = [[] for _ in mods]
    hooks = [m.qkv.register_forward_hook(lambda mod, inp, out, i=i: store[i].append(out.detach().float().cpu()))
             for i, m in enumerate(mods)]
    with torch.no_grad():
        for x in batches:
            net(x)
    for h in hooks:
        h.remove()
    cfg = []
    for i, m in enumerate(mods):
        qkv = torch.cat(store[i], 0)
        nh, scale = int(m.num_heads), float(m.scale)
        o, v = float_core(qkv.double(), nh, scale)
        c = dict(index=i, heads=nh, key_dim=int(m.key_dim), head_dim=int(m.head_dim), scale=scale,
                 tokens=int(qkv.shape[2] * qkv.shape[3]), grid=[int(qkv.shape[2]), int(qkv.shape[3])],
                 qkv_channels=int(qkv.shape[1]), calib_images=int(qkv.shape[0]),
                 qkv_absmax=float(qkv.abs().max()), o_absmax=float(o.abs().max()), v_absmax=float(v.abs().max()))
        for rule in ("mse", "noclip"):
            c["fq_" + rule] = choose_fp(qkv, rule)
            c["fo_" + rule] = choose_fp(o, rule)
            c["fv_" + rule] = choose_fp(v, rule)
        cfg.append(c)
    return cfg
