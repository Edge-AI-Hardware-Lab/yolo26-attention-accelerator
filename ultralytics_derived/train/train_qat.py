#!/usr/bin/env python3
# train_qat.py -- Fine-tuning, PTQ, QAT, export and compile of the YOLO26 split model (DPU graphs around the INT8 attention engine) and of the approximated-attention model.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
usage: train_qat.py --mode selftest|fp32|ptq|qat|export|compile ...   (python3 train_qat.py --help lists the options)
"""
import argparse
import contextlib
import copy
import glob
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
DPU_LEAKY_SLOPE = 26.0 / 256.0          # the only LeakyReLU slope the DPUCZDX8G implements
assert DPU_LEAKY_SLOPE == 0.1015625     # exact in binary; the value nndct writes into the xmodel
DPU_TARGETS = {"B4096": "DPUCZDX8G_ISA1_B4096", "B3136": "DPUCZDX8G_ISA1_B3136",
               "B2304": "DPUCZDX8G_ISA1_B2304", "B1600": "DPUCZDX8G_ISA1_B1600",
               "B1152": "DPUCZDX8G_ISA1_B1152", "B512": "DPUCZDX8G_ISA1_B512"}


def log(*a):
    print(*a, flush=True)


def _md5(path):
    if not path or not os.path.isfile(path):
        return ""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


# ============================================================================ nndct process rules
# Read from the vai_q_pytorch 3.5 source; each one silently gives
# a wrong model or a "successful" empty job when ignored:
#  1. nndct reports many errors with sys.exit(), and a node-name mismatch of quant_info.json
#     with sys.exit(0) (quant_config_imp.load_quant_config). nndct_call() turns every
#     SystemExit into a RuntimeError, so a batch job cannot end with rc 0 and no result.
#  2. There is ONE process-global quantizer (GLOBAL_MAP[QUANTIZER] = the last one built).
#     Every quantized op asks it at FORWARD time whether and how to quantize its weights and
#     its activation (nndct_shared.quantization.utils.quantize_tensors), and dump_xmodel()
#     exports it. With the four graphs of the split model alive in one process, SegA/SegB/SegC
#     would run with SegH's quantizer, which knows none of their tensors: they would run in
#     FLOAT (an INT8 mAP close to FP32, and wrong), and --seg SegA would export SegH.
#     QGraph / activate_quantizer() select the right quantizer before every forward and export.
#  3. QatProcessor keeps its calibration file in ./.vai_qat relative to the CURRENT directory
#     and reads it back in to_deployable(). Four processors in one directory overwrite each
#     other. in_dir() gives each graph its own work folder.
@contextlib.contextmanager
def nndct_call(what):
    try:
        yield
    except SystemExit as e:
        raise RuntimeError("nndct stopped the process during '%s' (sys.exit(%r)); the [VAIQ_ERROR] "
                           "line above this traceback says why" % (what, e.code))


@contextlib.contextmanager
def in_dir(path):
    os.makedirs(path, exist_ok=True)
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def activate_quantizer(quantizer):
    from nndct_shared.base import GLOBAL_MAP, NNDCT_KEYS
    GLOBAL_MAP.set_map(NNDCT_KEYS.QUANTIZER, quantizer)
    GLOBAL_MAP.set_map(NNDCT_KEYS.QUANT_MODE, quantizer.quant_mode)


class QGraph(nn.Module):
    """An nndct calib/test-mode quant model together with ITS quantizer (rule 2 above)."""

    def __init__(self, qm, quantizer):
        super().__init__()
        self.qm = qm
        self._q = [quantizer]                    # in a list: not a Module, not part of state_dict

    @property
    def quantizer(self):
        return self._q[0]

    def forward(self, *a):
        activate_quantizer(self._q[0])
        return self.qm(*a)


# ============================================================================ activations
def make_act(name):
    if name == "relu":
        return nn.ReLU(inplace=False)
    if name == "leaky":
        return nn.LeakyReLU(DPU_LEAKY_SLOPE, inplace=False)
    if name == "hswish":
        return nn.Hardswish(inplace=False)
    if name == "relu6":
        return nn.ReLU6(inplace=False)
    if name == "silu":
        return nn.SiLU(inplace=False)
    raise ValueError("unknown activation %r" % name)


_ACT_TYPES = (nn.SiLU, nn.ReLU, nn.LeakyReLU, nn.Hardswish, nn.ReLU6)


def _is_depthwise(parent):
    c = getattr(parent, "conv", None)
    return isinstance(c, nn.Conv2d) and c.groups > 1 and c.groups == c.in_channels


def swap_activation(model, name):
    """Replace every conv activation by a FRESH instance of the DPU-native `name`.
    Ultralytics shares one nn.SiLU object between all Conv modules (Conv.default_act);
    a fresh instance per site is required by the nndct QAT 'no reused module' rule.
    Only attributes called `act` and any nn.SiLU are touched. Returns the swap count.

    "leaky" = LeakyReLU(26/256) after every regular conv and ReLU after every DEPTHWISE conv.
    vai_c_xir puts a depthwise conv
    followed by LeakyReLU on the CPU ("DPU does not support activation type: LEAKYRELU"), and
    the six depthwise convs of the YOLO26 class head then cut SegH into 9 DPU subgraphs.
    "leaky_all" = LeakyReLU everywhere: NOT deployable, kept only to load and score the
    checkpoints trained before this was known."""
    n = ndw = 0
    for parent in list(model.modules()):
        for cname, child in list(parent.named_children()):
            if isinstance(child, nn.SiLU) or (cname == "act" and isinstance(child, _ACT_TYPES)):
                use = name
                if name == "leaky" and cname == "act" and _is_depthwise(parent):
                    use, ndw = "relu", ndw + 1
                setattr(parent, cname, make_act("leaky" if use == "leaky_all" else use))
                n += 1
    left = sum(1 for m in model.modules() if isinstance(m, nn.SiLU))
    assert name == "silu" or left == 0, "%d SiLU left after the activation swap" % left
    if name == "leaky":
        log("ACT_SWAP leaky: %d LeakyReLU(26/256) + %d ReLU after depthwise convs" % (n - ndw, ndw))
    return n


# ============================================================================ model building
def _state_dict_of(obj):
    if isinstance(obj, dict):
        for key in ("ema_state", "ema", "model", "state_dict"):
            if key in obj and obj[key] is not None:
                v = obj[key]
                return v.float().state_dict() if hasattr(v, "state_dict") else v
        return obj
    return obj.state_dict()


def yaml_nc(data):
    """Number of classes of an Ultralytics dataset yaml file (0 when `data` is not a readable yaml file)."""
    try:
        import yaml
        with open(data) as f:
            d = yaml.safe_load(f)
        names = d.get("names")
        return len(names) if names else int(d.get("nc", 0))
    except Exception:
        return 0


def with_nc(net, nc):
    """The stock network with a head for `nc` classes (used for Pascal VOC / KITTI), built the way
    Ultralytics builds it when a pretrained model is trained on a dataset with another class count
    (DetectionTrainer.get_model): DetectionModel(yaml of the checkpoint, nc=nc), then .load(checkpoint), which
    copies every tensor whose name and shape agree. For YOLO26s only the last 1x1 class convs (cv3 and
    one2one_cv3, 3 scales each) change shape and start from Ultralytics' own initialisation."""
    from ultralytics.nn.tasks import DetectionModel
    new = DetectionModel(copy.deepcopy(net.yaml), ch=3, nc=int(nc), verbose=False)
    old_sd, new_sd0 = net.state_dict(), new.state_dict()
    fresh = sorted(k for k, v in new_sd0.items() if k not in old_sd or old_sd[k].shape != v.shape)
    new.load(net)
    new_sd = new.state_dict()
    same = sum(1 for k, v in new_sd.items() if k not in fresh and torch.equal(v, old_sd[k]))
    assert same == len(new_sd) - len(fresh), "head rebuild: %d of %d transferable tensors differ from the stock " \
        "checkpoint" % (len(new_sd) - len(fresh) - same, len(new_sd) - len(fresh))
    assert int(new.model[-1].nc) == int(nc)
    log("HEAD_NC %d -> %d classes: %d tensors copied from the stock checkpoint, %d new (%s)" %
        (int(net.model[-1].nc), int(nc), same, len(fresh), ", ".join(fresh[:12]) + (" ..." if len(fresh) > 12 else "")))
    return new.float()


def build_float_model(variant, base, ckpt="", act="leaky", dpu_block_dir="", fuse=True, nc=0):
    """YOLO(base) -> [surrogate surgery] -> activation swap -> load ckpt -> [fuse].
    Order matters: the checkpoint is loaded AFTER surgery + swap and BEFORE
    fuse(), because fuse() folds BN and changes the keys.
    nc: classes of the head. 0 (default) or the class count of `base` = the stock network, untouched."""
    from ultralytics import YOLO
    net = YOLO(base).model.float()
    if nc and int(nc) != int(net.model[-1].nc):
        net = with_nc(net, nc)
    if variant == "surrogate":
        assert dpu_block_dir, "--dpu_block_dir (folder holding dpu_block_v2.py) is required"
        if dpu_block_dir not in sys.path:
            sys.path.insert(0, dpu_block_dir)
        import dpu_block_v2
        nconv = dpu_block_v2.convert_attention(net, verbose=False)
        assert nconv == 2, "expected 2 attention blocks, converted %d" % nconv
    nsw = swap_activation(net, act)
    if ckpt:
        sd = _state_dict_of(torch.load(ckpt, map_location="cpu", weights_only=False))
        sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
        miss, unexp = net.load_state_dict(sd, strict=False)
        assert len(miss) == 0 and len(unexp) == 0, \
            "checkpoint does not match the built model: missing %s unexpected %s" % (list(miss)[:5], list(unexp)[:5])
    net.eval()
    if fuse:
        net.fuse(verbose=False)
    head = net.model[-1]
    assert hasattr(head, "one2one_cv2") and hasattr(head, "one2one_cv3"), "no NMS-free (one2one) head"
    assert int(getattr(head, "reg_max", 1)) == 1, "decode assumes reg_max = 1 (YOLO26)"
    log("BUILT variant=%s act=%s swaps=%d ckpt=%s fused=%s keys=%d" %
        (variant, act, nsw, os.path.basename(ckpt) if ckpt else "-", fuse, len(net.state_dict())))
    return net


def _refs(layer, i):
    f = layer.f
    f = [f] if isinstance(f, int) else list(f)
    return [(i - 1 if j == -1 else j) for j in f]


def _route(layer, i, y):
    f = layer.f
    if isinstance(f, int):
        return y[i - 1] if f == -1 else y[f]
    return [(y[i - 1] if j == -1 else y[j]) for j in f]


class RawNet(nn.Module):
    """Original Ultralytics modules, float. Returns ([(box, cls)] x3, [P3, P4, P5]).
    This is the FP32 scoring path of eval_coco.py and the frozen QAT teacher."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.L = net.model
        self.n = len(self.L) - 1
        self.head = self.L[-1]

    def forward(self, img):
        y = []
        for i in range(self.n):
            x = img if i == 0 else _route(self.L[i], i, y)
            y.append(self.L[i](x))
        feats = [y[j] for j in _refs(self.head, self.n)]
        outs = [(self.head.one2one_cv2[i](feats[i]), self.head.one2one_cv3[i](feats[i]))
                for i in range(self.head.nl)]
        return outs, feats


# ============================================================================ QAT-safe graph pieces
def _nf():
    # v3.5 source: functional.Add()(a, b), functional.Cat()(list, dim), functional.Mul()(a, b).
    # QAT accepts a quantized add / concat only when the op is exactly one of these classes.
    from pytorch_nndct.nn.modules import functional as nf
    return nf


class Add(nn.Module):
    def __init__(self, q):
        super().__init__()
        self.op = _nf().Add() if q else None

    def forward(self, a, b):
        return self.op(a, b) if self.op is not None else a + b


class Mul(nn.Module):
    def __init__(self, q):
        super().__init__()
        self.op = _nf().Mul() if q else None

    def forward(self, a, b):
        return self.op(a, b) if self.op is not None else a * b


class Cat(nn.Module):
    def __init__(self, q):
        super().__init__()
        self.op = _nf().Cat() if q else None

    def forward(self, xs):
        return self.op(list(xs), 1) if self.op is not None else torch.cat(list(xs), 1)


def _stub(q, kind):
    if not q:
        return nn.Identity()
    from pytorch_nndct.nn import QuantStub, DeQuantStub
    return QuantStub() if kind == "q" else DeQuantStub()


class QBottleneck(nn.Module):
    def __init__(self, m, q):
        super().__init__()
        self.cv1, self.cv2, self.has_add = m.cv1, m.cv2, bool(m.add)
        self.skip = Add(q)

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return self.skip(x, y) if self.has_add else y


class QC3k(nn.Module):
    def __init__(self, m, q):
        super().__init__()
        self.cv1, self.cv2, self.cv3 = m.cv1, m.cv2, m.cv3
        self.m = nn.Sequential(*[qsafe(b, q) for b in m.m])
        self.cat = Cat(q)

    def forward(self, x):
        return self.cv3(self.cat([self.m(self.cv1(x)), self.cv2(x)]))


class QC2f(nn.Module):
    """C2f / C3k2: cv1 -> two halves -> chain of branches -> cat -> cv2."""

    def __init__(self, m, q):
        super().__init__()
        self.cv1, self.cv2, self.c = m.cv1, m.cv2, int(m.c)
        self.m = nn.ModuleList([qsafe(b, q) for b in m.m])
        self.cat = Cat(q)

    def forward(self, x):
        t = self.cv1(x)
        ys = [t[:, :self.c], t[:, self.c:]]
        for b in self.m:
            ys.append(b(ys[-1]))
        return self.cv2(self.cat(ys))


class QSPPF(nn.Module):
    def __init__(self, m, q):
        super().__init__()
        self.cv1, self.cv2 = m.cv1, m.cv2
        k = m.m.kernel_size
        k = k if isinstance(k, int) else k[0]
        self.pools = nn.ModuleList([nn.MaxPool2d(k, 1, k // 2) for _ in range(int(getattr(m, "n", 3)))])
        self.has_add = bool(getattr(m, "add", False))
        self.cat, self.skip = Cat(q), Add(q)

    def forward(self, x):
        ys = [self.cv1(x)]
        for p in self.pools:
            ys.append(p(ys[-1]))
        y = self.cv2(self.cat(ys))
        return self.skip(y, x) if self.has_add else y


class QDPUAttention(nn.Module):
    """dpu_block_v2.DPUAttention with every arithmetic op as a module (same parameters)."""

    def __init__(self, m, q):
        super().__init__()
        self.qkv, self.value, self.pe, self.pe2, self.proj = m.qkv, m.value, m.pe, m.pe2, m.proj
        self.se_fc1, self.se_fc2, self.gs = m.se_fc1, m.se_fc2, m.gs
        self.gap, self.relu = nn.AdaptiveAvgPool2d(1), nn.ReLU(inplace=False)
        self.hs1, self.hs2 = nn.Hardsigmoid(), nn.Hardsigmoid()
        self.mul1, self.mul2, self.add1, self.add2 = Mul(q), Mul(q), Add(q), Add(q)

    def forward(self, x):
        v = self.value(self.qkv(x))
        s = self.gap(v)
        gch = self.hs1(self.se_fc2(self.relu(self.se_fc1(s))))
        gsp = self.hs2(self.gs(s))
        sp = self.pe(v)
        sp = self.add1(sp, self.pe2(sp))
        return self.proj(self.add2(self.mul2(self.mul1(v, gch), gsp), sp))


class QPSABlock(nn.Module):
    def __init__(self, m, q):
        super().__init__()
        an = type(m.attn).__name__
        if an != "DPUAttention":
            raise RuntimeError("real Attention cannot live inside a DPU graph: use --variant split")
        self.attn, self.ffn, self.has_add = QDPUAttention(m.attn, q), m.ffn, bool(m.add)
        self.add1, self.add2 = Add(q), Add(q)

    def forward(self, x):
        x = self.add1(x, self.attn(x)) if self.has_add else self.attn(x)
        return self.add2(x, self.ffn(x)) if self.has_add else self.ffn(x)


class QC2PSA(nn.Module):
    def __init__(self, m, q):
        super().__init__()
        self.cv1, self.cv2, self.c = m.cv1, m.cv2, int(m.c)
        self.m = nn.Sequential(*[qsafe(b, q) for b in m.m])
        self.cat = Cat(q)

    def forward(self, x):
        t = self.cv1(x)
        return self.cv2(self.cat([t[:, :self.c], self.m(t[:, self.c:])]))


class QConcat(nn.Module):
    def __init__(self, m, q):
        super().__init__()
        assert int(getattr(m, "d", 1)) == 1, "only channel concat is supported"
        self.cat = Cat(q)

    def forward(self, xs):
        return self.cat(xs)


def qsafe(m, q):
    """Ultralytics module -> module whose forward uses only nn.Module ops (nndct QAT rule).
    Parameters are SHARED with the original module, nothing is copied."""
    t = type(m).__name__
    if t in ("Conv", "DWConv"):
        return m                                    # forward = act(bn(conv(x))) or act(conv(x))
    if t == "Bottleneck":
        return QBottleneck(m, q)
    if t == "C3k":
        return QC3k(m, q)
    if t in ("C3k2", "C2f"):
        return QC2f(m, q)
    if t == "SPPF":
        return QSPPF(m, q)
    if t == "C2PSA":
        return QC2PSA(m, q)
    if t == "PSABlock":
        return QPSABlock(m, q)
    if t == "Concat":
        return QConcat(m, q)
    if t == "Upsample":
        return nn.Upsample(scale_factor=m.scale_factor, mode=m.mode)
    if t == "Sequential":
        return nn.Sequential(*[qsafe(c, q) for c in m])
    raise RuntimeError("qsafe: no QAT-safe rewrite for module type %s" % t)


class QHead(nn.Module):
    """NMS-free head convs. head_out: 'cat' legacy 84-ch tensor per scale (do not
    deploy), 'split' box(4)+cls(80) per scale, 'late' box trunk feature (Cf) + cls(80); the
    last 1x1 regression conv then lives in LateBox, outside the quantized graph.
    levels: the head scales this instance holds (default all). forward() takes the features of
    exactly those scales, in that order."""

    def __init__(self, det, q, head_out, levels=None):
        super().__init__()
        self.levels = list(range(int(det.nl))) if levels is None else [int(i) for i in levels]
        self.nl, self.head_out = len(self.levels), head_out
        self.cls = nn.ModuleList([det.one2one_cv3[i] for i in self.levels])
        if head_out == "late":
            for i in self.levels:
                last = det.one2one_cv2[i][-1]
                assert isinstance(last, nn.Conv2d) and last.kernel_size == (1, 1), "unexpected box head tail"
            self.box = nn.ModuleList([nn.Sequential(*list(det.one2one_cv2[i].children())[:-1])
                                      for i in self.levels])
        else:
            self.box = nn.ModuleList([det.one2one_cv2[i] for i in self.levels])
        self.cats = nn.ModuleList([Cat(q) for _ in self.levels])
        self.n_out = self.nl * (1 if head_out == "cat" else 2)

    def forward(self, feats):
        outs = []
        for i in range(self.nl):
            b, c = self.box[i](feats[i]), self.cls[i](feats[i])
            if self.head_out == "cat":
                outs.append(self.cats[i]([b, c]))
            else:
                outs += [b, c]
        return outs


class LateBox(nn.Module):
    """Float 1x1 regression convs applied by the host (decode-time) in 'late' mode."""

    def __init__(self, det):
        super().__init__()
        self.last = nn.ModuleList([det.one2one_cv2[i][-1] for i in range(int(det.nl))])
        self.strides = [int(s) for s in det.stride.tolist()]

    def forward(self, i, feat):
        return self.last[i](feat)

    def export_npz(self, path):
        d = {}
        for i, s in enumerate(self.strides):
            d["w%d" % s] = self.last[i].weight.detach().cpu().float().numpy().reshape(4, -1)
            d["b%d" % s] = self.last[i].bias.detach().cpu().float().numpy().reshape(4)
        np.savez(path, **d)


class FullGraph(nn.Module):
    """variant surrogate: image -> head tensors, one DPU graph."""

    def __init__(self, net, q, head_out):
        super().__init__()
        L = net.model
        self.n = len(L) - 1
        self.body = nn.ModuleList([qsafe(L[i], q) for i in range(self.n)])
        self.routes = [L[i].f for i in range(self.n)]
        self.head_refs = _refs(L[-1], self.n)
        self.head = QHead(L[-1], q, head_out)
        nout = self.head.nl * (1 if head_out == "cat" else 2)
        self.qin = _stub(q, "q")
        self.dq = nn.ModuleList([_stub(q, "dq") for _ in range(nout)])

    def forward(self, img):
        y = []
        x = self.qin(img)
        for i in range(self.n):
            f = self.routes[i]
            if i == 0:
                inp = x
            elif isinstance(f, int):
                inp = y[i - 1] if f == -1 else y[f]
            else:
                inp = [(y[i - 1] if j == -1 else y[j]) for j in f]
            y.append(self.body[i](inp))
        outs = self.head([y[j] for j in self.head_refs])
        return tuple(self.dq[k](o) for k, o in enumerate(outs))


# ---------------------------------------------------------------------------- split variant
def attention_core(qkv, nh, kd, hd, scale, ebits=0):
    """The part our INT8 engine executes. Same math as ultralytics Attention.forward between
    the qkv conv and the '+ pe(v)' add. ebits > 0 models the engine's exp table: weights are
    quantized to `ebits` bits relative to the row maximum (straight-through gradient), then
    normalised by their integer sum. Returns (o [B, nh*hd, H, W], v map [B, nh*hd, H, W])."""
    B, C, H, W = qkv.shape
    N = H * W
    t = qkv.reshape(B, nh, 2 * kd + hd, N)
    q, k, v = t.split([kd, kd, hd], dim=2)
    s = (q.transpose(-2, -1) @ k) * scale                       # [B, nh, N, N], row = query
    if ebits <= 0:
        a = s.softmax(dim=-1)
    else:
        e = torch.exp(s - s.amax(dim=-1, keepdim=True))
        lv = float(2 ** ebits - 1)
        eq = e + (torch.round(e * lv) / lv - e).detach()
        a = eq / eq.sum(dim=-1, keepdim=True).clamp_min(1.0 / lv)
    o = (v @ a.transpose(-2, -1)).reshape(B, nh * hd, H, W)
    return o, v.reshape(B, nh * hd, H, W)


class PSATail(nn.Module):
    """PSABlock after the attention core: (o, v, x_in) -> x_in + proj(o + pe(v)) -> + ffn."""

    def __init__(self, psa, q):
        super().__init__()
        self.pe, self.proj, self.ffn, self.has_add = psa.attn.pe, psa.attn.proj, psa.ffn, bool(psa.add)
        self.add0, self.add1, self.add2 = Add(q), Add(q), Add(q)

    def forward(self, o, v, xin):
        x = self.proj(self.add0(o, self.pe(v)))
        x = self.add1(xin, x) if self.has_add else x
        return self.add2(x, self.ffn(x)) if self.has_add else self.ffn(x)


def find_attention_sites(net):
    """Indices and sanity of the two attention sites of YOLO26n (asserted, not assumed)."""
    L = net.model
    i10 = [i for i, m in enumerate(L) if type(m).__name__ == "C2PSA"]
    i22 = [i for i, m in enumerate(L) if type(m).__name__ in ("C3k2", "C2f") and len(m.m) == 1
           and type(m.m[0]).__name__ == "Sequential" and type(m.m[0][-1]).__name__ == "PSABlock"]
    assert len(i10) == 1 and len(i22) == 1, "attention sites not found: C2PSA %s, C3k2-attn %s" % (i10, i22)
    a, b = i10[0], i22[0]
    assert len(L[a].m) == 1, "expected one PSABlock in C2PSA, found %d" % len(L[a].m)
    assert len(L[b].m[0]) == 2 and type(L[b].m[0][0]).__name__ == "Bottleneck"
    cfg = []
    for psa in (L[a].m[0], L[b].m[0][1]):
        at = psa.attn
        assert type(at).__name__ == "Attention", "variant split needs the real Attention module"
        cfg.append(dict(nh=int(at.num_heads), kd=int(at.key_dim), hd=int(at.head_dim), scale=float(at.scale)))
    return a, b, cfg


# Hand-off tensors that are ALSO used inside their own graph (the skips of SegA, the half `b` that feeds
# the qkv conv, `c1` and `bott` in SegB). The compiled
# DPU subgraph exposes only TERMINAL tensors as outputs, so those hand-offs were missing from the compiled
# SegA / SegB (SegA gave only `a` and `qkv`). With TAPS on, a hand-off of that kind goes through an identity
# max-pool (kernel 1, stride 1), which makes a terminal tensor the DPU returns; the float result is unchanged.
# The tap sits on a whole conv output, never on a channel slice: a slice with two consumers is put on the
# CPU together with the conv behind it (seen in a first attempt). So with taps
# SegA returns t = [a | b] and SegB returns t2 = [c0 | c1], and the host cuts the halves out of the tensor.
TAPS = False


class Tap(nn.Module):
    def __init__(self):
        super().__init__()
        self.op = nn.MaxPool2d(kernel_size=1, stride=1) if TAPS else None

    def forward(self, x):
        return self.op(x) if self.op is not None else x


class SegA(nn.Module):
    """image -> (skips for SegB ..., a, b, qkv) ; ends at the qkv conv of the first block."""

    def __init__(self, net, q, ia, skips):
        super().__init__()
        L = net.model
        self.ia, self.skips = ia, skips
        self.body = nn.ModuleList([qsafe(L[i], q) for i in range(ia)])
        self.routes = [L[i].f for i in range(ia)]
        self.cv1, self.c, self.qkv = L[ia].cv1, int(L[ia].c), L[ia].m[0].attn.qkv
        self.qin = _stub(q, "q")
        self.use_taps = bool(TAPS)                       # with taps: (skips..., t = a|b, qkv); the host slices a and b
        self.dq = nn.ModuleList([_stub(q, "dq") for _ in range(len(skips) + (2 if self.use_taps else 3))])
        self.taps = nn.ModuleList([Tap() for _ in range(len(skips) + 1)])

    def forward(self, img):
        y = []
        x = self.qin(img)
        for i in range(self.ia):
            f = self.routes[i]
            inp = x if i == 0 else (y[i - 1] if f == -1 else (y[f] if isinstance(f, int) else
                                                              [(y[i - 1] if j == -1 else y[j]) for j in f]))
            y.append(self.body[i](inp))
        t = self.cv1(y[self.ia - 1])
        a, b = t[:, :self.c], t[:, self.c:]
        if self.use_taps:
            outs = [self.taps[k](y[j]) for k, j in enumerate(self.skips)] + [self.taps[-1](t), self.qkv(b)]
        else:
            outs = [y[j] for j in self.skips] + [a, b, self.qkv(b)]
        return tuple(self.dq[k](o) for k, o in enumerate(outs))


class SegB(nn.Module):
    """(o, v, a, b, skipsA...) -> (P3, P4 for the head ..., c0, c1, bott, qkv2), or with
    head_levels given (HEAD_SEG "merged") -> (head tensors of P3 and P4 ..., c0, c1, bott, qkv2):
    the head convs of the scales this graph produces are part of the graph."""

    def __init__(self, net, q, ia, ib, skips_in, skips_out, head_out=None, head_levels=None):
        super().__init__()
        L = net.model
        self.ia, self.ib, self.skips_in, self.skips_out = ia, ib, skips_in, skips_out
        self.tail = PSATail(L[ia].m[0], q)
        self.cat_a, self.cv2a = Cat(q), L[ia].cv2
        self.body = nn.ModuleList([qsafe(L[i], q) for i in range(ia + 1, ib)])
        self.routes = [L[i].f for i in range(ia + 1, ib)]
        self.cv1, self.c = L[ib].cv1, int(L[ib].c)
        self.bott = qsafe(L[ib].m[0][0], q)
        self.qkv = L[ib].m[0][1].attn.qkv
        self.head = QHead(L[-1], q, head_out, head_levels) if head_levels is not None else None
        nfront = self.head.n_out if self.head is not None else len(skips_out)
        self.qin = nn.ModuleList([_stub(q, "q") for _ in range(4 + len(skips_in))])
        self.use_taps = bool(TAPS)                       # with taps: (front..., t = c0|c1, bott, qkv2)
        self.dq = nn.ModuleList([_stub(q, "dq") for _ in range(nfront + (3 if self.use_taps else 4))])
        self.taps = nn.ModuleList([Tap() for _ in range(2 + (0 if self.head is not None else len(skips_out)))])

    def forward(self, o, v, a, b, *skips):
        ins = [self.qin[k](t) for k, t in enumerate((o, v, a, b) + tuple(skips))]
        o, v, a, b = ins[:4]
        y = {j: ins[4 + k] for k, j in enumerate(self.skips_in)}
        y[self.ia] = self.cv2a(self.cat_a([a, self.tail(o, v, b)]))
        for k, i in enumerate(range(self.ia + 1, self.ib)):
            f = self.routes[k]
            inp = y[i - 1] if f == -1 else (y[f] if isinstance(f, int) else
                                            [(y[i - 1] if j == -1 else y[j]) for j in f])
            y[i] = self.body[k](inp)
        t = self.cv1(y[self.ib - 1])
        c0, c1 = t[:, :self.c], t[:, self.c:]
        bott = self.bott(c1)
        front = [y[j] for j in self.skips_out]
        if self.head is None:                           # P3 / P4 leave the graph and are used inside it
            front = [self.taps[2 + k](x) for k, x in enumerate(front)] if self.use_taps else front
        if self.head is not None:
            front = self.head(front)
        if self.use_taps:
            outs = front + [self.taps[0](t), self.taps[1](bott), self.qkv(bott)]
        else:
            outs = front + [c0, c1, bott, self.qkv(bott)]
        return tuple(self.dq[k](x) for k, x in enumerate(outs))


class SegC(nn.Module):
    """(o2, v2, bott, c0, c1) -> output of the attention C3k2 (P5 feature of the head), or with
    head_level given (HEAD_SEG "merged") -> the head tensors of P5."""

    def __init__(self, net, q, ib, head_out=None, head_level=None):
        super().__init__()
        L = net.model
        self.tail, self.cat, self.cv2 = PSATail(L[ib].m[0][1], q), Cat(q), L[ib].cv2
        self.qin = nn.ModuleList([_stub(q, "q") for _ in range(5)])
        self.head = QHead(L[-1], q, head_out, [head_level]) if head_level is not None else None
        if self.head is not None:
            self.dq = nn.ModuleList([_stub(q, "dq") for _ in range(self.head.n_out)])
        else:
            self.dq = _stub(q, "dq")

    def forward(self, o, v, bott, c0, c1):
        o, v, bott, c0, c1 = [self.qin[k](t) for k, t in enumerate((o, v, bott, c0, c1))]
        p5 = self.cv2(self.cat([c0, c1, self.tail(o, v, bott)]))
        if self.head is None:
            return self.dq(p5)
        return tuple(self.dq[k](x) for k, x in enumerate(self.head([p5])))


class SegH(nn.Module):
    """(P3, P4, P5) -> head tensors."""

    def __init__(self, net, q, head_out):
        super().__init__()
        self.head = QHead(net.model[-1], q, head_out)
        nout = self.head.nl * (1 if head_out == "cat" else 2)
        self.qin = nn.ModuleList([_stub(q, "q") for _ in range(self.head.nl)])
        self.dq = nn.ModuleList([_stub(q, "dq") for _ in range(nout)])

    def forward(self, p3, p4, p5):
        outs = self.head([self.qin[k](t) for k, t in enumerate((p3, p4, p5))])
        return tuple(self.dq[k](o) for k, o in enumerate(outs))


# Where the head convs of the split model live.
#   "merged"   (default): the head convs of P3 and P4 are the end of SegB and those of P5 the end of
#              SegC: three DPU graphs, each ONE DPU subgraph, and P3 / P4 never leave the DPU.
#   "separate": a fourth graph SegH(P3, P4, P5). Its six conv chains share no DPU op, so vai_c_xir makes 6 DPU subgraphs of it
#              (6 DPU calls per frame). Kept only to reproduce the runs made before this was known.
HEAD_SEG = "merged"


class Student(nn.Module):
    """The deployable model as a set of DPU graphs (+ float glue that runs off the DPU).
    forward(img) -> ([(box, cls)] x3 float NCHW, [P3, P4, P5] or None). `graphs` entries are
    replaced by nndct quant / trainable / deployable modules without touching the glue."""

    def __init__(self, net, variant, head_out="split", q=False, attn_ebits=0, head_seg=None):
        super().__init__()
        self.variant, self.head_out, self.attn_ebits = variant, head_out, attn_ebits
        self.head_seg = HEAD_SEG if head_seg is None else head_seg
        det = net.model[-1]
        self.nl = int(det.nl)
        self.late = LateBox(det) if head_out == "late" else None
        g = {}
        if variant == "surrogate":
            g["Full"] = FullGraph(net, q, head_out)
        elif variant == "split":
            ia, ib, self.acfg = find_attention_sites(net)
            L, n = net.model, len(net.model) - 1
            href = _refs(L[-1], n)
            assert href[-1] == ib and all(ia < j < ib for j in href[:-1]), "unexpected head inputs %s" % href
            skips_a = sorted({j for i in range(ia + 1, ib) for j in _refs(L[i], i) if j < ia})
            assert all(j <= ia for i in range(ib + 1, n) for j in _refs(L[i], i)) or ib == n - 1
            g["SegA"] = SegA(net, q, ia, skips_a)
            if self.head_seg == "merged":
                g["SegB"] = SegB(net, q, ia, ib, skips_a, href[:-1], head_out, list(range(self.nl - 1)))
                g["SegC"] = SegC(net, q, ib, head_out, self.nl - 1)
                self.n_front_b = g["SegB"].head.n_out
            else:
                g["SegB"] = SegB(net, q, ia, ib, skips_a, href[:-1])
                g["SegC"] = SegC(net, q, ib)
                g["SegH"] = SegH(net, q, head_out)
                self.n_front_b = len(href) - 1
            self.n_skip_a = len(skips_a)
            self.use_taps, self.c_a, self.c_b = bool(TAPS), int(L[ia].c), int(L[ib].c)
        else:
            raise ValueError(variant)
        self.graphs = nn.ModuleDict(g)

    def _pack(self, raw):
        outs = []
        for i in range(self.nl):
            if self.head_out == "cat":
                outs.append((raw[i][:, :4], raw[i][:, 4:]))
            elif self.head_out == "split":
                outs.append((raw[2 * i], raw[2 * i + 1]))
            else:
                outs.append((self.late(i, raw[2 * i]), raw[2 * i + 1]))
        return outs

    def forward(self, img, capture=None):
        G = self.graphs
        if self.variant == "surrogate":
            if capture is not None:
                capture["Full"] = (img,)
            return self._pack(G["Full"](img)), None
        ya = G["SegA"](img)
        if self.use_taps:
            sk, (t, qkv) = ya[:self.n_skip_a], ya[self.n_skip_a:]
            a, b = t[:, :self.c_a], t[:, self.c_a:]      # the host slices the returned tensor
        else:
            sk, (a, b, qkv) = ya[:self.n_skip_a], ya[self.n_skip_a:]
        o, v = attention_core(qkv, ebits=self.attn_ebits, **self.acfg[0])
        in_b = (o, v, a, b) + tuple(sk)
        yb = G["SegB"](*in_b)
        if self.use_taps:
            hs, (t2, bott, qkv2) = yb[:self.n_front_b], yb[self.n_front_b:]
            c0, c1 = t2[:, :self.c_b], t2[:, self.c_b:]
        else:
            hs, (c0, c1, bott, qkv2) = yb[:self.n_front_b], yb[self.n_front_b:]
        o2, v2 = attention_core(qkv2, ebits=self.attn_ebits, **self.acfg[1])
        in_c = (o2, v2, bott, c0, c1)
        yc = G["SegC"](*in_c)
        if self.head_seg == "merged":
            if capture is not None:
                capture.update(SegA=(img,), SegB=in_b, SegC=in_c)
            yc = list(yc) if isinstance(yc, (tuple, list)) else [yc]
            return self._pack(list(hs) + yc), None       # P3 / P4 / P5 stay inside the DPU graphs
        p5 = yc[0] if isinstance(yc, (tuple, list)) else yc
        feats = list(hs) + [p5]
        in_h = tuple(feats)
        if capture is not None:
            capture.update(SegA=(img,), SegB=in_b, SegC=in_c, SegH=in_h)
        return self._pack(G["SegH"](*in_h)), feats


def capture_inputs(student, img):
    """Run the float chain once and return {graph name: tuple of detached input tensors}."""
    cap = {}
    with torch.no_grad():
        student(img, capture=cap)
    return {k: tuple(t.detach().clone() for t in v) for k, v in cap.items()}


# ============================================================================ data
def _harness():
    hd = os.environ.get("Y26_HARNESS_DIR", os.path.join(HERE, "..", "harness"))
    if hd not in sys.path:
        sys.path.insert(0, hd)
    import y26_common
    return y26_common


class LetterboxImages(torch.utils.data.Dataset):
    """JPEG folder -> RGB float tensor [3, S, S] in 0..1 through the SAME letterbox as the
    harness. Distillation needs no labels, so the augmentation is purely geometric/colour:
    horizontal flip, random down-scale of the content with random placement, HSV gain."""

    def __init__(self, img_dir, imgsz=640, augment=False, limit=0, seed=0):
        self.files = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
        if not self.files:                               # a dataset stored as PNG (KITTI); COCO and VOC are .jpg
            self.files = sorted(glob.glob(os.path.join(img_dir, "*.png")))
        assert self.files, "no .jpg under %s" % img_dir
        if limit:
            rng = random.Random(seed)
            rng.shuffle(self.files)
            self.files = sorted(self.files[:limit])
        self.imgsz, self.augment, self.yc = imgsz, augment, _harness()

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        import cv2
        im = cv2.imread(self.files[i], cv2.IMREAD_COLOR)
        S = self.imgsz
        if self.augment:
            if random.random() < 0.5:
                im = im[:, ::-1]
            s = random.uniform(0.5, 1.0)
            sub = max(32, int(S * s))
            small, _, _ = self.yc.letterbox(np.ascontiguousarray(im), sub)
            canvas = np.full((S, S, 3), 114, np.uint8)
            ox, oy = random.randint(0, S - sub), random.randint(0, S - sub)
            canvas[oy:oy + sub, ox:ox + sub] = small
            if random.random() < 0.5:
                hsv = cv2.cvtColor(canvas, cv2.COLOR_BGR2HSV).astype(np.float32)
                hsv[..., 1] *= random.uniform(0.6, 1.4)
                hsv[..., 2] *= random.uniform(0.7, 1.3)
                canvas = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
        else:
            canvas, _, _ = self.yc.letterbox(im, S)
        rgb = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1))
        return torch.from_numpy(rgb).float().div_(255.0)


def calib_batches(img_dir, n, bs, imgsz, device):
    ds = LetterboxImages(img_dir, imgsz, augment=False, limit=n, seed=123)
    out = []
    for s in range(0, len(ds), bs):
        out.append(torch.stack([ds[i] for i in range(s, min(s + bs, len(ds)))]).to(device))
    return out


# ============================================================================ distillation loss
def kd_loss(s_outs, t_outs, s_feats=None, t_feats=None, w_box=2.0, w_cls=1.0, w_feat=0.0):
    """Dense distillation of the raw NMS-free head. Class: BCE-with-logits against the
    teacher probabilities, summed over classes. Box: L1 on the l,t,r,b distances (grid
    units), weighted by the teacher confidence so the 8400 anchors are not dominated by
    background. Optional MSE on P3/P4/P5 (split variant)."""
    l_cls = l_box = 0.0
    for (sb, sc), (tb, tc) in zip(s_outs, t_outs):
        p = torch.sigmoid(tc)
        l_cls = l_cls + F.binary_cross_entropy_with_logits(sc, p, reduction="none").sum(1).mean()
        w = 0.02 + p.amax(dim=1, keepdim=True)
        l_box = l_box + (w * (sb - tb).abs()).sum() / (w.sum() * 4.0)
    loss = w_cls * l_cls + w_box * l_box
    l_feat = torch.zeros((), device=loss.device)
    if w_feat > 0 and s_feats is not None and t_feats is not None:
        l_feat = sum(F.mse_loss(a, b) for a, b in zip(s_feats, t_feats))
        loss = loss + w_feat * l_feat
    return loss, (float(l_cls), float(l_box), float(l_feat))


# ============================================================================ nndct helpers
def have_nndct():
    try:
        import pytorch_nndct  # noqa: F401
        return True
    except Exception:
        return False


def ptq_calibrate(module, example, batches, out_dir, target, device, fast_ft=None, qat_init=False):
    """mode=calib over a FEW large batched forwards (the nndct calibrator died silently
    after several separate quant_model() calls; keep the call count <= 4).
    Order with fast-finetune = the nndct order (qproc/base.py quantize()): finetune first,
    then the calibration forwards on the finetuned weights, then export.
    qat_init=True writes thresholds that QatProcessor.trainable_model(calib_dir=...) can
    import: same quantizer settings as QatProcessor builds for itself (no target, no
    cross-layer equalization, no bias correction) and positions exported without the
    deploy-time adjustment (the adjustment adds strided_slice entries that QAT has no
    quantizer for, and the import then fails)."""
    from pytorch_nndct.apis import torch_quantizer
    os.makedirs(out_dir, exist_ok=True)
    with nndct_call("calibration of %s" % os.path.basename(out_dir)):
        if qat_init:
            from nndct_shared.utils import option_util
            option_util.set_option_value("nndct_quant_opt", 0)
            option_util.set_option_value("nndct_param_corr", False)
            option_util.set_option_value("nndct_equalization", False)
            target = None
        tq = torch_quantizer("calib", module, example, output_dir=out_dir, device=device, target=target)
        quantizer = tq.processor.quantizer
        qm = QGraph(tq.quant_model, quantizer)
        if fast_ft is not None:
            activate_quantizer(quantizer)
            tq.fast_finetune(fast_ft[0], (qm,) + tuple(fast_ft[1]))
        with torch.no_grad():
            for b in batches:
                qm(*b)
        activate_quantizer(quantizer)
        if qat_init:
            quantizer.export_quant_config(adjust_pos=False)
        else:
            tq.export_quant_config()
    assert os.path.isfile(os.path.join(out_dir, "quant_info.json")), "no quant_info.json written in %s" % out_dir
    return tq


def ptq_test(module, example, out_dir, target, device, load_ft=False):
    """Test-mode quantizer on the calibration result of `out_dir`. Returns (torch_quantizer,
    QGraph): the QGraph selects this graph's quantizer before every forward."""
    from pytorch_nndct.apis import torch_quantizer
    with nndct_call("test-mode quantizer of %s" % os.path.basename(out_dir)):
        tq = torch_quantizer("test", module, example, output_dir=out_dir, device=device, target=target)
        if load_ft:
            tq.load_ft_param()
        qm = QGraph(tq.quant_model, tq.processor.quantizer)
    return tq, qm


def make_qat(module, example, device, work_dir, calib_dir=""):
    """QatProcessor + trainable model of one graph, built inside the graph's own work folder
    (QatProcessor keeps ./.vai_qat/quant_info.json there and needs it again in to_deployable).
    calib_dir: folder with a quant_info.json from `--mode ptq --for_qat`; when its import
    fails for any reason the processor is rebuilt clean and the thresholds are initialised
    by nndct's own warm-up on the first training batch (the flow of the nndct QAT example)."""
    from pytorch_nndct import QatProcessor
    with in_dir(work_dir):
        if calib_dir:
            try:
                with nndct_call("QAT threshold import"):
                    proc = QatProcessor(module, example, bitwidth=8)
                    tm = proc.trainable_model(calib_dir=calib_dir)
                return proc, tm, True
            except Exception as e:
                log("QAT_CALIB_INIT_SKIPPED", repr(e)[:300])
        with nndct_call("QatProcessor"):
            proc = QatProcessor(module, example, bitwidth=8)
            tm = proc.trainable_model()
    return proc, tm, False


def split_params(student):
    """(quantizer parameters, all other trainable parameters)."""
    qp = []
    for g in student.graphs.values():
        if hasattr(g, "quantizer_parameters"):          # method nndct attaches in trainable_model(): the log_threshold parameters
            qp += list(g.quantizer_parameters())
    if not qp:
        qp = [p for n, p in student.named_parameters() if "threshold" in n or "quantizer" in n]
    ids = {id(p) for p in qp}
    wp = [p for p in student.parameters() if id(p) not in ids and p.requires_grad]
    return qp, wp


# ============================================================================ shared builders
def add_common_args(ap):
    ap.add_argument("--variant", choices=["surrogate", "split"], default="surrogate")
    ap.add_argument("--base", default="yolo26n.pt", help="stock checkpoint (architecture source)")
    ap.add_argument("--ckpt", default="", help="trained state_dict for the modified model")
    ap.add_argument("--act", choices=["relu", "leaky", "leaky_all", "hswish", "relu6", "silu"], default="leaky",
                    help="leaky = LeakyReLU 26/256 after regular convs + ReLU after depthwise convs (deployable); "
                         "leaky_all = LeakyReLU everywhere (legacy checkpoints only, the head does not compile)")
    ap.add_argument("--dpu_block_dir", default="", help="folder with dpu_block_v2.py (variant surrogate)")
    ap.add_argument("--head_out", choices=["split", "late", "cat"], default="split")
    ap.add_argument("--head_seg", choices=["merged", "separate"], default="merged",
                    help="split: head convs inside SegB / SegC (3 graphs, each one DPU subgraph) or a 4th graph "
                         "SegH (compiles to 6 DPU subgraphs; legacy)")
    ap.add_argument("--taps", type=int, default=0,
                    help="split: 1 = identity max-pool on the hand-off tensors that are also used inside their graph, "
                         "so the compiled DPU subgraph returns them (see TAPS in train_qat.py)")
    ap.add_argument("--attn_ebits", type=int, default=0, help="split: exp-table bits of the engine (0 = float softmax)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--nc", type=int, default=0,
                    help="classes of the detection head. 0 = as in --base (the 80 COCO classes; in --mode fp32 the class "
                         "count of the --data yaml). Another value rebuilds the head for that many classes (with_nc)")
    ap.add_argument("--arch", default="B4096", choices=sorted(DPU_TARGETS))
    ap.add_argument("--out", default="qat_out")
    ap.add_argument("--calib_dir", default="", help="train2017 folder used for calibration")
    ap.add_argument("--calib_n", type=int, default=1024)
    ap.add_argument("--calib_bs", type=int, default=256)
    ap.add_argument("--allow_val_calib", action="store_true",
                    help="permit a calibration folder whose name contains 'val' (debug only, never a number of record)")
    ap.add_argument("--device", default="cuda:0")
    return ap


def build_student(args, q, device):
    net = build_float_model(args.variant, args.base, args.ckpt, args.act, args.dpu_block_dir, fuse=True, nc=getattr(args, "nc", 0))
    teacher = RawNet(copy.deepcopy(net)).to(device).eval()
    teacher.requires_grad_(False)
    net.requires_grad_(True)
    st = Student(net, args.variant, args.head_out, q=q, attn_ebits=args.attn_ebits).to(device)
    return st, teacher


CALIB_META = "y26_calib_meta.json"
_META_KEYS = ("variant", "act", "head_out", "head_seg", "taps", "arch", "imgsz", "ckpt_md5", "base_md5", "qat_init", "fast_ft")


def graph_names(variant):
    if variant == "surrogate":
        return ["Full"]
    return ["SegA", "SegB", "SegC"] + (["SegH"] if HEAD_SEG == "separate" else [])


def _calib_meta(args, qat_init, fast_ft, n_images=0):
    return {"variant": args.variant, "act": args.act, "head_out": args.head_out, "arch": args.arch,
            "head_seg": HEAD_SEG if args.variant == "split" else "-",
            "taps": bool(TAPS) if args.variant == "split" else False,
            "imgsz": args.imgsz, "ckpt": args.ckpt, "ckpt_md5": _md5(args.ckpt), "base_md5": _md5(args.base),
            "qat_init": bool(qat_init), "fast_ft": bool(fast_ft), "calib_dir": args.calib_dir,
            "calib_images": int(n_images), "date": time.strftime("%Y-%m-%d %H:%M:%S")}


def _check_calib_meta(cdir, args, qat_init, fast_ft):
    """A calibration folder is reused only for the model it was made for. (nndct itself only
    compares node names, so the thresholds of another checkpoint, activation or head layout
    of the same architecture would load without a word and give a wrong INT8 mAP.)"""
    p = os.path.join(cdir, CALIB_META)
    if not os.path.isfile(p):
        raise RuntimeError("%s has a quant_info.json but no %s: it was not written by this script. "
                           "Calibrate again (--recalib) or use another --out." % (cdir, CALIB_META))
    have, want = json.load(open(p)), _calib_meta(args, qat_init, fast_ft)
    # calibrations written before head_seg existed: surrogate has no such choice, split was "separate"
    have.setdefault("head_seg", "-" if have.get("variant") == "surrogate" else "separate")
    have.setdefault("taps", False)
    bad = ["%s: calibrated %r, now %r" % (k, have.get(k), want[k]) for k in _META_KEYS if have.get(k) != want[k]]
    if bad:
        raise RuntimeError("calibration in %s belongs to another model (%s). Use --recalib or another --out."
                           % (cdir, "; ".join(bad)))
    return have


def quantize_student_ptq(args, device, do_calib=True, fast_ft=False, q=False, only=None):
    """Float student -> graphs replaced by their nndct test-mode quant models (QGraph).
    Returns (student in eval mode, {name: torch_quantizer}, example inputs).
    Used by `--mode ptq`, by eval_coco.py --mode quant and by `--mode export`.
    q=True  : `--mode ptq --for_qat`, the module-op graph with QAT-compatible settings; the
              result goes to qatinit_<graph>/ and is only an initialisation for QAT.
    only    : names of the graphs to put in test mode (export builds just the one it exports)."""
    if not args.ckpt:
        raise RuntimeError("--ckpt is required: quantizing the stock weights behind a swapped activation or a "
                           "fresh surrogate gives a model that runs and whose mAP means nothing (LESSONS 44)")
    st, teacher = build_student(args, q=q, device=device)
    st.eval()
    fast_ft = bool(fast_ft) and args.variant == "surrogate" and not q
    if not fast_ft:
        st.requires_grad_(False)       # the proven recipe; fast-finetune needs gradients
    target = DPU_TARGETS[args.arch]
    prefix = "qatinit_" if q else "ptq_"
    names = list(st.graphs.keys())
    n_img = 0
    if do_calib:
        assert args.calib_dir, "--calib_dir (train2017 images) is required for calibration"
        if "val" in os.path.basename(os.path.normpath(args.calib_dir)).lower() and not getattr(args, "allow_val_calib", False):
            raise RuntimeError("calibration folder %s looks like a validation split: calibrate on train2017 "
                               "(the val images are the ones that are scored)" % args.calib_dir)
        batches = calib_batches(args.calib_dir, args.calib_n, args.calib_bs, args.imgsz, device)
        n_img = sum(b.shape[0] for b in batches)
        if n_img < 1000:
            log("WARNING calibration on %d images (< 1000): not a number of record" % n_img)
    else:
        batches = []
    ex = capture_inputs(st, (batches[0] if batches else torch.rand(1, 3, args.imgsz, args.imgsz, device=device))[:1])
    if do_calib:
        caps = [capture_inputs(st, b) for b in batches]            # float inputs of every graph
        for name in names:
            ft = None
            if fast_ft:
                def _ft_eval(qm, tea=teacher, bl=batches[:2], s=st):
                    tot = 0.0
                    for b in bl:
                        tot += float(kd_loss(s._pack(qm(b)), tea(b)[0])[0])
                    return tot / len(bl)
                ft = (_ft_eval, ())
            cdir = os.path.join(args.out, prefix + name)
            ptq_calibrate(st.graphs[name], ex[name], [c[name] for c in caps], cdir, target, device, ft, qat_init=q)
            with open(os.path.join(cdir, CALIB_META), "w") as f:
                json.dump(_calib_meta(args, q, fast_ft, n_img), f, indent=1)
            log("PTQ_CALIB_DONE", name, "dir", cdir, "batches", len(caps), "images", n_img, "qat_init", q)
        del caps
    tqs = {}
    if q:                                  # the QAT initialisation is never scored or exported
        return st, tqs, ex
    for name in names:
        if only is not None and name not in only:
            continue
        cdir = os.path.join(args.out, prefix + name)
        meta = _check_calib_meta(cdir, args, False, fast_ft)
        tq, qm = ptq_test(st.graphs[name], ex[name], cdir, target, device, load_ft=fast_ft)
        st.graphs[name] = qm
        tqs[name] = tq
        log("PTQ_TEST_READY", name, "calib_images", meta.get("calib_images"), "calib_date", meta.get("date"))
    st.eval()
    return st, tqs, ex


def _check_qat_meta(ck, args):
    """The QAT checkpoint is rebuilt with the settings it was trained with."""
    meta = ck.get("meta", {})
    bad = ["%s: trained %r, now %r" % (k, meta.get(k), getattr(args, k))
           for k in ("variant", "act", "head_out", "imgsz") if k in meta and meta[k] != getattr(args, k)]
    if bad:
        raise RuntimeError("--qat_ckpt was trained with other settings (%s)" % "; ".join(bad))
    if "attn_ebits" in meta and meta["attn_ebits"] != args.attn_ebits:
        log("NOTE attn_ebits: trained with %s, evaluated with %s" % (meta["attn_ebits"], args.attn_ebits))


def qat_student(args, device, state=None, deploy=False, xmodel_seg=None):
    """Student whose graphs are nndct QAT trainable models.
    state      : state_dict of a trained QAT student (qat_*.pt["student"]) to load.
    deploy     : convert every graph with to_deployable() and replace it by the nndct
                 deployable model read back with deployable_model(). That model uses the
                 ADJUSTED fix positions of <out>/qat_<graph>/quant_info.json, the same file
                 the xmodel export reads, so the scored model is the exported model. (The
                 object returned by to_deployable() itself still has the unadjusted positions.)
    xmodel_seg : convert only this graph, on the CPU, for export_xmodel (nndct exports the
                 process-global quantizer, so the exported graph is the last one built).
    Returns (student, teacher, processors, examples)."""
    st, teacher = build_student(args, q=True, device=device)
    ex_img = (calib_batches(args.calib_dir, 4, 4, args.imgsz, device)[0] if args.calib_dir
              else torch.rand(2, 3, args.imgsz, args.imgsz, device=device))
    if xmodel_seg is not None:
        ex_img = ex_img[:1]                # xmodel export: every shape nndct records has batch 1
    st.eval()
    ex = capture_inputs(st, ex_img)
    procs, work = {}, {}
    for name in list(st.graphs.keys()):
        work[name] = os.path.join(args.out, "qatwork_" + name)
        cdir = os.path.join(args.out, "qatinit_" + name)
        use_init = state is None and os.path.isfile(os.path.join(cdir, "quant_info.json"))
        if use_init:
            _check_calib_meta(cdir, args, True, False)
        procs[name], tm, inited = make_qat(st.graphs[name], ex[name], device, work[name], cdir if use_init else "")
        st.graphs[name] = tm
        log("QAT_GRAPH", name, "thresholds_from", "qatinit" if inited else ("checkpoint" if state is not None else "warm-up"))
    if state is not None:
        miss, unexp = st.load_state_dict(state, strict=False)
        assert not unexp and not miss, "QAT checkpoint does not match the rebuilt student: missing %s unexpected %s" \
            % (list(miss)[:5], list(unexp)[:5])
        log("QAT_STATE_LOADED keys", len(state))
    if deploy:
        assert state is not None, "deploy needs a trained QAT state"
        for name in list(st.graphs.keys()):
            if xmodel_seg is not None and name != xmodel_seg:
                continue
            ddir = os.path.join(args.out, "qat_" + name)
            os.makedirs(ddir, exist_ok=True)
            with in_dir(work[name]), nndct_call("to_deployable of %s" % name):
                procs[name].to_deployable(st.graphs[name], ddir)
                dm = procs[name].deployable_model(ddir, used_for_xmodel=xmodel_seg is not None)
                st.graphs[name] = QGraph(dm, procs[name]._qprocessor.quantizer)
            log("QAT_DEPLOYABLE", name, ddir)
        st.eval()
    return st, teacher, procs, ex


def load_eval_model(args, device):
    """Entry point for harness/eval_coco.py --mode quant. Returns a callable
    run(img [B,3,S,S] float RGB 0..1) -> [(box, cls)] x3 on `device`."""
    args.out = os.path.abspath(args.out)
    if args.quant == "qat":
        assert args.qat_ckpt and os.path.isfile(args.qat_ckpt), "--qat_ckpt is required for --quant qat"
        ck = torch.load(args.qat_ckpt, map_location="cpu", weights_only=False)
        _check_qat_meta(ck, args)
        st, _, _, _ = qat_student(args, device, state=ck["student"], deploy=True)
    else:
        fast_ft = bool(getattr(args, "fast_ft", False)) and args.variant == "surrogate"
        need = not all(os.path.isfile(os.path.join(args.out, "ptq_" + n, "quant_info.json"))
                       for n in graph_names(args.variant))
        st, _, _ = quantize_student_ptq(args, device, do_calib=need or args.recalib, fast_ft=fast_ft)

    def run(img):
        with torch.no_grad(), nndct_call("quantized forward"):
            return st(img)[0]
    return run


# ============================================================================ modes
def mode_selftest(args):
    dev = torch.device("cpu")
    torch.manual_seed(0)
    x = torch.rand(2, 3, args.imgsz, args.imgsz)
    net = build_float_model(args.variant, args.base, args.ckpt, args.act, args.dpu_block_dir, fuse=True, nc=args.nc)
    ref = RawNet(copy.deepcopy(net)).eval()
    with torch.no_grad():
        r_outs, r_feats = ref(x)
    ok = True
    for ho in ("split", "late", "cat"):
        st = Student(net, args.variant, ho, q=False, attn_ebits=0).eval()
        with torch.no_grad():
            s_outs, _ = st(x)
        d = max(float((a - b).abs().max()) for so, ro in zip(s_outs, r_outs) for a, b in zip(so, ro))
        log("SELFTEST variant=%s head_out=%s max_abs_diff_vs_original=%.3e" % (args.variant, ho, d))
        ok &= d < 1e-3
    # RawNet + y26_common.split_levels/decode_e2e against Ultralytics' OWN forward and end-to-end
    # post-processing (Detect.forward -> postprocess) on the same weights and input. This is the
    # check that the harness decode is the Ultralytics decode; it needs no dataset.
    try:
        yc = _harness()
        with torch.no_grad():
            uy = ref.net(x)
        uy = uy[0] if isinstance(uy, (tuple, list)) else uy          # [B, 300, 6]: x1 y1 x2 y2 score class
        ds, nbad, ncmp = 0.0, 0, 0
        for bi in range(x.shape[0]):
            tensors, scales = [], []
            for b, c in r_outs:
                tensors += [b[bi].permute(1, 2, 0).numpy(), c[bi].permute(1, 2, 0).numpy()]
                scales += [1.0, 1.0]
            ncls = int(net.model[-1].nc)
            bx, sc, cl = yc.decode_e2e(yc.split_levels(tensors, scales, imgsz=args.imgsz, nc=ncls), conf=0.0, max_det=300, nc=ncls)
            u = uy[bi].numpy()
            u = u[np.argsort(-u[:, 4], kind="stable")]
            k = min(100, sc.shape[0], u.shape[0])
            ds = max(ds, float(np.abs(u[:k, 4] - sc[:k]).max()))
            row_ok = (np.abs(u[:k, :4] - bx[:k]).max(axis=1) < 0.05) & (u[:k, 5].astype(np.int64) == cl[:k])
            nbad += int((~row_ok).sum())
            ncmp += k
        dec_ok = ds < 1e-4 and nbad <= 2 * x.shape[0]                # two rows per image allowed for score ties
        log("SELFTEST decode_vs_ultralytics rows=%d max_score_diff=%.2e rows_with_other_box_or_class=%d %s" %
            (ncmp, ds, nbad, "OK" if dec_ok else "MISMATCH"))
        ok &= dec_ok
    except Exception as e:
        log("SELFTEST decode_vs_ultralytics SKIPPED (not a pass, not a fail): %r" % (e,))
    nact = sum(1 for m in net.modules() if isinstance(m, _ACT_TYPES))
    nsilu = sum(1 for m in net.modules() if isinstance(m, nn.SiLU))
    nleaky = [m.negative_slope for m in net.modules() if isinstance(m, nn.LeakyReLU)]
    log("SELFTEST activations=%d silu_left=%d act=%s leaky_slopes=%s" % (nact, nsilu, args.act, sorted(set(nleaky))))
    ok &= (nsilu == 0 or args.act == "silu")
    ok &= all(s == DPU_LEAKY_SLOPE for s in nleaky)                  # 26/256 exactly, nothing else maps to the DPU
    if args.variant == "split":
        st = Student(net, "split", "split", q=False, attn_ebits=8).eval()
        with torch.no_grad():
            e_outs, _ = st(x)
        d8 = max(float((a - b).abs().max()) for so, ro in zip(e_outs, r_outs) for a, b in zip(so, ro))
        st0 = Student(net, "split", "split", q=False).eval()
        cap = capture_inputs(st0, x[:1])
        log("SELFTEST attn_ebits=8 max_abs_diff=%.3e (information, not a pass criterion)" % d8)
        for k, v in cap.items():
            log("SELFTEST", k, "inputs", [tuple(t.shape) for t in v])
        # sizes for the attention engine and for the DPU load of each segment (any model size)
        ia, ib, acfg = find_attention_sites(net)
        for bi, (li, cfg, src) in enumerate(zip((ia, ib), acfg, (cap["SegB"][0], cap["SegC"][0]))):
            ntok = int(src.shape[-1] * src.shape[-2])
            macs = cfg["nh"] * ntok * ntok * (cfg["kd"] + cfg["hd"])
            log("SELFTEST attention block=%d layer=%d dim=%d heads=%d key_dim=%d head_dim=%d tokens=%d (%dx%d) "
                "qkv_channels=%d core_MACs=%.2fM (QK^T %.2fM + AV %.2fM)" %
                (bi + 1, li, cfg["nh"] * cfg["hd"], cfg["nh"], cfg["kd"], cfg["hd"], ntok, src.shape[-2], src.shape[-1],
                 cfg["nh"] * (2 * cfg["kd"] + cfg["hd"]), macs / 1e6, cfg["nh"] * ntok * ntok * cfg["kd"] / 1e6,
                 cfg["nh"] * ntok * ntok * cfg["hd"] / 1e6))
        try:
            import thop
            tot = 0.0
            for name, g in st0.graphs.items():
                m_, p_ = thop.profile(copy.deepcopy(g), inputs=tuple(cap[name]), verbose=False)
                tot += 2.0 * m_ / 1e9
                log("SELFTEST segment %s GFLOPs=%.3f (2 x MACs by thop, fused convs, batch 1, %d px) params=%.3fM" %
                    (name, 2.0 * m_ / 1e9, args.imgsz, p_ / 1e6))
            log("SELFTEST segments total GFLOPs=%.3f (DPU part; the attention cores are not included)" % tot)
        except Exception as e:
            log("SELFTEST segment GFLOPs SKIPPED: %r" % (e,))
    log("SELFTEST nndct_present=%s torch=%s" % (have_nndct(), torch.__version__))
    if have_nndct() and args.try_qat:
        st, _, procs, ex = qat_student(args, dev)
        st.train()
        outs, _ = st(x)
        sum(o.sum() for pair in outs for o in pair).backward()
        copy.deepcopy(st)
        log("SELFTEST qat_forward_backward_deepcopy=OK graphs=%s" % list(procs))
        # The path that produces the reported INT8 number, end to end, before any long run:
        # trainable state -> rebuilt student -> to_deployable -> deployable_model -> forward.
        # It fails here (minutes) instead of after a day of QAT if a key, a work folder or the
        # per-graph quantizer selection is wrong.
        try:
            state = {k: v.detach().clone() for k, v in st.state_dict().items()}
            st.eval()
            with torch.no_grad():
                t_outs, _ = st(x)
            st2, _, _, _ = qat_student(args, dev, state=state, deploy=True)
            with torch.no_grad(), nndct_call("deployable forward"):
                d_outs, _ = st2(x)
            dd = max(float((a - b).abs().max()) for so, ro in zip(d_outs, t_outs) for a, b in zip(so, ro))
            nq = sum(1 for g in st2.graphs.values() if isinstance(g, QGraph))
            log("SELFTEST qat_deployable graphs_in_test_mode=%d max_abs_diff_vs_trainable=%.3e (information: the "
                "deployable model uses the adjusted fix positions)" % (nq, dd))
            ok &= nq == len(st2.graphs)
        except Exception as e:
            log("SELFTEST qat_deployable FAILED: %r" % (e,))
            ok = False
    log("SELFTEST_RESULT", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


def mode_fp32(args):
    """FP32 fine-tune with the Ultralytics trainer. Single GPU only (the in-memory surgery
    does not survive Ultralytics' DDP re-launch)."""
    assert "," not in str(args.device), "fp32 mode: one GPU only"
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer
    try:
        from ultralytics import settings as _s
        _s.update({"mlflow": False, "comet": False, "clearml": False, "wandb": False, "dvc": False})
    except Exception:
        pass
    nc = int(args.nc) or yaml_nc(args.data)             # the head follows the dataset (80 for COCO: stock network)
    net = build_float_model(args.variant, args.base, args.ckpt, args.act, args.dpu_block_dir, fuse=False, nc=nc)
    net.train()
    net.requires_grad_(True)
    os.makedirs(args.out, exist_ok=True)
    tag = os.path.join(args.out, "%s_%s" % (args.variant, args.act))

    class Trainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            return net                                   # no yaml rebuild (it would drop the swapped modules)

    best = {"f": -1.0}
    if os.path.exists(tag + "_best.fit"):
        best["f"] = float(open(tag + "_best.fit").read().strip())

    seen = set()

    def on_fit_epoch_end(trainer):
        # Ultralytics 8.4.0 fires this callback once more from final_eval(), after it has
        # validated best.pt: trainer.metrics then belong to best.pt while trainer.ema still
        # holds the LAST epoch. Saving there would file the last-epoch weights under the
        # best mAP, a weights/metric mix-up.
        ep = int(trainer.epoch)
        if ep in seen:
            log("FINAL_EVAL_CALLBACK ignored: metrics of best.pt, EMA of the last epoch")
            return
        seen.add(ep)
        ema = getattr(getattr(trainer, "ema", None), "ema", None)
        raw = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
        src = ema if ema is not None else raw            # the weights the val metric was measured on
        sd = {k: (v.float().cpu() if v.is_floating_point() else v.cpu()) for k, v in src.state_dict().items()}
        f = float(trainer.metrics.get("metrics/mAP50-95(B)", 0.0)) if trainer.metrics else 0.0
        torch.save({"ema_state": sd, "epoch": int(trainer.epoch), "map5095": f, "is_ema": ema is not None},
                   tag + "_last.pt")
        if f > best["f"]:
            best["f"] = f
            torch.save({"ema_state": sd, "epoch": int(trainer.epoch), "map5095": f, "is_ema": ema is not None},
                       tag + "_best.pt")
            with open(tag + "_best.fit", "w") as fh:
                fh.write("%.6f" % f)
            log("SAVED_BEST_EMA mAP50-95=%.4f epoch=%d keys=%d" % (f, trainer.epoch, len(sd)))

    if int(args.seed) != 0:
        # Ultralytics 8.4.0 seeds every dataloader generator with a constant + RANK (data/build.py), and the worker
        # processes (shuffle order, mosaic, colour augmentation) take their state from that generator, so its own
        # `seed` argument changes nothing in training (seed 0 and seed 1 gave byte-identical
        # checkpoints). RANK is used only there in build.py; shifting it by the seed varies the data stream.
        import ultralytics.data.build as _ub
        _ub.RANK = _ub.RANK + 7919 * int(args.seed)
        log("SEED_DATALOADER", "seed", int(args.seed), "generator offset", _ub.RANK)
    y = YOLO(args.base)
    y.model = net
    y.add_callback("on_fit_epoch_end", on_fit_epoch_end)
    y.train(trainer=Trainer, data=args.data, epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
            device=str(args.device).replace("cuda:", ""), pretrained=False, optimizer=args.optimizer,
            lr0=args.lr, lrf=0.01, warmup_epochs=float(args.warmup), warmup_bias_lr=float(args.warmup_bias_lr), cos_lr=True, amp=bool(args.amp), save=True, val=True,
            plots=False, workers=args.workers, fraction=float(args.fraction), project=os.path.join(args.out, "runs"),
            name="%s_%s" % (args.variant, args.act), exist_ok=True, seed=int(args.seed))
    log("TRAIN_DONE best_mAP50-95=%.4f" % best["f"])


def mode_ptq(args):
    """Calibrate every graph. Plain: <out>/ptq_<graph>/ (scored by eval_coco.py --mode quant,
    exported by --mode export --quant ptq). --for_qat: <out>/qatinit_<graph>/, thresholds that
    --mode qat imports as its starting point (optional; QAT also starts without them)."""
    dev = torch.device(args.device)
    assert args.calib_dir, "--calib_dir is required"
    st, _, _ = quantize_student_ptq(args, dev, do_calib=True, fast_ft=args.fast_ft, q=args.for_qat)
    if st.late is not None and not args.for_qat:
        st.late.export_npz(os.path.join(args.out, "late_box.npz"))
    log("PTQ_DONE out=%s graphs=%s for_qat=%s" % (args.out, graph_names(args.variant), args.for_qat))


def mode_qat(args):
    dev = torch.device(args.device)
    assert args.train_dir, "--train_dir (train2017 images) is required"
    assert args.ckpt, "--ckpt (the FP32 weights of this activation, the QAT teacher) is required"
    state = None
    if args.resume:
        ck0 = torch.load(args.resume, map_location="cpu", weights_only=False)
        _check_qat_meta(ck0, args)
        state = ck0["student"]
        log("QAT_RESUME weights and thresholds from %s (epoch %s); the schedule starts again" % (args.resume, ck0.get("epoch")))
    st, teacher, procs, _ = qat_student(args, dev, state=state)
    ds = LetterboxImages(args.train_dir, args.imgsz, augment=True, limit=args.train_limit)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                                     drop_last=True, pin_memory=True, persistent_workers=args.workers > 0)
    qp, wp = split_params(st)
    opt = torch.optim.AdamW([{"params": wp, "lr": args.lr, "weight_decay": args.wd},
                             {"params": qp, "lr": args.lr_q, "weight_decay": 0.0}])
    total = args.epochs * len(dl)
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda it: (it + 1) / warm if it < warm else 0.5 * (1 + math.cos(math.pi * (it - warm) / max(1, total - warm))) * 0.98 + 0.02)
    os.makedirs(args.out, exist_ok=True)
    last = os.path.join(args.out, "qat_last.pt")
    if os.path.exists(last):                             # an earlier run in this folder is kept, never overwritten
        kept = os.path.join(args.out, "qat_last_before_%s.pt" % time.strftime("%Y%m%d_%H%M%S"))
        os.rename(last, kept)
        log("QAT_KEPT_EARLIER_CHECKPOINT", kept)
    meta = {k: getattr(args, k) for k in ("variant", "act", "head_out", "attn_ebits", "arch", "imgsz", "ckpt", "base")}
    meta["ckpt_md5"] = _md5(args.ckpt)
    log("QAT_START images=%d iters/epoch=%d weights=%d quantizer_params=%d" % (len(ds), len(dl), len(wp), len(qp)))
    it, t0 = 0, time.time()
    for ep in range(args.epochs):
        st.train()
        for img in dl:
            img = img.to(dev, non_blocking=True)
            with torch.no_grad():
                t_outs, t_feats = teacher(img)
            s_outs, s_feats = st(img)
            loss, parts = kd_loss(s_outs, t_outs, s_feats, t_feats, args.w_box, args.w_cls,
                                  args.w_feat if args.variant == "split" else 0.0)
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite QAT loss at iteration %d" % it)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wp, 10.0)
            opt.step()
            sched.step()
            if it % 50 == 0:
                log("QAT ep=%d it=%d/%d loss=%.4f cls=%.4f box=%.4f feat=%.5f lr=%.2e %.0fs" %
                    (ep, it, total, float(loss), parts[0], parts[1], parts[2], opt.param_groups[0]["lr"], time.time() - t0))
            it += 1
        ck = {"student": st.state_dict(), "epoch": ep, "meta": meta}
        torch.save(ck, os.path.join(args.out, "qat_last.pt"))
        if st.late is not None:
            st.late.export_npz(os.path.join(args.out, "late_box.npz"))
        if args.val_dir and args.ann and ((ep + 1) % args.val_every == 0 or ep == args.epochs - 1):
            _harness()
            import eval_coco
            st.eval()
            stats = eval_coco.evaluate(lambda x: st(x)[0], args.val_dir, args.ann,
                                       os.path.join(args.out, "dets_qat_sim_ep%03d.json" % ep),
                                       imgsz=args.imgsz, limit=args.val_limit, batch=32, device=dev,
                                       nc=int(args.nc) or 80, cat_ids=eval_coco.cat_ids_of(args.ann, args.nc))
            log("QAT_SIM_EVAL ep=%d mAP50-95=%.4f mAP50=%.4f images=%s (fake-quant model; the number of record "
                "comes from eval_coco.py --mode quant --quant qat)" % (ep, stats[0], stats[1], args.val_limit or "all"))
            torch.save(ck, os.path.join(args.out, "qat_ep%03d_map%.4f.pt" % (ep, stats[0])))
    log("QAT_DONE")


def mode_export(args):
    """One graph -> xmodel. CPU, batch 1, own process (keep quantize and compile apart,
    one nndct export per process)."""
    dev = torch.device("cpu")
    args.device = "cpu"
    names = graph_names(args.variant)
    assert args.seg in names, "--seg must be one of %s" % names
    t_start = time.time()
    # Only the graph that is exported is put in nndct test mode, and its quantizer is selected
    # again right before the export: dump_xmodel() writes the process-global quantizer, so with
    # all four graphs converted the file would always hold the last one (SegH), whatever --seg says.
    if args.quant == "qat":
        assert args.qat_ckpt and os.path.isfile(args.qat_ckpt), "--qat_ckpt is required for --quant qat"
        ck = torch.load(args.qat_ckpt, map_location="cpu", weights_only=False)
        _check_qat_meta(ck, args)
        st, _, procs, ex = qat_student(args, dev, state=ck["student"], deploy=True, xmodel_seg=args.seg)
        out_dir = os.path.join(args.out, "qat_" + args.seg)

        def export():
            procs[args.seg].export_xmodel(out_dir)
    else:
        st, tqs, ex = quantize_student_ptq(args, dev, do_calib=False, fast_ft=args.fast_ft, only=[args.seg])
        out_dir = os.path.join(args.out, "ptq_" + args.seg)

        def export():
            tqs[args.seg].export_xmodel(output_dir=out_dir, deploy_check=False)
    g = st.graphs[args.seg]
    assert isinstance(g, QGraph), "graph %s is not in nndct test mode" % args.seg
    one = tuple(t[:1] for t in ex[args.seg])
    with torch.no_grad(), nndct_call("xmodel export of %s" % args.seg):
        g(*one)                                           # nndct wants one batch-1 forward before the export
        activate_quantizer(g.quantizer)
        export()
    if st.late is not None:
        st.late.export_npz(os.path.join(args.out, "late_box.npz"))
    want = {"Full": "FullGraph"}.get(args.seg, args.seg) + "_int.xmodel"       # nndct names the file after the module class
    xm = [p for p in glob.glob(os.path.join(out_dir, "*_int.xmodel")) if os.path.getmtime(p) >= t_start - 1.0]
    assert xm, "no new *_int.xmodel written in %s (nndct prints the reason above)" % out_dir
    want_qat = want.replace("_int.xmodel", "_0_int.xmodel")   # the QAT deployable export names it <Graph>_0_int.xmodel
    if not [p for p in xm if os.path.basename(p) == want] and [p for p in xm if os.path.basename(p) == want_qat]:
        shutil.copy2(os.path.join(out_dir, want_qat), os.path.join(out_dir, want))   # copy, keep the original
        log("XMODEL_NAME", want_qat, "copied to", want)
        xm.append(os.path.join(out_dir, want))
    assert [p for p in xm if os.path.basename(p) == want], \
        "exported %s but --seg %s should give %s: wrong graph exported" % ([os.path.basename(p) for p in xm], args.seg, want)
    path = os.path.join(out_dir, want)
    try:                                                  # tensors of the file, for the record (xir is in the image)
        import xir
        gx = xir.Graph.deserialize(path)
        ins = [(o.get_name(), o.get_output_tensor().dims) for o in gx.get_ops() if o.get_type() == "data"]
        log("XMODEL_GRAPH", gx.get_name(), "ops", len(gx.get_ops()), "inputs", ins)
    except Exception as e:
        log("XMODEL_GRAPH_INFO_SKIPPED %r" % (e,))
    log("XMODEL_EXPORTED", path, "md5", _md5(path))


# float op types that must never be left outside the DPU subgraph of a deployable xmodel
_HEAVY_OPS = ("conv", "pool", "eltwise", "concat", "upsample", "resize", "relu", "leaky", "hard-", "hard_",
              "matmul", "reduction", "pad", "aten", "::", "silu", "swish", "sigmoid", "scale", "batchnorm")


def xmodel_devices(path):
    """[(device, number of ops, sorted op types)] of a compiled xmodel, read with xir."""
    import xir
    g = xir.Graph.deserialize(path)
    out = []
    for s in g.get_root_subgraph().toposort_child_subgraph():
        dev = s.get_attr("device").upper() if s.has_attr("device") else "?"
        types = sorted({o.get_type() for o in s.get_ops()})
        out.append((dev, len(s.get_ops()), types))
    return out


def mode_compile(args):
    """vai_c_xir, with the deploy gate in code. PASS needs ALL of:
      * vai_c_xir return code 0;
      * the log line 'DPU subgraph number N' with N exactly 1 (the number is parsed: a
        substring test for 'number 1' would also accept 10 to 19 subgraphs);
      * no 'aten::' anywhere in the log;
      * the compiled file itself (read with xir) holds exactly one DPU subgraph and no
        conv / pool / add / concat / resize / activation op in a CPU subgraph."""
    assert args.xmodel and args.arch_json, "--xmodel and --arch_json are required"
    assert os.path.isfile(args.xmodel), "no such xmodel: %s" % args.xmodel
    assert os.path.isfile(args.arch_json), "no such arch.json: %s" % args.arch_json
    name = args.net_name or os.path.splitext(os.path.basename(args.xmodel))[0].replace("_int", "")
    os.makedirs(args.out, exist_ok=True)
    out_dir = os.path.join(args.out, "compiled_" + name)
    if os.path.exists(os.path.join(out_dir, name + ".xmodel")):          # an earlier compile is kept
        out_dir += "_" + time.strftime("%Y%m%d_%H%M%S")
    cmd = ["vai_c_xir", "-x", args.xmodel, "-a", args.arch_json, "-o", out_dir, "-n", name]
    log("COMPILE", " ".join(cmd), "input_md5", _md5(args.xmodel), "arch", open(args.arch_json).read().strip())
    env = dict(os.environ, GLOG_v="1")
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, env=env)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "compile_%s.log" % name), "w") as f:
        f.write(p.stdout)
    lines = p.stdout.splitlines()
    for l in lines:
        if "subgraph number" in l or "Target architecture" in l or "op num" in l:
            log(l.strip())
    m = re.findall(r"DPU subgraph number\s+(\d+)", p.stdout)
    n_dpu_log = int(m[-1]) if m else -1
    bad = [l for l in lines if "aten::" in l]
    why = []
    if p.returncode != 0:
        why.append("vai_c_xir rc %d" % p.returncode)
    if n_dpu_log != 1:
        why.append("log reports %d DPU subgraphs" % n_dpu_log)
    if bad:
        why.append("%d log lines with aten::" % len(bad))
    compiled = os.path.join(out_dir, name + ".xmodel")
    if not os.path.isfile(compiled):
        why.append("no compiled file %s" % compiled)
    else:
        try:
            devs = xmodel_devices(compiled)
            n_dpu = sum(1 for d, _, _ in devs if d == "DPU")
            for d, n, types in devs:
                log("SUBGRAPH device=%s ops=%d types=%s" % (d, n, types if d != "DPU" else "(%d types)" % len(types)))
            if n_dpu != 1:
                why.append("compiled file holds %d DPU subgraphs" % n_dpu)
            heavy = sorted({t for d, _, types in devs if d == "CPU" for t in types if any(h in t.lower() for h in _HEAVY_OPS)})
            if heavy:
                why.append("network ops left on the CPU: %s" % heavy)
        except Exception as e:                             # xir missing: the log criteria above still decide
            log("XIR_CHECK_SKIPPED %r" % (e,))
        log("COMPILED", compiled, "md5", _md5(compiled))
    ok = not why
    log("COMPILE_RC=%d dpu_subgraphs_in_log=%d aten_lines=%d RESULT=%s %s" %
        (p.returncode, n_dpu_log, len(bad), "PASS" if ok else "FAIL", "; ".join(why)))
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["selftest", "fp32", "ptq", "qat", "export", "compile"])
    add_common_args(ap)
    ap.add_argument("--quant", choices=["ptq", "qat"], default="qat", help="export: which quantization to export")
    ap.add_argument("--qat_ckpt", default="")
    ap.add_argument("--seg", default="Full")
    ap.add_argument("--fast_ft", action="store_true", help="ptq: nndct fast-finetune (variant surrogate)")
    ap.add_argument("--recalib", action="store_true")
    ap.add_argument("--for_qat", action="store_true", help="ptq: calibrate the module-op graph that QAT will use")
    ap.add_argument("--try_qat", action="store_true", help="selftest: also build the nndct QAT graphs")
    # training
    ap.add_argument("--train_dir", default="")
    ap.add_argument("--train_limit", type=int, default=0)
    ap.add_argument("--val_dir", default="")
    ap.add_argument("--ann", default="")
    ap.add_argument("--val_limit", type=int, default=500)
    ap.add_argument("--val_every", type=int, default=2)
    ap.add_argument("--data", default="", help="fp32: Ultralytics dataset yaml")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--lr", type=float, default=2e-5, help="qat: weight lr (AdamW); fp32: lr0")
    ap.add_argument("--lr_q", type=float, default=1e-3, help="qat: quantizer-parameter lr")
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--w_box", type=float, default=2.0)
    ap.add_argument("--w_cls", type=float, default=1.0)
    ap.add_argument("--w_feat", type=float, default=1.0)
    ap.add_argument("--optimizer", default="SGD", help="fp32: Ultralytics optimizer name")
    ap.add_argument("--warmup", type=float, default=3.0, help="fp32: Ultralytics warmup_epochs (1 for a short fine-tune)")
    ap.add_argument("--warmup_bias_lr", type=float, default=0.0,
                    help="fp32: Ultralytics warmup_bias_lr. 0.0 = biases warm up from zero like the weights. The "
                         "Ultralytics default 0.1 destroys trained weights in the first iterations (measured in "
                         "jobs 1659531 / 1659580: the loss of a 30 mAP model doubled within 30 iterations)")
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0, help="fp32: Ultralytics training seed (0 = Ultralytics default)")
    ap.add_argument("--fraction", type=float, default=1.0,
                    help="fp32: Ultralytics `fraction` = share of the train images used (1.0 = all). Below 1.0 is a "
                         "smoke run only (added 2026-11-21 for the CPU smoke of the long-run chains), never a result")
    ap.add_argument("--resume", default="")
    # compile
    ap.add_argument("--xmodel", default="")
    ap.add_argument("--arch_json", default="")
    ap.add_argument("--net_name", default="")
    args = ap.parse_args()
    if not torch.cuda.is_available() and str(args.device).startswith("cuda"):
        args.device = "cpu"
    # absolute paths: the nndct work folders are entered with chdir (in_dir)
    args.out = os.path.abspath(args.out)
    for k in ("ckpt", "base", "qat_ckpt", "resume", "xmodel", "arch_json", "calib_dir", "train_dir", "val_dir",
              "ann", "data", "dpu_block_dir"):
        v = getattr(args, k)
        if v and os.path.exists(v):
            setattr(args, k, os.path.abspath(v))
    global HEAD_SEG, TAPS
    TAPS = bool(args.taps)
    HEAD_SEG = args.head_seg
    log("ARGS", json.dumps(vars(args), sort_keys=True))
    {"selftest": mode_selftest, "fp32": mode_fp32, "ptq": mode_ptq, "qat": mode_qat,
     "export": mode_export, "compile": mode_compile}[args.mode](args)


if __name__ == "__main__":
    main()
