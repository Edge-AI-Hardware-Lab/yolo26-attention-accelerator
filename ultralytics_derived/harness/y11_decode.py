#!/usr/bin/env python3
# y11_decode.py -- Host decode of the YOLO11 head (DFL, reg_max 16, class-aware NMS) for the accuracy harness.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
import math

import numpy as np

REG_MAX = 16
_ORIG = {}


def split_levels_y11(tensors, scales, imgsz=640, nc=80, late=None):
    import y26_common as yc
    chans = [np.asarray(t).shape[-1] for t in tensors]
    if 4 * REG_MAX not in chans or nc == 4 * REG_MAX:
        return _ORIG["split_levels"](tensors, scales, imgsz=imgsz, nc=nc, late=late)
    by_h = {}
    in_h = int(imgsz[0]) if isinstance(imgsz, (tuple, list)) else int(imgsz)
    for t, s in zip(tensors, scales):
        t = yc._hwc(t)
        h, w, c = t.shape
        lv = by_h.setdefault(h, {"h": h, "w": w, "stride": in_h // h})
        if c == nc:
            lv["cls"], lv["cls_scale"] = t, float(s)
        elif c == 4 * REG_MAX:
            lv["dfl"], lv["dfl_scale"] = t, float(s)
        else:
            raise AssertionError("YOLO11 head tensor with %d channels (expected %d or %d)" % (c, nc, 4 * REG_MAX))
    levels = [by_h[h] for h in sorted(by_h, reverse=True)]
    for lv in levels:
        assert "cls" in lv and "dfl" in lv, "stride %d: missing class or DFL tensor" % lv["stride"]
    return levels


def _dfl(logits):
    """logits [K, 4*REG_MAX] float -> distances [K, 4] (softmax expectation per side)."""
    x = logits.reshape(-1, 4, REG_MAX)
    x = x - x.max(axis=2, keepdims=True)
    e = np.exp(x)
    return (e * np.arange(REG_MAX, dtype=np.float32)).sum(2) / e.sum(2)


def decode_y11(levels, conf=0.001, max_det=300, nc=80, iou_thr=0.7, max_nms=30000):
    import y26_common as yc
    if not any("dfl" in lv for lv in levels):
        return _ORIG["decode_e2e"](levels, conf=conf, max_det=max_det, nc=nc)
    thr_logit = math.log(conf / (1.0 - conf))
    cand = []
    for li, lv in enumerate(levels):
        c2 = lv["cls"].reshape(-1, nc)
        i, j = np.nonzero(c2.astype(np.float32) * lv["cls_scale"] > thr_logit)     # sigmoid(x) > conf
        if i.size:
            cand.append((np.full(i.size, li, np.int32), i, j, c2[i, j].astype(np.float32) * lv["cls_scale"]))
    if not cand:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int32)
    L, I, J, V = [np.concatenate(x) for x in zip(*cand)]
    if V.size > max_nms:                                   # the validator keeps the max_nms best before NMS
        top = np.argpartition(-V, max_nms - 1)[:max_nms]
        L, I, J, V = L[top], I[top], J[top], V[top]
    B, S, C = [], [], []
    for li, lv in enumerate(levels):
        sel = L == li
        if not sel.any():
            continue
        i, j = I[sel], J[sel]
        ui, inv = np.unique(i, return_inverse=True)        # DFL once per anchor, not per (anchor, class)
        d = _dfl(lv["dfl"].reshape(-1, 4 * REG_MAX)[ui].astype(np.float32) * lv["dfl_scale"])[inv]
        gy, gx = np.divmod(i, lv["w"])
        cx, cy, st = gx + 0.5, gy + 0.5, float(lv["stride"])
        B.append(np.stack([(cx - d[:, 0]) * st, (cy - d[:, 1]) * st, (cx + d[:, 2]) * st, (cy + d[:, 3]) * st], 1))
        S.append(1.0 / (1.0 + np.exp(-np.clip(V[sel], -50.0, 50.0))))
        C.append(j)
    B, S, C = np.concatenate(B).astype(np.float32), np.concatenate(S).astype(np.float32), np.concatenate(C)
    k = yc.nms_classwise(B, S, C, iou_thr, max_det)
    return B[k], S[k], C[k].astype(np.int32)


def dfl_decode_torch(raw, strides, imgsz):
    """Selftest helper: raw = [(box64 [B,64,H,W], cls [B,nc,H,W])] -> [B, 4+nc, A] (xywh pixels, sigmoid scores),
    the layout of Ultralytics' Detect eval output, through the same math as decode_y11."""
    import torch
    out = []
    for (b, c), s in zip(raw, strides):
        B_, _, H, W = b.shape
        x = b.reshape(B_, 4, REG_MAX, H * W).softmax(2)
        d = (x * torch.arange(REG_MAX, dtype=x.dtype).view(1, 1, REG_MAX, 1)).sum(2)        # [B, 4, A]
        gy, gx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
        ax, ay = gx.reshape(-1).float() + 0.5, gy.reshape(-1).float() + 0.5
        x1, y1, x2, y2 = ax - d[:, 0], ay - d[:, 1], ax + d[:, 2], ay + d[:, 3]
        box = torch.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], 1) * float(s)
        out.append(torch.cat([box, c.reshape(B_, c.shape[1], H * W).sigmoid()], 1))
    return torch.cat(out, 2)


def patch(yc):
    if "split_levels" not in _ORIG:
        _ORIG["split_levels"], _ORIG["decode_e2e"] = yc.split_levels, yc.decode_e2e
    yc.split_levels = split_levels_y11
    yc.decode_e2e = decode_y11
