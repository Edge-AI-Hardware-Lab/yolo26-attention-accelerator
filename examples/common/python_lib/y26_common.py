#!/usr/bin/env python3
# y26_common.py -- Pre- and post-processing shared by the accuracy harness and the board pipelines (letterbox, INT8 input table, NMS-free and zoo decodes, NMS, COCO scoring).
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
import json
import math
import numpy as np

try:
    import cv2
except Exception:  # eval of a ready detections JSON does not need OpenCV
    cv2 = None

COCO80_TO_91 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
                27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51,
                52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77,
                78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90]

# Ultralytics / AMD yolov5 COCO anchors (pixels at 640), P3, P4, P5. Override from the
# model's prototxt (`biases:`) when it differs.
YOLOV5_ANCHORS = [[10, 13, 16, 30, 33, 23], [30, 61, 62, 45, 59, 119], [116, 90, 156, 198, 373, 326]]


# --------------------------------------------------------------------------- preprocessing
def letterbox(img, size=640, pad_value=114, center=True, long_side=None):
    """Long side -> `size` (INTER_LINEAR, same rounding as Ultralytics load_image), then a
    pad to size x size. center=True: centred pad, same rounding as Ultralytics LetterBox
    (YOLO26, yolov5, OFA-YOLO, yolov4-csp). center=False: image at the top-left corner, pad
    at the right/bottom, which is what YOLOX and AMD's yolovx library use.
    size may also be (H, W) with long_side given: the image is resized to `long_side` and
    centred on an H x W canvas. That is Ultralytics' rectangular val batch (eval_coco.py
    --rect, used only to prove the harness against Ultralytics val; the DPU input is square).
    Returns (canvas uint8 HxWx3 in the input channel order, gain, (left, top))."""
    h0, w0 = img.shape[:2]
    if isinstance(size, (tuple, list)):
        ch, cw = int(size[0]), int(size[1])
        size = int(long_side or max(ch, cw))
    else:
        ch = cw = size = int(size)
    r = size / max(h0, w0)
    if r != 1:
        nw, nh = min(math.ceil(w0 * r), size), min(math.ceil(h0 * r), size)
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    else:
        nw, nh = w0, h0
    assert nh <= ch and nw <= cw, "image %dx%d does not fit the %dx%d canvas" % (nh, nw, ch, cw)
    if center:
        dw, dh = (cw - nw) / 2.0, (ch - nh) / 2.0
        top, left = int(round(dh - 0.1)), int(round(dw - 0.1))
    else:
        top, left = 0, 0
    canvas = np.full((ch, cw, 3), pad_value, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = img
    return canvas, nh / float(h0), (left, top)


def letterbox_gain_xy(h0, w0, size):
    """(new_w / w0, new_h / h0) of the resize letterbox() does for a long side of `size`: the exact scale of each
    axis. letterbox() itself returns only new_h / h0, and the two differ because each side is rounded up to a whole
    pixel on its own. The difference is under 0.1 % for most COCO and VOC images, but a KITTI frame (1242 x 375)
    becomes 512 x 155 at 512 px: 0.41224 in x, 0.41333 in y, so one gain puts a box at the right edge 3 px off in
    the original image. Measured on a KITTI model (8-epoch test run, FP32, mAP50-95 by the Ultralytics rule):
    37.85 with one gain, 38.92 with the two gains, at the 512 square; 37.77 and 38.82 on Ultralytics' rectangular
    batches, where Ultralytics' own val gives 38.75. mAP50 does
    not move (62.1 to 63.0 in all five)."""
    size = int(size)
    r = size / max(h0, w0)
    if r != 1:
        nw, nh = min(math.ceil(w0 * r), size), min(math.ceil(h0 * r), size)
    else:
        nw, nh = w0, h0
    return nw / float(w0), nh / float(h0)


def make_input_lut(fix_point, mean=(0.0, 0.0, 0.0), scale=(1 / 255.0, 1 / 255.0, 1 / 255.0), rounding="half_up"):
    """256x3 int8 table: q = clip(R((x - mean) * scale * 2^fix_point), -128, 127), column c
    for channel c of the image that is looked up.
    rounding "half_up" = floor(v + 0.5): the rule vai_q_pytorch applies to activations and to
    the network input (nndct fix-neuron method 2), so the board input equals the quantizer
    simulation bit for bit. (np.round is half-to-even and differs on exact .5 values, which
    occur for every odd pixel when scale * 2^fix_point = 0.5, e.g. YOLOX.)
    rounding "trunc" = C cast toward zero: what AMD's Vitis AI Library does by default
    (NormalizeInputData without XLNX_ENABLE_ROUND_SETINPUT); for reproducing AMD's pipeline."""
    assert rounding in ("half_up", "trunc"), rounding
    x = np.arange(256, dtype=np.float64)
    lut = np.zeros((256, 3), dtype=np.int8)
    for c in range(3):
        v = (x - mean[c]) * scale[c] * (2.0 ** fix_point)
        q = np.floor(v + 0.5) if rounding == "half_up" else np.trunc(v)
        lut[:, c] = np.clip(q, -128, 127).astype(np.int8)
    return lut


def quantize_input(img_hwc_uint8, lut):
    """img in the channel order the model expects (RGB for YOLO26). Returns int8 HxWx3."""
    out = np.empty(img_hwc_uint8.shape, dtype=np.int8)
    for c in range(3):
        out[..., c] = lut[:, c][img_hwc_uint8[..., c]]
    return out


def unletterbox(boxes, gain, pad, w0, h0):
    """xyxy in letterbox pixels -> original image pixels, clipped (Ultralytics scale_boxes).
    gain: one number (the height ratio returned by letterbox, as always), or (gain_x, gain_y) from
    letterbox_gain_xy for the exact inverse of the resize."""
    b = boxes.astype(np.float32).copy()
    b[:, [0, 2]] -= pad[0]
    b[:, [1, 3]] -= pad[1]
    if isinstance(gain, (tuple, list)):
        b[:, [0, 2]] /= gain[0]
        b[:, [1, 3]] /= gain[1]
    else:
        b /= gain
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, w0)
    b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, h0)
    return b


# --------------------------------------------------------------------------- YOLO26 decode
def _hwc(a):
    a = np.asarray(a)
    if a.ndim == 4:
        assert a.shape[0] == 1, "decode works on one image at a time"
        a = a[0]
    assert a.ndim == 3, "expected HxWxC (NHWC) head tensor, got %s" % (a.shape,)
    return a


def split_levels(tensors, scales, imgsz=640, nc=80, late=None):
    """tensors: list of NHWC head tensors (int8 from the DPU or float32 from torch, any order).
    scales:  list of floats, real = raw * scale (2^-fix_point for int8, 1.0 for float).
    late:    optional dict {stride: (W [4,Cf], b [4])} for the late-box head (the DPU emits
             the Cf-channel feature in front of the last 1x1 regression conv and the host
             applies that conv in float on the selected anchors only).
    Returns a list of level dicts sorted by stride (8, 16, 32)."""
    by_h = {}
    in_h = int(imgsz[0]) if isinstance(imgsz, (tuple, list)) else int(imgsz)   # (H, W) for a rectangular input
    for t, s in zip(tensors, scales):
        t = _hwc(t)
        h, w, c = t.shape
        lv = by_h.setdefault(h, {"h": h, "w": w, "stride": in_h // h})
        if c == 4 + nc:                                  # legacy concatenated [box, cls]
            lv["box"], lv["box_scale"] = t[..., :4], float(s)
            lv["cls"], lv["cls_scale"] = t[..., 4:], float(s)
        elif c == nc:
            lv["cls"], lv["cls_scale"] = t, float(s)
        elif c == 4:
            lv["box"], lv["box_scale"] = t, float(s)
        else:                                            # late-box feature
            lv["feat"], lv["feat_scale"] = t, float(s)
    levels = [by_h[h] for h in sorted(by_h, reverse=True)]
    for lv in levels:
        assert "cls" in lv, "no class tensor for stride %d" % lv["stride"]
        if "box" not in lv:
            assert "feat" in lv and late is not None and lv["stride"] in late, \
                "stride %d: no 4-ch box tensor and no late-box weights" % lv["stride"]
            lv["late_w"], lv["late_b"] = [np.asarray(x, np.float32) for x in late[lv["stride"]]]
    return levels


def _topk_desc(v, k):
    k = min(k, v.size)
    if k < v.size:
        idx = np.argpartition(-v, k - 1)[:k]
    else:
        idx = np.arange(v.size)
    return idx[np.argsort(-v[idx], kind="stable")]


def decode_e2e(levels, conf=0.001, max_det=300, nc=80):
    """NMS-free YOLO26 decode, the same two-stage selection as Ultralytics
    Detect.postprocess (end2end): (1) the max_det anchors with the highest class score,
    (2) the max_det highest (anchor, class) pairs among them. reg_max = 1, so the box
    tensor holds l,t,r,b distances in grid units: x1 = (gx + 0.5 - l) * stride, ...
    Returns (boxes xyxy float32 in letterbox pixels, scores, class ids), score-sorted."""
    maxs, sizes = [], []
    for lv in levels:
        c2 = lv["cls"].reshape(-1, nc)
        maxs.append(c2.max(axis=1).astype(np.float32) * lv["cls_scale"])   # raw max, then scale
        sizes.append(c2.shape[0])
    m = np.concatenate(maxs)
    sel = _topk_desc(m, max_det)
    offs = np.concatenate([[0], np.cumsum(sizes)])
    logits = np.empty((sel.size, nc), np.float32)
    boxes = np.empty((sel.size, 4), np.float32)
    for li, lv in enumerate(levels):
        pos = np.nonzero((sel >= offs[li]) & (sel < offs[li + 1]))[0]
        if pos.size == 0:
            continue
        loc = sel[pos] - offs[li]
        logits[pos] = lv["cls"].reshape(-1, nc)[loc].astype(np.float32) * lv["cls_scale"]
        if "box" in lv:
            d = lv["box"].reshape(-1, 4)[loc].astype(np.float32) * lv["box_scale"]
        else:
            f = lv["feat"].reshape(-1, lv["feat"].shape[-1])[loc].astype(np.float32) * lv["feat_scale"]
            d = f @ lv["late_w"].T + lv["late_b"]
        gy, gx = np.divmod(loc, lv["w"])
        cx, cy, st = gx + 0.5, gy + 0.5, float(lv["stride"])
        boxes[pos, 0] = (cx - d[:, 0]) * st
        boxes[pos, 1] = (cy - d[:, 1]) * st
        boxes[pos, 2] = (cx + d[:, 2]) * st
        boxes[pos, 3] = (cy + d[:, 3]) * st
    flat = logits.reshape(-1)
    j = _topk_desc(flat, max_det)
    score = 1.0 / (1.0 + np.exp(-np.clip(flat[j], -50.0, 50.0)))
    keep = score > conf
    return boxes[j // nc][keep], score[keep].astype(np.float32), (j % nc)[keep].astype(np.int32)


# --------------------------------------------------------------------------- AMD Model Zoo decodes
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


# "cv2": classes with more than 8 candidates go through cv2.dnn.NMSBoxes (C++); "numpy": pure NumPy.
# Both are checked against nms_classwise_ref by selftest_nms.py.
NMS_BACKEND = "cv2"


def nms_classwise(boxes, scores, cls, iou_thr=0.65, max_det=300, max_wh=7680.0, max_nms=30000):
    """Greedy class-aware NMS, one class at a time. Same result as nms_classwise_ref (the
    class-offset form): a box is only ever suppressed by a higher-scoring box of its
    own class, so each class can be finished on its own and the max_det cut taken afterwards
    in global score order. The reference form costs 0.78 s
    per image on the A53 at conf 0.001 (map mode) because every kept box was compared with the
    candidates of all 80 classes, and the pure NumPy per-class form still 0.2 s (yolov5-nano) to over
    1 s (yolov6m, no objectness gate), so the classes are handed to OpenCV when it is there.
    The candidates are taken in growing prefixes of the score order (4 x max_det, then x 4 ...): a
    greedy decision depends only on higher-scoring boxes, so as soon as a prefix has kept max_det
    boxes those are the final answer and the low-score tail is never touched.
    `selftest_nms.py` checks every form against the reference."""
    if boxes.shape[0] == 0:
        return np.zeros((0,), np.int64)
    order_all = np.argsort(-scores, kind="stable")[:max_nms]
    k = min(order_all.size, max(4 * max_det, 1024))
    while True:
        pos = _nms_prefix(boxes, scores, cls, order_all[:k], iou_thr, max_det)
        if pos.size >= max_det or k >= order_all.size:
            return order_all[pos[:max_det]].astype(np.int64)
        k = min(order_all.size, 4 * k)


def _nms_prefix(boxes, scores, cls, order, iou_thr, max_det):
    """Per-class greedy NMS of the candidates `order` (score-descending). Returns the kept
    positions inside `order`, ascending (= score-descending)."""
    b = boxes[order].astype(np.float64)
    c = np.asarray(cls)[order]
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    by_cls = np.argsort(c, kind="stable")                # inside a class: still score-descending
    bounds = np.nonzero(np.diff(c[by_cls]))[0] + 1
    kept = []
    fast = NMS_BACKEND == "cv2" and cv2 is not None and hasattr(cv2, "dnn")
    if fast:
        xywh = np.concatenate([b[:, :2], b[:, 2:] - b[:, :2]], 1)
        sc = np.asarray(scores, np.float64)[order]
        fast = float(sc.min()) > 0.0                     # NMSBoxes drops scores <= its threshold (0 is its minimum)
    for g in np.split(by_cls, bounds):
        n = g.size
        if n == 1:
            kept.append(g)
            continue
        if fast and n > 8:                               # OpenCV greedy NMS in C++ (same rule: IoU > thr suppresses)
            k = cv2.dnn.NMSBoxes(xywh[g], sc[g], 0.0, float(iou_thr))
            kept.append(g[np.sort(np.asarray(k, dtype=np.int64).reshape(-1))])
            continue
        bg, ag = b[g], area[g]
        if n <= 1024:                                    # whole IoU matrix of the class at once
            iw = np.minimum(bg[:, None, 2], bg[None, :, 2]) - np.maximum(bg[:, None, 0], bg[None, :, 0])
            ih = np.minimum(bg[:, None, 3], bg[None, :, 3]) - np.maximum(bg[:, None, 1], bg[None, :, 1])
            inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
            ok = inter / (ag[:, None] + ag[None, :] - inter + 1e-9) <= iou_thr      # ok[i, j]: i does not suppress j
            alive = np.ones(n, dtype=bool)
            kk = []
            for i in range(n):
                if alive[i]:
                    kk.append(i)
                    if len(kk) >= max_det:                 # a class cannot place more than max_det boxes
                        break
                    alive[i + 1:] &= ok[i, i + 1:]
            kept.append(g[kk])
        else:                                            # very large class: one row per kept box
            alive = np.ones(n, dtype=bool)
            kk = []
            for i in range(n):
                if not alive[i]:
                    continue
                kk.append(i)
                if len(kk) >= max_det:
                    break
                rest = np.nonzero(alive[i + 1:])[0] + i + 1
                if rest.size == 0:
                    break
                iw = np.minimum(bg[i, 2], bg[rest, 2]) - np.maximum(bg[i, 0], bg[rest, 0])
                ih = np.minimum(bg[i, 3], bg[rest, 3]) - np.maximum(bg[i, 1], bg[rest, 1])
                inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
                iou = inter / (ag[i] + ag[rest] - inter + 1e-9)
                alive[rest[iou > iou_thr]] = False
            kept.append(g[kk])
    return np.sort(np.concatenate(kept))                 # ascending position = descending score


def nms_classwise_ref(boxes, scores, cls, iou_thr=0.65, max_det=300, max_wh=7680.0, max_nms=30000):
    """Reference form: greedy NMS with the class-offset trick (boxes of
    different classes never overlap). Kept for selftest_nms.py."""
    if boxes.shape[0] == 0:
        return np.zeros((0,), np.int64)
    order = np.argsort(-scores, kind="stable")[:max_nms]
    # float64: with a 7680 px offset per class, float32 would round box edges to 1/16 px
    b = boxes[order].astype(np.float64) + (cls[order].astype(np.float64) * max_wh)[:, None]
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    alive = np.ones(order.size, dtype=bool)
    keep = []
    for i in range(order.size):
        if not alive[i]:
            continue
        keep.append(order[i])
        if len(keep) >= max_det:
            break
        rest = np.nonzero(alive[i + 1:])[0] + i + 1
        if rest.size == 0:
            break
        xx1 = np.maximum(b[i, 0], b[rest, 0]); yy1 = np.maximum(b[i, 1], b[rest, 1])
        xx2 = np.minimum(b[i, 2], b[rest, 2]); yy2 = np.minimum(b[i, 3], b[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (area[i] + area[rest] - inter + 1e-9)
        alive[rest[iou > iou_thr]] = False
    return np.asarray(keep, np.int64)


def decode_yolov5(tensors, scales, imgsz=640, nc=80, anchors=None, conf=0.001, iou_thr=0.65,
                  max_det=300, multi_label=True):
    """AMD Model Zoo yolov5 / OFA-YOLO family: 3 NHWC tensors with na*(5+nc) channels of raw
    logits. xy = (2*sig - 0.5 + grid) * stride, wh = (2*sig)^2 * anchor, score = obj * cls,
    multi-label candidates, class-aware NMS. Anchors, thresholds and the channel layout must
    be checked against the model's own prototxt."""
    anchors = YOLOV5_ANCHORS if anchors is None else anchors
    tl = sorted([(_hwc(t), float(s)) for t, s in zip(tensors, scales)], key=lambda x: -x[0].shape[0])
    # anchors[i] belongs to the i-th tensor in this order (largest map = smallest stride first).
    # bench_board.py builds that order from the prototxt layer_name list, as AMD's library does.
    assert len(anchors) >= len(tl), "%d output tensors but %d anchor groups" % (len(tl), len(anchors))
    B, S, C = [], [], []
    for li, (t, s) in enumerate(tl):
        h, w, ch = t.shape
        na = ch // (5 + nc)
        assert na * (5 + nc) == ch, "yolov5 head: %d channels is not na*(5+%d)" % (ch, nc)
        st = imgsz // h
        a = np.asarray(anchors[li], np.float32).reshape(na, 2)
        p = t.reshape(h * w, na, 5 + nc)
        # objectness gate on raw values first (cheap): sig(obj) > conf  <=>  obj > logit(conf)
        thr = math.log(conf / (1.0 - conf)) / s
        cand = np.nonzero(p[..., 4] > thr)
        if cand[0].size == 0:
            continue
        q = _sigmoid(p[cand].astype(np.float32) * s)
        gy, gx = np.divmod(cand[0], w)
        xy = (q[:, 0:2] * 2.0 - 0.5 + np.stack([gx, gy], 1)) * st
        wh = (q[:, 2:4] * 2.0) ** 2 * a[cand[1]]
        box = np.concatenate([xy - wh / 2, xy + wh / 2], 1)
        sc = q[:, 5:] * q[:, 4:5]
        if multi_label:
            i, j = np.nonzero(sc > conf)
            B.append(box[i]); S.append(sc[i, j]); C.append(j)
        else:
            j = sc.argmax(1); v = sc[np.arange(j.size), j]; k = v > conf
            B.append(box[k]); S.append(v[k]); C.append(j[k])
    if not B:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int32)
    B, S, C = np.concatenate(B), np.concatenate(S), np.concatenate(C)
    k = nms_classwise(B, S, C, iou_thr, max_det)
    return B[k].astype(np.float32), S[k].astype(np.float32), C[k].astype(np.int32)


def decode_yolox(tensors, scales, imgsz=416, nc=80, conf=0.001, iou_thr=0.65, max_det=300, multi_label=True):
    """AMD Model Zoo YOLOX family: 3 NHWC tensors with 5+nc channels [x, y, w, h, obj, cls..]
    of raw values; xy = (v + grid) * stride, wh = exp(v) * stride, score = sig(obj)*sig(cls).
    multi_label=True keeps every class above conf (the same rule as decode_yolov5).
    multi_label=False keeps only the best class of a box, which is what AMD's yolovx library
    and the YOLOX reference evaluation do."""
    tl = sorted([(_hwc(t), float(s)) for t, s in zip(tensors, scales)], key=lambda x: -x[0].shape[0])
    B, S, C = [], [], []
    for t, s in tl:
        h, w, ch = t.shape
        st = imgsz // h
        p = t.reshape(h * w, ch)
        thr = math.log(conf / (1.0 - conf)) / s
        cand = np.nonzero(p[:, 4] > thr)[0]
        if cand.size == 0:
            continue
        q = p[cand].astype(np.float32) * s
        gy, gx = np.divmod(cand, w)
        xy = (q[:, 0:2] + np.stack([gx, gy], 1)) * st
        wh = np.exp(np.clip(q[:, 2:4], -20, 20)) * st
        box = np.concatenate([xy - wh / 2, xy + wh / 2], 1)
        sc = _sigmoid(q[:, 5:]) * _sigmoid(q[:, 4:5])
        if multi_label:
            i, j = np.nonzero(sc > conf)
            B.append(box[i]); S.append(sc[i, j]); C.append(j)
        else:
            j = sc.argmax(1); v = sc[np.arange(j.size), j]; k = v > conf
            B.append(box[k]); S.append(v[k]); C.append(j[k])
    if not B:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int32)
    B, S, C = np.concatenate(B), np.concatenate(S), np.concatenate(C)
    k = nms_classwise(B, S, C, iou_thr, max_det)
    return B[k].astype(np.float32), S[k].astype(np.float32), C[k].astype(np.int32)


def decode_yolov6(tensors, scales, imgsz=640, nc=80, conf=0.001, iou_thr=0.65, max_det=300, multi_label=True,
                  max_nms=30000):
    """AMD Model Zoo yolov6m (prototxt `without_dfl: true`, anchorCnt 1): the DPU subgraph returns,
    per level, one 4-channel tensor (l, t, r, b distances in grid units) and one nc-channel tensor
    of class logits (the sigmoid and the concat are CPU ops behind the DPU subgraph, done here).
    x1 = (gx + 0.5 - l) * stride, ..., score = sig(cls), no objectness; class-aware NMS.
    The tensor layout is the same as the YOLO26 split head, so split_levels() does the grouping.
    Checked on the board against the ground truth."""
    levels = split_levels(tensors, scales, imgsz=imgsz, nc=nc)
    cand = []
    for li, lv in enumerate(levels):
        c2 = lv["cls"].reshape(-1, nc)
        thr = math.log(conf / (1.0 - conf)) / lv["cls_scale"]      # sig(x) > conf  <=>  x > logit(conf)
        if multi_label:
            i, j = np.nonzero(c2 > thr)
        else:
            j = c2.argmax(1)
            i = np.nonzero(c2[np.arange(j.size), j] > thr)[0]
            j = j[i]
        if i.size:
            cand.append((np.full(i.size, li, np.int32), i, j, c2[i, j].astype(np.float32) * lv["cls_scale"]))
    if not cand:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int32)
    L, I, J, V = [np.concatenate(x) for x in zip(*cand)]
    if V.size > max_nms:                                 # without an objectness gate conf 0.001 passes most of
        top = np.argpartition(-V, max_nms - 1)[:max_nms]  # the 672,000 pairs: keep the max_nms best logits
        L, I, J, V = L[top], I[top], J[top], V[top]       # (the same cut the NMS makes) before any box math
    B, S, C = [], [], []
    for li, lv in enumerate(levels):
        sel = L == li
        if not sel.any():
            continue
        i, j = I[sel], J[sel]
        sc = _sigmoid(V[sel])
        d = lv["box"].reshape(-1, 4)[i].astype(np.float32) * lv["box_scale"]
        gy, gx = np.divmod(i, lv["w"])
        cx, cy, st = gx + 0.5, gy + 0.5, float(lv["stride"])
        B.append(np.stack([(cx - d[:, 0]) * st, (cy - d[:, 1]) * st, (cx + d[:, 2]) * st, (cy + d[:, 3]) * st], 1))
        S.append(sc); C.append(j)
    if not B:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int32)
    B, S, C = np.concatenate(B), np.concatenate(S), np.concatenate(C)
    k = nms_classwise(B, S, C, iou_thr, max_det)
    return B[k].astype(np.float32), S[k].astype(np.float32), C[k].astype(np.int32)


# --------------------------------------------------------------------------- COCO json + scoring
def to_coco(image_id, boxes_xyxy, scores, cls, cat_ids=None):
    """Rows in the COCO results format, rounded like Ultralytics pred_to_json.
    cat_ids: category id of class index 0, 1, ... for a dataset that is not COCO (VOC / KITTI);
    None = the COCO 80 -> 91 table, as before."""
    rows = []
    cmap = COCO80_TO_91 if cat_ids is None else cat_ids
    for (x1, y1, x2, y2), s, c in zip(boxes_xyxy.tolist(), scores.tolist(), cls.tolist()):
        rows.append({"image_id": int(image_id), "category_id": cmap[int(c)],
                     "bbox": [round(x1, 3), round(y1, 3), round(x2 - x1, 3), round(y2 - y1, 3)],
                     "score": round(float(s), 5)})
    return rows


def coco_eval(ann_json, dets_json, img_ids=None):
    """The single scoring call. Returns the 12 COCO stats as a list of floats.
    img_ids = the images that were actually run (subset runs). None scores against EVERY
    image of the annotation file, so an image the model missed completely still counts
    (never derive the id list from the detections themselves: that hides empty images)."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt = COCO(ann_json)
    with open(dets_json) as f:
        dets = json.load(f)
    if len(dets) == 0:
        raise RuntimeError("detections file is empty: %s" % dets_json)
    dt = gt.loadRes(dets)
    ev = COCOeval(gt, dt, "bbox")
    if img_ids is not None:
        ev.params.imgIds = sorted(int(i) for i in img_ids)
    ev.evaluate(); ev.accumulate(); ev.summarize()
    return [float(x) for x in ev.stats]
