#!/usr/bin/env python3
# y11_split.py -- YOLO11 as a real-attention split model (two DPU graphs around one engine block) for train_qat.py and eval_coco.py.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
import os
import sys

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

ACTIVE = False      # True after apply() found a YOLO11 base


def is_y11_net(net):
    return not hasattr(net.model[-1], "one2one_cv2")


def is_y11_base(base):
    from ultralytics import YOLO
    return is_y11_net(YOLO(base).model)


def _base_from_argv(argv):
    for i, a in enumerate(argv):
        if a == "--base" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--base="):
            return a.split("=", 1)[1]
    return ""


class RawNet11(nn.Module):
    """Original Ultralytics modules, float. Returns ([(box64, cls)] x nl, [P3, P4, P5])."""

    def __init__(self, net):
        super().__init__()
        self.net, self.L = net, net.model
        self.n = len(self.L) - 1
        self.head = self.L[-1]

    def forward(self, img):
        import train_qat as tq
        y = []
        for i in range(self.n):
            x = img if i == 0 else tq._route(self.L[i], i, y)
            y.append(self.L[i](x))
        feats = [y[j] for j in tq._refs(self.head, self.n)]
        return [(self.head.cv2[i](feats[i]), self.head.cv3[i](feats[i])) for i in range(self.head.nl)], feats


class QHeadDFL(nn.Module):
    """YOLO11 head convs, box (4 * reg_max DFL logits) and class (nc logits) as separate tensors per scale."""

    def __init__(self, det, head_out="split"):
        super().__init__()
        assert head_out == "split", "YOLO11: only --head_out split is defined"
        self.nl = int(det.nl)
        self.box = nn.ModuleList([det.cv2[i] for i in range(self.nl)])
        self.cls = nn.ModuleList([det.cv3[i] for i in range(self.nl)])
        self.n_out = 2 * self.nl

    def forward(self, feats):
        outs = []
        for i in range(self.nl):
            outs += [self.box[i](feats[i]), self.cls[i](feats[i])]
        return outs


class SegB(nn.Module):
    """(o, v, a, b, skips...) -> head tensors of every scale. Class name SegB on purpose: nndct names the exported
    file after the module class (SegB_int.xmodel), which train_qat.mode_export checks."""

    def __init__(self, net, q, ia, skips_in, head_out):
        super().__init__()
        import train_qat as tq
        L = net.model
        n = len(L) - 1
        self.ia, self.n, self.skips_in = ia, n, skips_in
        self.tail = tq.PSATail(L[ia].m[0], q)
        self.cat_a, self.cv2a = tq.Cat(q), L[ia].cv2
        self.body = nn.ModuleList([tq.qsafe(L[i], q) for i in range(ia + 1, n)])
        self.routes = [L[i].f for i in range(ia + 1, n)]
        self.href = tq._refs(L[-1], n)
        self.head = QHeadDFL(L[-1], head_out)
        self.qin = nn.ModuleList([tq._stub(q, "q") for _ in range(4 + len(skips_in))])
        self.dq = nn.ModuleList([tq._stub(q, "dq") for _ in range(self.head.n_out)])

    def forward(self, o, v, a, b, *skips):
        ins = [self.qin[k](t) for k, t in enumerate((o, v, a, b) + tuple(skips))]
        o, v, a, b = ins[:4]
        y = {j: ins[4 + k] for k, j in enumerate(self.skips_in)}
        y[self.ia] = self.cv2a(self.cat_a([a, self.tail(o, v, b)]))
        for k, i in enumerate(range(self.ia + 1, self.n)):
            f = self.routes[k]
            inp = y[i - 1] if f == -1 else (y[f] if isinstance(f, int) else
                                            [(y[i - 1] if j == -1 else y[j]) for j in f])
            y[i] = self.body[k](inp)
        outs = self.head([y[j] for j in self.href])
        return tuple(self.dq[k](x) for k, x in enumerate(outs))


class Student11(nn.Module):
    """YOLO11 split model as two DPU graphs + the attention core. Same interface as train_qat.Student:
    forward(img, capture) -> ([(box64, cls)] x nl, None); .graphs, ._pack, .late, .variant."""

    def __init__(self, net, variant, head_out="split", q=False, attn_ebits=0, head_seg=None):
        super().__init__()
        import train_qat as tq
        assert variant == "split", "YOLO11: only --variant split"
        assert head_out == "split", "YOLO11: only --head_out split"
        self.variant, self.head_out, self.attn_ebits, self.late = variant, head_out, attn_ebits, None
        L, n = net.model, len(net.model) - 1
        self.nl = int(L[-1].nl)
        sites = [i for i, m in enumerate(L) if type(m).__name__ == "C2PSA"]
        assert len(sites) == 1 and len(L[sites[0]].m) == 1, "YOLO11: expected one C2PSA with one PSABlock, got %s" % sites
        ia = sites[0]
        at = L[ia].m[0].attn
        assert type(at).__name__ == "Attention", "variant split needs the real Attention module"
        n_attn = sum(1 for m in net.modules() if type(m).__name__ == "Attention")
        assert n_attn == 1, "YOLO11 split expects exactly one Attention, found %d" % n_attn
        self.acfg = [dict(nh=int(at.num_heads), kd=int(at.key_dim), hd=int(at.head_dim), scale=float(at.scale))]
        skips_a = sorted({j for i in range(ia + 1, n + 1) for j in tq._refs(L[i], i) if j < ia})
        self.n_skip_a = len(skips_a)
        self.use_taps, self.c_a = bool(tq.TAPS), int(L[ia].c)
        self.graphs = nn.ModuleDict({"SegA": tq.SegA(net, q, ia, skips_a),
                                     "SegB": SegB(net, q, ia, skips_a, head_out)})
        tq.log("Y11_SPLIT C2PSA at layer %d, skips %s, attention %s, taps %s" % (ia, skips_a, self.acfg[0], self.use_taps))

    def _pack(self, raw):
        return [(raw[2 * i], raw[2 * i + 1]) for i in range(self.nl)]

    def forward(self, img, capture=None):
        import train_qat as tq
        G = self.graphs
        ya = G["SegA"](img)
        if self.use_taps:
            sk, (t, qkv) = ya[:self.n_skip_a], ya[self.n_skip_a:]
            a, b = t[:, :self.c_a], t[:, self.c_a:]
        else:
            sk, (a, b, qkv) = ya[:self.n_skip_a], ya[self.n_skip_a:]
        o, v = tq.attention_core(qkv, ebits=self.attn_ebits, **self.acfg[0])
        in_b = (o, v, a, b) + tuple(sk)
        yb = G["SegB"](*in_b)
        if capture is not None:
            capture.update(SegA=(img,), SegB=in_b)
        return self._pack(list(yb)), None


def build_float_model_y11(variant, base, ckpt="", act="leaky", dpu_block_dir="", fuse=True, nc=0):
    """train_qat.build_float_model for a YOLO11 base: same steps (stock -> [nc head] -> activation swap ->
    load ckpt -> [fuse]) without the NMS-free-head asserts."""
    import train_qat as tq
    from ultralytics import YOLO
    assert variant == "split", "YOLO11: only --variant split"
    net = YOLO(base).model.float()
    if nc and int(nc) != int(net.model[-1].nc):
        net = tq.with_nc(net, nc)
    nsw = tq.swap_activation(net, act)
    if ckpt:
        sd = tq._state_dict_of(torch.load(ckpt, map_location="cpu", weights_only=False))
        sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
        miss, unexp = net.load_state_dict(sd, strict=False)
        assert not miss and not unexp, "checkpoint does not match the built model: missing %s unexpected %s" % (
            list(miss)[:5], list(unexp)[:5])
    net.eval()
    if fuse:
        net.fuse(verbose=False)
    head = net.model[-1]
    assert int(getattr(head, "reg_max", 16)) == 16, "decode assumes reg_max = 16 (YOLO11)"
    tq.log("BUILT family=y11 variant=%s act=%s swaps=%d ckpt=%s fused=%s keys=%d" %
           (variant, act, nsw, os.path.basename(ckpt) if ckpt else "-", fuse, len(net.state_dict())))
    return net


def apply(tq, yc=None, base=None):
    """Swap the YOLO26-only names of train_qat (and y26_common for decoding) when `base` is a YOLO11 checkpoint."""
    global ACTIVE
    base = base or _base_from_argv(sys.argv)
    if not base or not os.path.exists(base) or not is_y11_base(base):
        tq.log("Y11_PATCH not applied (base %r is not a YOLO11 checkpoint)" % base)
        return False
    ACTIVE = True
    _orig_student = tq.Student
    tq.build_float_model = build_float_model_y11
    tq.RawNet = RawNet11
    tq.Student = Student11
    tq.graph_names = lambda variant: ["SegA", "SegB"]
    if yc is not None:
        hd = os.path.join(HERE, "..", "harness")
        if hd not in sys.path:
            sys.path.insert(0, hd)
        import y11_decode
        y11_decode.patch(yc)
    tq.log("Y11_PATCH applied: build_float_model, RawNet, Student, graph_names (SegA, SegB)%s" %
           (", y26_common.split_levels / decode_e2e -> DFL + NMS" if yc is not None else ""))
    return True


def selftest(base, act="leaky", imgsz=512):
    """Float check, CPU: Student11 (with and without taps) == RawNet11 == Ultralytics' own forward."""
    import train_qat as tq
    torch.manual_seed(0)
    x = torch.rand(2, 3, imgsz, imgsz)
    ok = True
    for taps in (False, True):
        tq.TAPS = taps
        net = build_float_model_y11("split", base, "", act, fuse=True)
        raw = RawNet11(net).eval()
        st = Student11(net, "split").eval()
        with torch.no_grad():
            r, _ = raw(x)
            s, _ = st(x)
            ref = net(x)                         # Ultralytics eval forward: (y [B, 4+nc, A], x) decoded
        d = max(float((a - b).abs().max()) for (ra, rb), (sa, sb) in zip(r, s) for a, b in ((ra, sa), (rb, sb)))
        # Ultralytics' own decode of the same raw tensors, against the host DFL decode
        hd = os.path.join(HERE, "..", "harness")
        sys.path.insert(0, hd)
        import y11_decode
        dec = y11_decode.dfl_decode_torch(r, net.model[-1].stride.tolist(), imgsz)
        yref = ref[0] if isinstance(ref, (tuple, list)) else ref
        dd = float((dec - yref).abs().max())
        tq.log("Y11_SELFTEST taps=%s student_vs_raw_max_abs=%.3e host_dfl_vs_ultralytics_max_abs=%.3e shapes=%s" %
               (taps, d, dd, [tuple(t.shape) for p in s for t in p]))
        ok &= d < 1e-4 and dd < 1e-2
    tq.TAPS = False
    tq.log("Y11_SELFTEST", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    import train_qat  # noqa: F401
    sys.exit(0 if selftest(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "leaky",
                           int(sys.argv[3]) if len(sys.argv) > 3 else 512) else 1)
