#!/usr/bin/env python3
# split3.py -- Real-attention split model for a YOLO26 whose C2PSA holds more than one PSABlock (YOLO26l / YOLO26x): N attention blocks, N + 1 DPU graphs.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
usage (self-test, CPU, float):  python split3.py <yolo26l.pt> [act] [imgsz] [ckpt]
"""
import copy
import os
import sys

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

ACTIVE = False      # True after apply() found a base with more than one PSABlock in its C2PSA
NAMES = []          # graph names of the active model, in run order


def _tq():
    import train_qat as tq
    return tq


def n_psa_c2psa(net):
    """Number of PSABlocks in the C2PSA of `net` (0 when there is no C2PSA)."""
    L = net.model
    s = [m for m in L if type(m).__name__ == "C2PSA"]
    return len(s[0].m) if len(s) == 1 else 0


def graph_names_for(k):
    return ["SegA"] + ["SegB%d" % j for j in range(1, k + 1)] + ["SegC"]


def find_attention_sites_n(net):
    """(i C2PSA, i attention C3k2, [cfg of every attention block in run order]); asserted, not assumed."""
    L = net.model
    i10 = [i for i, m in enumerate(L) if type(m).__name__ == "C2PSA"]
    i22 = [i for i, m in enumerate(L) if type(m).__name__ in ("C3k2", "C2f") and len(m.m) == 1
           and type(m.m[0]).__name__ == "Sequential" and type(m.m[0][-1]).__name__ == "PSABlock"]
    assert len(i10) == 1 and len(i22) == 1, "attention sites not found: C2PSA %s, C3k2-attn %s" % (i10, i22)
    a, b = i10[0], i22[0]
    k = len(L[a].m)
    assert k >= 2, "split3 is for a C2PSA with more than one PSABlock (found %d): use train_qat.py" % k
    assert all(type(p).__name__ == "PSABlock" and bool(p.add) for p in L[a].m), "C2PSA blocks must be PSABlocks with shortcut"
    assert len(L[b].m[0]) == 2 and type(L[b].m[0][0]).__name__ == "Bottleneck"
    n_attn = sum(1 for m in net.modules() if type(m).__name__ == "Attention")
    assert n_attn == k + 1, "expected %d Attention modules, found %d" % (k + 1, n_attn)
    cfg = []
    for psa in list(L[a].m) + [L[b].m[0][1]]:
        at = psa.attn
        assert type(at).__name__ == "Attention", "variant split needs the real Attention module"
        cfg.append(dict(nh=int(at.num_heads), kd=int(at.key_dim), hd=int(at.head_dim), scale=float(at.scale)))
    return a, b, cfg


class SegBMid(nn.Module):
    """(o_j, v_j, x_{j-1}) -> (x_j, qkv_{j+1}): PSA tail of C2PSA block j + qkv conv of block j+1.
    x_j is also used inside the graph (by the qkv conv), so with taps on it leaves through an identity max-pool
    (train_qat.Tap) and the compiled DPU subgraph returns it."""

    def __init__(self, net, q, ia, j):
        super().__init__()
        tq = _tq()
        L = net.model
        self.tail = tq.PSATail(L[ia].m[j], q)
        self.qkv = L[ia].m[j + 1].attn.qkv
        self.qin = nn.ModuleList([tq._stub(q, "q") for _ in range(3)])
        self.use_taps = bool(tq.TAPS)
        self.dq = nn.ModuleList([tq._stub(q, "dq") for _ in range(2)])
        self.taps = nn.ModuleList([tq.Tap()])

    def forward(self, o, v, xin):
        o, v, xin = [self.qin[k](t) for k, t in enumerate((o, v, xin))]
        x = self.tail(o, v, xin)
        outs = [self.taps[0](x) if self.use_taps else x, self.qkv(x)]
        return tuple(self.dq[k](t) for k, t in enumerate(outs))


def _segb_neck_init(self, net, q, ia, ib, skips_in, skips_out, head_out, head_levels, last):
    tq = _tq()
    tq.SegB.__init__(self, net, q, ia, ib, skips_in, skips_out, head_out, head_levels)
    self.tail = tq.PSATail(net.model[ia].m[last], q)      # the LAST PSABlock of the C2PSA (SegB of n/s/m: m[0], the only one)


_CLASSES = {}


def _named(kind, name):
    """A module class called `name` (nndct names the exported file and the generated module after the class:
    train_qat.mode_export checks <seg>_int.xmodel). Registered in this module so it pickles by name."""
    key = (kind, name)
    if key not in _CLASSES:
        if kind == "mid":
            cls = type(name, (SegBMid,), {"__module__": __name__})
        else:
            cls = type(name, (_tq().SegB,), {"__module__": __name__, "__init__": _segb_neck_init})
        cls.__qualname__ = name
        globals()[name] = cls
        _CLASSES[key] = cls
    return _CLASSES[key]


class Student3(nn.Module):
    """train_qat.Student for k >= 2 PSABlocks in the C2PSA. Same interface: forward(img, capture) ->
    ([(box, cls)] x nl, None); .graphs, ._pack, .late, .variant, .head_out, .acfg."""

    def __init__(self, net, variant, head_out="split", q=False, attn_ebits=0, head_seg=None):
        super().__init__()
        tq = _tq()
        assert variant == "split", "split3: only --variant split"
        self.variant, self.head_out, self.attn_ebits = variant, head_out, attn_ebits
        self.head_seg = tq.HEAD_SEG if head_seg is None else head_seg
        assert self.head_seg == "merged", "split3: only --head_seg merged"
        L, n = net.model, len(net.model) - 1
        det = L[-1]
        self.nl = int(det.nl)
        self.late = tq.LateBox(det) if head_out == "late" else None
        ia, ib, self.acfg = find_attention_sites_n(net)
        k = len(L[ia].m)
        self.k = k
        href = tq._refs(L[-1], n)
        assert href[-1] == ib and all(ia < j < ib for j in href[:-1]), "unexpected head inputs %s" % href
        skips_a = sorted({j for i in range(ia + 1, ib) for j in tq._refs(L[i], i) if j < ia})
        assert all(j <= ia for i in range(ib + 1, n) for j in tq._refs(L[i], i)) or ib == n - 1
        g = {"SegA": tq.SegA(net, q, ia, skips_a)}
        self.mids = ["SegB%d" % j for j in range(1, k)]
        for j, nm in enumerate(self.mids):
            g[nm] = _named("mid", nm)(net, q, ia, j)
        self.neck = "SegB%d" % k
        g[self.neck] = _named("neck", self.neck)(net, q, ia, ib, skips_a, href[:-1], head_out,
                                                 list(range(self.nl - 1)), k - 1)
        g["SegC"] = tq.SegC(net, q, ib, head_out, self.nl - 1)
        self.n_front_b = g[self.neck].head.n_out
        self.n_skip_a = len(skips_a)
        self.use_taps, self.c_a, self.c_b = bool(tq.TAPS), int(L[ia].c), int(L[ib].c)
        self.graphs = nn.ModuleDict(g)
        assert list(self.graphs.keys()) == graph_names_for(k)

    def _pack(self, raw):                                # = train_qat.Student._pack (that class may be swapped by apply())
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
        tq = _tq()
        G = self.graphs
        ya = G["SegA"](img)
        if self.use_taps:
            sk, (t, qkv) = ya[:self.n_skip_a], ya[self.n_skip_a:]
            a, b = t[:, :self.c_a], t[:, self.c_a:]
        else:
            sk, (a, b, qkv) = ya[:self.n_skip_a], ya[self.n_skip_a:]
        cap = {"SegA": (img,)}
        o, v = tq.attention_core(qkv, ebits=self.attn_ebits, **self.acfg[0])
        x = b
        for j, nm in enumerate(self.mids):
            ins = (o, v, x)
            x, qkv = G[nm](*ins)
            cap[nm] = ins
            o, v = tq.attention_core(qkv, ebits=self.attn_ebits, **self.acfg[j + 1])
        in_b = (o, v, a, x) + tuple(sk)
        yb = G[self.neck](*in_b)
        cap[self.neck] = in_b
        if self.use_taps:
            hs, (t2, bott, qkv2) = yb[:self.n_front_b], yb[self.n_front_b:]
            c0, c1 = t2[:, :self.c_b], t2[:, self.c_b:]
        else:
            hs, (c0, c1, bott, qkv2) = yb[:self.n_front_b], yb[self.n_front_b:]
        o2, v2 = tq.attention_core(qkv2, ebits=self.attn_ebits, **self.acfg[-1])
        in_c = (o2, v2, bott, c0, c1)
        yc = G["SegC"](*in_c)
        cap["SegC"] = in_c
        if capture is not None:
            capture.update(cap)
        yc = list(yc) if isinstance(yc, (tuple, list)) else [yc]
        return self._pack(list(hs) + yc), None


def _base_from_argv(argv):
    for i, a in enumerate(argv):
        if a == "--base" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--base="):
            return a.split("=", 1)[1]
    return ""


def base_k(base):
    from ultralytics import YOLO
    return n_psa_c2psa(YOLO(base).model)


def apply(tq, base=None):
    """Swap Student, graph_names and mode_selftest of train_qat when `base` has more than one PSABlock in its C2PSA."""
    global ACTIVE, NAMES
    base = base or _base_from_argv(sys.argv)
    k = base_k(base) if base and os.path.exists(base) else 0
    if k < 2:
        tq.log("SPLIT3_PATCH not applied (base %r: %d PSABlock(s) in the C2PSA; train_qat.py unchanged)" % (base, k))
        return False
    ACTIVE, NAMES = True, graph_names_for(k)
    tq.Student = Student3
    tq.graph_names = lambda variant: list(NAMES)
    tq.mode_selftest = mode_selftest3
    tq.log("SPLIT3_PATCH applied: %d PSABlocks in the C2PSA, %d attention blocks, graphs %s" % (k, k + 1, NAMES))
    return True


def selftest(base, act="leaky", imgsz=512, ckpt="", nc=0):
    """Float, CPU: segment chain + attention cores == original network (RawNet), head_out split / late / cat,
    taps off and on. Also the sizes the engine and the DPU see."""
    tq = _tq()
    torch.manual_seed(0)
    x = torch.rand(2, 3, imgsz, imgsz)
    net = tq.build_float_model("split", base, ckpt, act, "", fuse=True, nc=nc)
    ref = tq.RawNet(copy.deepcopy(net)).eval()
    with torch.no_grad():
        r_outs, _ = ref(x)
    ok = True
    for taps in (False, True):
        tq.TAPS = taps
        for ho in ("split", "late", "cat"):
            st = Student3(net, "split", ho, q=False, attn_ebits=0, head_seg="merged").eval()
            with torch.no_grad():
                s_outs, _ = st(x)
            d = max(float((a - b).abs().max()) for so, ro in zip(s_outs, r_outs) for a, b in zip(so, ro))
            tq.log("SPLIT3_SELFTEST taps=%d head_out=%s graphs=%s max_abs_diff_vs_original=%.3e %s" %
                   (taps, ho, list(st.graphs.keys()), d, "OK" if d < 1e-3 else "MISMATCH"))
            ok &= d < 1e-3
    tq.TAPS = True
    st0 = Student3(net, "split", "split", q=False, head_seg="merged").eval()
    st8 = Student3(net, "split", "split", q=False, attn_ebits=8, head_seg="merged").eval()
    with torch.no_grad():
        e_outs, _ = st8(x)
    d8 = max(float((a - b).abs().max()) for so, ro in zip(e_outs, r_outs) for a, b in zip(so, ro))
    tq.log("SPLIT3_SELFTEST attn_ebits=8 max_abs_diff=%.3e (information, not a pass criterion)" % d8)
    cap = tq.capture_inputs(st0, x[:1])
    with torch.no_grad():
        for nm, g in st0.graphs.items():
            outs = g(*cap[nm])
            outs = outs if isinstance(outs, (tuple, list)) else (outs,)
            tq.log("SPLIT3_SELFTEST graph %s class=%s inputs %s outputs %s" %
                   (nm, type(g).__name__, [tuple(t.shape) for t in cap[nm]], [tuple(t.shape) for t in outs]))
            ok &= type(g).__name__ == nm
    ia, ib, acfg = find_attention_sites_n(net)
    srcs = [cap[nm][0] for nm in st0.mids + [st0.neck, "SegC"]]
    layers = ["%d.m.%d" % (ia, j) for j in range(st0.k)] + ["%d.m.0.1" % ib]
    for bi, (cfg, src, ly) in enumerate(zip(acfg, srcs, layers)):
        ntok = int(src.shape[-1] * src.shape[-2])
        eng_ok = cfg["kd"] == 32 and cfg["hd"] == 64 and 1 <= cfg["nh"] <= 8 and 1 <= ntok <= 512
        tq.log("SPLIT3_SELFTEST attention block=%d module=model.%s dim=%d heads=%d key_dim=%d head_dim=%d tokens=%d (%dx%d) "
               "scale=%.6f engine_limits=%s" % (bi + 1, ly, cfg["nh"] * cfg["hd"], cfg["nh"], cfg["kd"], cfg["hd"], ntok,
                                               src.shape[-2], src.shape[-1], cfg["scale"], "OK" if eng_ok else "OUTSIDE"))
        ok &= eng_ok
    try:
        import thop
        tot = 0.0
        for name, g in st0.graphs.items():
            m_, p_ = thop.profile(copy.deepcopy(g), inputs=tuple(cap[name]), verbose=False)
            tot += 2.0 * m_ / 1e9
            tq.log("SPLIT3_SELFTEST segment %s GFLOPs=%.3f params=%.3fM (thop, fused, batch 1, %d px)" %
                   (name, 2.0 * m_ / 1e9, p_ / 1e6, imgsz))
        tq.log("SPLIT3_SELFTEST segments total GFLOPs=%.3f (DPU part; attention cores not included)" % tot)
    except Exception as e:
        tq.log("SPLIT3_SELFTEST segment GFLOPs SKIPPED: %r" % (e,))
    tq.log("SPLIT3_SELFTEST_RESULT", "PASS" if ok else "FAIL")
    return ok


def mode_selftest3(args):
    """train_qat --mode selftest for this model: the float self-test above, then with --try_qat (nndct present) the
    QAT path of train_qat's own self-test (trainable graphs, forward + backward + deepcopy, then trainable state ->
    rebuilt student -> to_deployable -> deployable_model -> forward), so a QAT job cannot fail on the graph layout."""
    tq = _tq()
    taps = tq.TAPS
    ok = selftest(args.base, args.act, args.imgsz, args.ckpt, args.nc)
    tq.TAPS = taps
    tq.log("SPLIT3_SELFTEST nndct_present=%s torch=%s" % (tq.have_nndct(), torch.__version__))
    if tq.have_nndct() and args.try_qat:
        dev = torch.device("cpu")
        torch.manual_seed(0)
        x = torch.rand(2, 3, args.imgsz, args.imgsz)
        try:
            st, _, procs, _ = tq.qat_student(args, dev)
            st.train()
            outs, _ = st(x)
            sum(o.sum() for pair in outs for o in pair).backward()
            copy.deepcopy(st)
            tq.log("SPLIT3_SELFTEST qat_forward_backward_deepcopy=OK graphs=%s" % list(procs))
            state = {k: v.detach().clone() for k, v in st.state_dict().items()}
            st.eval()
            with torch.no_grad():
                t_outs, _ = st(x)
            st2, _, _, _ = tq.qat_student(args, dev, state=state, deploy=True)
            with torch.no_grad(), tq.nndct_call("deployable forward"):
                d_outs, _ = st2(x)
            dd = max(float((a - b).abs().max()) for so, ro in zip(d_outs, t_outs) for a, b in zip(so, ro))
            nq = sum(1 for g in st2.graphs.values() if isinstance(g, tq.QGraph))
            tq.log("SPLIT3_SELFTEST qat_deployable graphs_in_test_mode=%d of %d max_abs_diff_vs_trainable=%.3e (information)"
                   % (nq, len(st2.graphs), dd))
            ok &= nq == len(st2.graphs)
        except Exception as e:
            import traceback
            traceback.print_exc()
            tq.log("SPLIT3_SELFTEST qat FAILED: %r" % (e,))
            ok = False
    tq.log("SPLIT3_SELFTEST_FINAL", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    import train_qat  # noqa: F401
    sys.exit(0 if selftest(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "leaky",
                           int(sys.argv[3]) if len(sys.argv) > 3 else 512,
                           sys.argv[4] if len(sys.argv) > 4 else "") else 1)
