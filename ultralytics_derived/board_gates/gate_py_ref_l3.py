#!/usr/bin/env python3
# gate_py_ref_l3.py -- Reference side of the C++ correctness gate for the YOLO26l split model (four DPU graphs, three engine blocks).
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
Run on the Kria as root in the PYNQ venv:
  bash harness/run_py.sh kria_session/b1l/gate_py_ref_l3.py --segA .. --segB1 .. --segB2 .. --segC .. --bit .. --images .. --ann .. --out <dir>
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))           # work folder root (this file: <root>/kria_session/b1l/)
for p in (os.path.join(ROOT, "harness"), os.path.join(ROOT, "e2e")):
    if p not in sys.path:
        sys.path.insert(0, p)
import y26_common as yc  # noqa: E402
import bench_board as bb  # noqa: E402
import bench_split as bs  # noqa: E402
import cv2  # noqa: E402


class Seg4(bs.Seg):
    """bench_split.Seg with the QAT input names accepted too (bench_split.Seg.bind knows only "input_<k>")."""

    def bind(self, runner):
        it, ot = runner.get_input_tensors(), runner.get_output_tensors()
        self.in_names = [t.name for t in it]
        self.in_shapes = [tuple(t.dims) for t in it]
        self.in_fps = [int(t.get_attr("fix_point")) for t in it]
        self.out_names = [t.name for t in ot]
        self.out_shapes = [tuple(t.dims) for t in ot]
        self.out_fps = [int(t.get_attr("fix_point")) for t in ot]
        self.in_pos = {}
        for p, n in enumerate(self.in_names):
            m = re.search(r"input_(\d+)", n) or re.search(r"QuantStub_qin__ModuleList_(\d+)__", n)
            if m:
                k = int(m.group(1))
            elif len(self.in_names) == 1 and re.search(r"QuantStub_qin__\d+", n):
                k = 0
            else:
                raise SystemExit("cannot read the argument index from input tensor name %s" % n)
            self.in_pos[k] = p
        assert sorted(self.in_pos) == list(range(len(it))), "input indices %s" % sorted(self.in_pos)
        self.qkv = [p for p, n in enumerate(self.out_names) if "Conv_qkv" in n]
        self.head = [p for p, n in enumerate(self.out_names) if "QHead" in n]
        taps = {}
        for p, n in enumerate(self.out_names):
            m = re.search(r"Tap_taps__ModuleList_(\d+)", n)
            if m:
                taps[int(m.group(1))] = p
        self.taps = [taps[k] for k in sorted(taps)]
        assert len(self.qkv) + len(self.head) + len(self.taps) == len(ot), "unclassified outputs %s" % self.out_names


class Pipe4:
    """One thread: four runners, their buffers, three engine blocks (zero-copy, overlap 1)."""

    def __init__(self, segs, runners, model, eng, conf, max_det):
        import attn_golden as ag
        import bench_e2e as be
        from pynq import allocate
        self.ag, self.be = ag, be
        self.A, self.B1, self.B, self.C = segs
        self.rA, self.rB1, self.rB, self.rC = runners
        self.model, self.eng, self.conf, self.max_det = model, eng, conf, max_det
        self.iA, self.oA = self.A.buffers()
        self.iB1, self.oB1 = self.B1.buffers()
        self.iB, self.oB = self.B.buffers()
        self.iC, self.oC = self.C.buffers()
        A, B1, B, C = self.A, self.B1, self.B, self.C
        self.n_skip = len(A.taps) - 1
        assert len(A.qkv) == 1 and len(B1.in_pos) == 3 and len(B1.taps) == 1 and len(B1.qkv) == 1 and not B1.head
        assert len(B.in_pos) == 4 + self.n_skip and len(C.in_pos) == 5 and len(B.taps) == 2 and len(B.qkv) == 1
        self.ca = A.out_shapes[A.taps[-1]][3] // 2               # t = a | b
        self.cb = B.out_shapes[B.taps[0]][3] // 2                # t2 = c0 | c1
        self.blk, self.chk = [], [0, 0, 0]
        for P, Q, oarr, iarr in ((A, B1, self.oA, self.iB1), (B1, B, self.oB1, self.iB), (B, C, self.oB, self.iC)):
            qp, po, pv = P.qkv[0], Q.in_pos[0], Q.in_pos[1]
            shq, sho, shv = P.out_shapes[qp], Q.in_shapes[po], Q.in_shapes[pv]
            cfg = bs.attn_cfg(shq[3])
            n, nh = shq[1] * shq[2], cfg["nh"]
            assert cfg["kd"] == ag.KD and cfg["hd"] == ag.HD and shq[3] == nh * ag.REC
            assert sho == shv == (1, shq[1], shq[2], nh * ag.HD), (shq, sho, shv)
            assert 1 <= n <= 512 and 1 <= nh <= 8 and n <= eng.n_max
            fq, fo, fv = P.out_fps[qp], Q.in_fps[po], Q.in_fps[pv]
            kmul, ksh = ag.kmul_ksh(cfg["scale"], fq)
            osh, vsh = fo - fq, fv - fq
            assert -16 <= osh <= 15 and -8 <= vsh <= 7, "fix_points outside the engine's shifts"
            bq, bo, bv = (allocate(shape=s, dtype=np.int8, cacheable=1) for s in (shq, sho, shv))
            for b in (bq, bo, bv):
                pa = int(b.device_address)
                assert pa % 4096 == 0 and pa + b.nbytes <= be.DDR_LOW_END, "buffer at 0x%x" % pa
                b[...] = 0
                b.sync_to_device()
            job = dict(IN_ADDR=int(bq.device_address), OUT_O=int(bo.device_address), OUT_V=int(bv.device_address),
                       N_TOK=n, N_HEADS=nh, KMUL=kmul, KSH=ksh, OSH=osh & 0x1F, VSH=vsh & 0xF)
            oarr[qp], iarr[po], iarr[pv] = bq, bo, bv
            self.blk.append(dict(n=n, nh=nh, kmul=kmul, ksh=ksh, osh=osh, vsh=vsh, fq=fq, fo=fo, fv=fv, job=job, bq=bq, bo=bo, bv=bv))
        self.head_t = [self.oB[p] for p in B.head] + [self.oC[p] for p in C.head]
        self.head_s = [2.0 ** (-B.out_fps[p]) for p in B.head] + [2.0 ** (-C.out_fps[p]) for p in C.head]

    def describe(self, name):
        for k, b in enumerate(self.blk):
            j = b["job"]
            print("ENGINE_BLOCK %s block%d N=%d NH=%d fq=%d fo=%d fv=%d KMUL=%d KSH=%d OSH=%d VSH=%d IN 0x%08x O 0x%08x V 0x%08x" %
                  (name, k + 1, b["n"], b["nh"], b["fq"], b["fo"], b["fv"], b["kmul"], b["ksh"], b["osh"], b["vsh"],
                   j["IN_ADDR"], j["OUT_O"], j["OUT_V"]), flush=True)

    def eng_start(self, k):
        self.blk[k]["bq"].sync_to_device()
        self.eng.start(self.blk[k]["job"])

    def eng_finish(self, k):
        _, _, chk = self.eng.finish()
        self.blk[k]["bo"].sync_from_device()
        self.blk[k]["bv"].sync_from_device()
        self.chk[k] = chk

    def frame(self, img):
        A, B1, B, C, m, rq = self.A, self.B1, self.B, self.C, self.model, bs.requant
        gain, pad = m.pre(img, self.iA[0])
        self.rA.wait(self.rA.execute_async(self.iA, self.oA))
        self.eng_start(0)
        ta, fa = self.oA[A.taps[-1]], A.out_fps[A.taps[-1]]
        rq(ta[..., self.ca:], fa, self.iB1[B1.in_pos[2]], B1.in_fps[B1.in_pos[2]])    # b -> SegB1
        rq(ta[..., :self.ca], fa, self.iB[B.in_pos[2]], B.in_fps[B.in_pos[2]])        # a -> SegB2
        for k in range(self.n_skip):                                                  # skips -> SegB2
            p = B.in_pos[4 + k]
            rq(self.oA[A.taps[k]], A.out_fps[A.taps[k]], self.iB[p], B.in_fps[p])
        self.eng_finish(0)
        self.rB1.wait(self.rB1.execute_async(self.iB1, self.oB1))
        self.eng_start(1)
        rq(self.oB1[B1.taps[0]], B1.out_fps[B1.taps[0]], self.iB[B.in_pos[3]], B.in_fps[B.in_pos[3]])   # x1 -> SegB2
        self.eng_finish(1)
        self.rB.wait(self.rB.execute_async(self.iB, self.oB))
        self.eng_start(2)
        tb, fb = self.oB[B.taps[0]], B.out_fps[B.taps[0]]
        rq(self.oB[B.taps[1]], B.out_fps[B.taps[1]], self.iC[C.in_pos[2]], C.in_fps[C.in_pos[2]])   # bott
        rq(tb[..., :self.cb], fb, self.iC[C.in_pos[3]], C.in_fps[C.in_pos[3]])        # c0
        rq(tb[..., self.cb:], fb, self.iC[C.in_pos[4]], C.in_fps[C.in_pos[4]])        # c1
        self.eng_finish(2)
        self.rC.wait(self.rC.execute_async(self.iC, self.oC))
        lv = yc.split_levels(self.head_t, self.head_s, imgsz=m.size, nc=80)
        boxes, sc, cl = yc.decode_e2e(lv, conf=self.conf, max_det=self.max_det, nc=80)
        return yc.unletterbox(boxes, gain, pad, img.shape[1], img.shape[0]), sc, cl

    def tensors(self, k):
        b = self.blk[k]
        return (np.array(b["bq"]).reshape(b["n"], -1), np.array(b["bo"]).reshape(b["n"], -1), np.array(b["bv"]).reshape(b["n"], -1))

    def golden_check(self, k):
        b = self.blk[k]
        x, eo, ev = self.tensors(k)
        o, w = self.ag.attn_engine(x, b["nh"], b["kmul"], b["ksh"], b["osh"], b["vsh"], self.eng.eb)
        return (2 * o.size, int(np.count_nonzero(o != eo)), int(np.count_nonzero(w != ev)),
                self.be.checksum_fast(o, w, b["nh"]) == self.chk[k])


def dets_arr(b, s, c):
    if s.size == 0:
        return np.zeros((0, 6), np.float32)
    return np.concatenate([b.astype(np.float32), s.astype(np.float32)[:, None], c.astype(np.float32)[:, None]], 1)


def main():
    ap = argparse.ArgumentParser()
    for s in ("segA", "segB1", "segB2", "segC"):
        ap.add_argument("--" + s, required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--ann", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--bit", required=True)
    ap.add_argument("--pypath", default="/usr/lib/python3.10/site-packages:/home/ubuntu/DPU-PYNQ/build/lib")
    ap.add_argument("--fclk0_mhz", type=float, default=100.0)
    ap.add_argument("--eng_mhz", type=float, default=150.0)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--conf2", type=float, default=0.001)
    ap.add_argument("--max_det", type=int, default=300)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    a = json.load(open(args.ann))
    items = [(int(d["id"]), os.path.join(args.images, d["file_name"])) for d in sorted(a["images"], key=lambda d: d["id"])][:args.n]
    del a
    print("REF_L3 opencv %s numpy %s images %d" % (cv2.__version__, np.__version__, len(items)), flush=True)
    for p in args.pypath.split(":"):
        if p and p not in sys.path:
            sys.path.insert(0, p)
    import xir
    import vart
    from pynq_dpu import DpuOverlay
    import bench_e2e as be
    DpuOverlay(args.bit)
    fclk0 = bb.set_pl_clock(args.fclk0_mhz)
    time.sleep(0.5)
    if abs(fclk0 - args.fclk0_mhz) > 0.5:
        raise SystemExit("fclk0 reads %.3f" % fclk0)
    os.environ["XLNX_VART_FIRMWARE"] = os.path.splitext(args.bit)[0] + ".xclbin"
    segs = [Seg4(p, xir) for p in (args.segA, args.segB1, args.segB2, args.segC)]
    runners = [vart.Runner.create_runner(s.sg, "run") for s in segs]
    for s, r, nm in zip(segs, runners, ("SegA", "SegB1", "SegB2", "SegC")):
        s.bind(r)
        s.describe(nm)
    margs = argparse.Namespace(family="y26", conf=args.conf, iou=-1.0, max_det=args.max_det, rgb=1, pad=114,
                               lb_center=-1, multi_label=1, prototxt="", in_round="half_up", late_npz="")
    model = bb.Model(runners[0], margs)
    bs.requant_selfcheck()
    be.checksum_selfcheck()
    eng = be.Engine(args.eng_mhz * fclk0 / 100.0, wait="sleep")
    P = Pipe4(segs, runners, model, eng, args.conf, args.max_det)
    P.describe("thread0")
    for b in P.blk:
        eng.configure_checked(b["job"])
    bad = 0
    for iid, path in items:
        img = cv2.imdecode(np.frombuffer(open(path, "rb").read(), np.uint8), cv2.IMREAD_COLOR)
        b, s, c = P.frame(img)
        d = {"dets": dets_arr(b, s, c)}
        _, gain, pad = yc.letterbox(img, model.size, model.pad, center=model.center)
        lv = yc.split_levels(P.head_t, P.head_s, imgsz=model.size, nc=80)
        b2, s2, c2 = yc.decode_e2e(lv, conf=args.conf2, max_det=args.max_det, nc=80)
        d["dets2"] = dets_arr(yc.unletterbox(b2, gain, pad, img.shape[1], img.shape[0]), s2, c2)
        t = {}
        for k in (0, 1, 2):
            q, o, v = P.tensors(k)
            nb, do, dv, ok = P.golden_check(k)
            bad += do + dv + (0 if ok else 1)
            t.update({"qkv%d" % (k + 1): q, "o%d" % (k + 1): o, "v%d" % (k + 1): v, "chk%d" % (k + 1): np.uint32(P.chk[k])})
        np.savez(os.path.join(args.out, "%d.npz" % iid), bgr=img, inp=np.array(P.iA[0]), gain=gain, pad=np.asarray(pad),
                 **{"head%d" % k: np.array(h) for k, h in enumerate(P.head_t)}, **t, **d)
        print("REF_L3 image %d %dx%d dets %d dets2 %d chk 0x%08x 0x%08x 0x%08x python golden differences so far %d" %
              (iid, img.shape[1], img.shape[0], d["dets"].shape[0], d["dets2"].shape[0], P.chk[0], P.chk[1], P.chk[2], bad), flush=True)
    print("REF_ENGINE_VS_PYTHON_GOLDEN %s (%d engine runs)" % ("BIT_EXACT" if bad == 0 else "DIFFERENT", 3 * len(items)), flush=True)
    print("REF_DONE", flush=True)


if __name__ == "__main__":
    main()
