#!/usr/bin/env python3
# gate_py_ref_y11.py -- Reference side of the C++ correctness gate for the YOLO11 split model (two DPU graphs, one engine block).
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
Run on the Kria as root in the PYNQ venv:  bash harness/run_py.sh kria_session/s26/gate_py_ref_y11.py ...
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np

ROOT = "/home/ubuntu/yolo26_amd"
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (os.path.join(HERE, "py"), os.path.join(ROOT, "harness"), os.path.join(ROOT, "e2e")):
    if p not in sys.path:
        sys.path.insert(0, p)
import y26_common as yc  # noqa: E402
import bench_board as bb  # noqa: E402
import bench_e2e as be  # noqa: E402
import y11_decode  # noqa: E402
import cv2  # noqa: E402

bs, ag = be.bs, be.ag


class SegQ(bs.Seg):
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


def dets_arr(b, s, c):
    if s.size == 0:
        return np.zeros((0, 6), np.float32)
    return np.concatenate([b.astype(np.float32), s.astype(np.float32)[:, None], c.astype(np.float32)[:, None]], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segA", required=True)
    ap.add_argument("--segB", required=True)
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
    y11_decode.patch(yc)
    a = json.load(open(args.ann))
    items = [(int(d["id"]), os.path.join(args.images, d["file_name"])) for d in sorted(a["images"], key=lambda d: d["id"])][:args.n]
    del a
    print("REF opencv %s numpy %s images %d y11_decode %s" % (cv2.__version__, np.__version__, len(items), y11_decode.__file__), flush=True)
    for p in args.pypath.split(":"):
        if p and p not in sys.path:
            sys.path.insert(0, p)
    import xir
    import vart
    from pynq import allocate
    from pynq_dpu import DpuOverlay
    ov = DpuOverlay(args.bit)  # noqa: F841
    fclk0 = bb.set_pl_clock(args.fclk0_mhz)
    time.sleep(0.5)
    if abs(fclk0 - args.fclk0_mhz) > 0.5:
        raise SystemExit("fclk0 reads %.3f" % fclk0)
    os.environ["XLNX_VART_FIRMWARE"] = os.path.splitext(args.bit)[0] + ".xclbin"
    eng_mhz = args.eng_mhz * fclk0 / 100.0
    A, B = SegQ(args.segA, xir), SegQ(args.segB, xir)
    rA, rB = (vart.Runner.create_runner(s.sg, "run") for s in (A, B))
    A.bind(rA)
    B.bind(rB)
    A.describe("SegA")
    B.describe("SegB")
    n_skip = len(A.taps) - 1
    assert len(B.in_pos) == 4 + n_skip and not B.taps and not B.qkv and len(B.head) == 6, "unexpected y11 layout"
    margs = argparse.Namespace(family="y26", conf=args.conf, iou=-1.0, max_det=args.max_det, rgb=1, pad=114,
                               lb_center=-1, multi_label=1, prototxt="", in_round="half_up", late_npz="")
    model = bb.Model(rA, margs)
    bs.requant_selfcheck()
    iA, oA = A.buffers()
    iB, oB = B.buffers()
    qp, po, pv = A.qkv[0], B.in_pos[0], B.in_pos[1]
    shq, sho, shv = A.out_shapes[qp], B.in_shapes[po], B.in_shapes[pv]
    cfg = bs.attn_cfg(shq[3])
    n, nh = shq[1] * shq[2], cfg["nh"]
    fq, fo, fv = A.out_fps[qp], B.in_fps[po], B.in_fps[pv]
    kmul, ksh = ag.kmul_ksh(cfg["scale"], fq)
    osh, vsh = fo - fq, fv - fq
    eng = be.Engine(eng_mhz, wait="sleep")
    bq, bo, bv = (allocate(shape=s, dtype=np.int8, cacheable=1) for s in (shq, sho, shv))
    for b in (bq, bo, bv):
        b[...] = 0
        b.sync_to_device()
    oA[qp], iB[po], iB[pv] = bq, bo, bv                      # zero copy, as bench_e2e (zero_copy=1)
    job = dict(IN_ADDR=int(bq.device_address), OUT_O=int(bo.device_address), OUT_V=int(bv.device_address),
               N_TOK=n, N_HEADS=nh, KMUL=kmul, KSH=ksh, OSH=osh & 0x1F, VSH=vsh & 0xF)
    print("ENGINE_BLOCK ref block1 N=%d NH=%d fq=%d fo=%d fv=%d KMUL=%d KSH=%d OSH=%d VSH=%d" % (n, nh, fq, fo, fv, kmul, ksh, osh, vsh),
          flush=True)
    eng.configure_checked(job)
    ca = A.out_shapes[A.taps[-1]][3] // 2
    head_s = [2.0 ** (-B.out_fps[p]) for p in B.head]
    bad = 0
    rq = bs.requant
    for iid, path in items:
        img = cv2.imdecode(np.frombuffer(open(path, "rb").read(), np.uint8), cv2.IMREAD_COLOR)
        gain, pad = model.pre(img, iA[0])
        rA.wait(rA.execute_async(iA, oA))
        bq.sync_to_device()
        eng.start(job)
        ta, fa = oA[A.taps[-1]], A.out_fps[A.taps[-1]]
        rq(ta[..., :ca], fa, iB[B.in_pos[2]], B.in_fps[B.in_pos[2]])
        rq(ta[..., ca:], fa, iB[B.in_pos[3]], B.in_fps[B.in_pos[3]])
        for k in range(n_skip):
            p = B.in_pos[4 + k]
            rq(oA[A.taps[k]], A.out_fps[A.taps[k]], iB[p], B.in_fps[p])
        _, cyc, chk = eng.finish()
        bo.sync_from_device()
        bv.sync_from_device()
        rB.wait(rB.execute_async(iB, oB))
        head_t = [oB[p] for p in B.head]
        d = {}
        for key, conf in (("dets", args.conf), ("dets2", args.conf2)):
            lv = yc.split_levels(head_t, head_s, imgsz=model.size, nc=80)
            b, s, c = yc.decode_e2e(lv, conf=conf, max_det=args.max_det, nc=80)          # = y11_decode.decode_y11 (patched)
            d[key] = dets_arr(yc.unletterbox(b, gain, pad, img.shape[1], img.shape[0]), s, c)
        x = np.array(bq).reshape(n, -1)
        go, gw = ag.attn_engine(x, nh, kmul, ksh, osh, vsh, eng.eb)
        eo, ev = np.array(bo).reshape(n, -1), np.array(bv).reshape(n, -1)
        nd = int(np.count_nonzero(go != eo)) + int(np.count_nonzero(gw != ev)) + (0 if be.checksum_fast(go, gw, nh) == chk else 1)
        bad += nd
        np.savez(os.path.join(args.out, "%d.npz" % iid), bgr=img, inp=np.array(iA[0]), gain=gain, pad=np.asarray(pad),
                 qkv1=x, o1=eo, v1=ev, chk1=np.uint32(chk), **{"head%d" % k: np.array(h) for k, h in enumerate(head_t)}, **d)
        print("REF image %d %dx%d dets %d dets2 %d chk 0x%08x cycles %d python golden differences so far %d" %
              (iid, img.shape[1], img.shape[0], d["dets"].shape[0], d["dets2"].shape[0], chk, cyc, bad), flush=True)
    print("REF_ENGINE_VS_PYTHON_GOLDEN %s (%d engine runs)" % ("BIT_EXACT" if bad == 0 else "DIFFERENT", len(items)), flush=True)
    print("REF_DONE", flush=True)


if __name__ == "__main__":
    main()
