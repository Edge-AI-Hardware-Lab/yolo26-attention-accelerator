#!/usr/bin/env python3
# bench_split.py -- KV260 timing of the YOLO26 split model (three DPU graphs with the attention cores on the CPU between them).
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
Run on the Kria as root in the PYNQ venv:  bash harness/run_py.sh harness/bench_split.py --mode fps|dpu ...
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import re
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import y26_common as yc  # noqa: E402
import bench_board as bb  # noqa: E402

import cv2  # noqa: E402

STAGES = ("read", "jpeg", "pre", "dpuA", "glueA", "attn1", "dpuB", "glueB", "attn2", "dpuC", "post")


class Seg:
    """One compiled graph: its DPU subgraph and the tensor metadata, in the runner's order."""

    def __init__(self, path, xir):
        self.path = path
        self.md5 = hashlib.md5(open(path, "rb").read()).hexdigest()
        self.graph = xir.Graph.deserialize(path)           # kept alive: the subgraph points into it
        subs = [s for s in self.graph.get_root_subgraph().toposort_child_subgraph()
                if s.has_attr("device") and s.get_attr("device").upper() == "DPU"]
        if len(subs) != 1:
            raise SystemExit("%s has %d DPU subgraphs, expected 1" % (path, len(subs)))
        self.sg = subs[0]
        self.fp = hex(self.sg.get_attr("dpu_fingerprint")) if self.sg.has_attr("dpu_fingerprint") else "none"

    def bind(self, runner):
        it, ot = runner.get_input_tensors(), runner.get_output_tensors()
        self.in_names = [t.name for t in it]
        self.in_shapes = [tuple(t.dims) for t in it]
        self.in_fps = [int(t.get_attr("fix_point")) for t in it]
        self.out_names = [t.name for t in ot]
        self.out_shapes = [tuple(t.dims) for t in ot]
        self.out_fps = [int(t.get_attr("fix_point")) for t in ot]
        # logical input k of the torch graph (forward argument k) -> position in the runner's list
        self.in_pos = {}
        for p, n in enumerate(self.in_names):
            m = re.search(r"input_(\d+)", n)
            assert m, "cannot read the argument index from input tensor name %s" % n
            self.in_pos[int(m.group(1))] = p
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

    def describe(self, name):
        print("SEG %s md5=%s fingerprint=%s" % (name, self.md5, self.fp), flush=True)
        for k in sorted(self.in_pos):
            p = self.in_pos[k]
            print("  IN%d  %s fix_point %d" % (k, self.in_shapes[p], self.in_fps[p]), flush=True)
        for p, n in enumerate(self.out_names):
            role = "qkv" if p in self.qkv else ("head" if p in self.head else "tap%d" % self.taps.index(p))
            print("  OUT  %s fix_point %d %-5s %s" % (self.out_shapes[p], self.out_fps[p], role, n[-70:]), flush=True)

    def buffers(self):
        return ([np.zeros(s, dtype=np.int8) for s in self.in_shapes],
                [np.zeros(s, dtype=np.int8) for s in self.out_shapes])


def requant_ref(src, fo, dst, fi):
    """int8 at fix_point fo -> int8 at fix_point fi, written into dst (same shape).
    Right shift rounds half up (floor(v + 0.5), the quantizer's rule); left shift saturates.
    Reference form (int16 arithmetic, three passes); requant() is the fast form."""
    d = fi - fo
    if d == 0:
        np.copyto(dst, src)
    elif d > 0:
        t = src.astype(np.int16)
        np.left_shift(t, d, out=t)
        np.clip(t, -128, 127, out=t)
        dst[...] = t
    else:
        t = src.astype(np.int16)
        t += 1 << (-d - 1)
        np.right_shift(t, -d, out=t)
        dst[...] = t


_RQ_LUT = {}
GLUE = "lut"                                       # "lut": 256-entry table through cv2.LUT; "ref": requant_ref


def requant(src, fo, dst, fi):
    """Same result as requant_ref, as ONE table lookup per byte (cv2.LUT, C, GIL released): the shift
    by d = fi - fo is a function of the byte alone. Added after the first board run, where the
    int16 form cost 5 / 11 / 17 ms per frame for n / s / m. requant_selfcheck() compares both."""
    d = fi - fo
    if d == 0:
        np.copyto(dst, src)
        return
    if GLUE != "lut":
        requant_ref(src, fo, dst, fi)
        return
    lut = _RQ_LUT.get(d)
    if lut is None:
        x = np.arange(256, dtype=np.uint8).view(np.int8).astype(np.int16)   # table index = the byte as uint8
        y = np.clip(x << d, -128, 127) if d > 0 else (x + (1 << (-d - 1))) >> (-d)
        lut = _RQ_LUT[d] = y.astype(np.int8)
    c = src.shape[-1]
    s2 = np.ascontiguousarray(src).reshape(-1, c).view(np.uint8)
    d2 = dst.reshape(-1, c)
    r = cv2.LUT(s2, lut, d2)
    if r is not d2 and not np.shares_memory(r, d2):         # OpenCV allocated its own output
        d2[...] = r


def requant_selfcheck():
    """Bit-exact comparison of requant (table) with requant_ref on random int8 tensors, every shift
    from -4 to +4, whole tensors and channel slices. Falls back to the reference form on any
    difference and says so."""
    global GLUE
    rs = np.random.RandomState(1)
    bad = 0
    for d in range(-4, 5):
        src = rs.randint(-128, 128, (1, 20, 20, 64)).astype(np.int8)
        for s in (src, src[..., :32], src[..., 32:]):
            a = np.zeros(s.shape, np.int8)
            b = np.zeros(s.shape, np.int8)
            requant(s, 0, a, d)
            requant_ref(s, 0, b, d)
            bad += int(np.count_nonzero(a != b))
    if bad:
        GLUE = "ref"
    print("GLUE_REQUANT path=%s selfcheck_differences=%d" % ("cv2.LUT table" if GLUE == "lut" else "int16 reference", bad),
          flush=True)
    return bad


def attn_cfg(c_qkv):
    """Ultralytics Attention(dim, num_heads = dim // 64, attn_ratio = 0.5): the qkv conv has
    dim + 2 * nh * kd = 2 * dim channels, head_dim = 64, key_dim = 32."""
    dim = c_qkv // 2
    nh = max(dim // 64, 1)
    hd = dim // nh
    kd = hd // 2
    assert nh * (2 * kd + hd) == c_qkv, "unexpected qkv channel count %d" % c_qkv
    return dict(nh=nh, kd=kd, hd=hd, scale=float(kd) ** -0.5)


def attention_cpu(qkv, fp, cfg, o_dst, fp_o, v_dst, fp_v):
    """The attention core of train_qat.attention_core in NumPy float32, NHWC int8 in and out.
    qkv [1, H, W, nh*(2kd+hd)] -> o, v [1, H, W, nh*hd] quantized to the consumer's fix_points."""
    nh, kd, hd = cfg["nh"], cfg["kd"], cfg["hd"]
    _, H, W, C = qkv.shape
    N = H * W
    x = qkv.reshape(N, nh, 2 * kd + hd).astype(np.float32)
    x *= np.float32(2.0 ** (-fp))
    x = x.transpose(1, 2, 0)                                   # [nh, 2kd+hd, N]
    q, k, v = x[:, :kd], x[:, kd:2 * kd], x[:, 2 * kd:]
    s = np.matmul(q.transpose(0, 2, 1), k)                     # [nh, N, N], row = query
    s *= np.float32(cfg["scale"])
    s -= s.max(axis=-1, keepdims=True)
    np.exp(s, out=s)
    s /= s.sum(axis=-1, keepdims=True)
    o = np.matmul(v, s.transpose(0, 2, 1))                     # [nh, hd, N]
    for t, dst, f in ((o, o_dst, fp_o), (v, v_dst, fp_v)):
        y = t.transpose(2, 0, 1).reshape(1, H, W, nh * hd) * np.float32(2.0 ** f)
        y += np.float32(0.5)
        np.floor(y, out=y)
        np.clip(y, -128, 127, out=y)
        dst[...] = y


class Pipeline:
    """Per-thread state: three runners, their buffers, and the frame function."""

    def __init__(self, segs, runners, model, args, cfgs):
        self.A, self.B, self.C = segs
        self.rA, self.rB, self.rC = runners
        self.model, self.args, self.cfgs = model, args, cfgs
        self.iA, self.oA = self.A.buffers()
        self.iB, self.oB = self.B.buffers()
        self.iC, self.oC = self.C.buffers()
        A, B, C = self.A, self.B, self.C
        self.n_skip = len(A.taps) - 1
        assert len(B.in_pos) == 4 + self.n_skip and len(C.in_pos) == 5 and len(B.taps) == 2
        self.ca = A.out_shapes[A.taps[-1]][3] // 2               # t = a | b
        self.cb = B.out_shapes[B.taps[0]][3] // 2                # t2 = c0 | c1
        self.head_t = [self.oB[p] for p in B.head] + [self.oC[p] for p in C.head]
        self.head_s = [2.0 ** (-B.out_fps[p]) for p in B.head] + [2.0 ** (-C.out_fps[p]) for p in C.head]
        self.sleep_s = args.engine_ms / 2000.0

    def frame(self, img, t, stub=None):
        """Runs one image; adds the stage times to dict t. Returns (boxes, scores, classes)."""
        A, B, C, m = self.A, self.B, self.C, self.model
        stub = (self.args.attn == "stub") if stub is None else stub
        t0 = time.perf_counter()
        gain, pad = m.pre(img, self.iA[0])
        t1 = time.perf_counter()
        self.rA.wait(self.rA.execute_async(self.iA, self.oA))
        t2 = time.perf_counter()
        ta, fa = self.oA[A.taps[-1]], A.out_fps[A.taps[-1]]
        requant(ta[..., :self.ca], fa, self.iB[B.in_pos[2]], B.in_fps[B.in_pos[2]])        # a
        requant(ta[..., self.ca:], fa, self.iB[B.in_pos[3]], B.in_fps[B.in_pos[3]])        # b
        for k in range(self.n_skip):                                                       # skips
            p = B.in_pos[4 + k]
            requant(self.oA[A.taps[k]], A.out_fps[A.taps[k]], self.iB[p], B.in_fps[p])
        t3 = time.perf_counter()
        if stub:
            time.sleep(self.sleep_s)
        else:
            attention_cpu(self.oA[A.qkv[0]], A.out_fps[A.qkv[0]], self.cfgs[0],
                          self.iB[B.in_pos[0]], B.in_fps[B.in_pos[0]], self.iB[B.in_pos[1]], B.in_fps[B.in_pos[1]])
        t4 = time.perf_counter()
        self.rB.wait(self.rB.execute_async(self.iB, self.oB))
        t5 = time.perf_counter()
        tb, fb = self.oB[B.taps[0]], B.out_fps[B.taps[0]]
        requant(self.oB[B.taps[1]], B.out_fps[B.taps[1]], self.iC[C.in_pos[2]], C.in_fps[C.in_pos[2]])   # bott
        requant(tb[..., :self.cb], fb, self.iC[C.in_pos[3]], C.in_fps[C.in_pos[3]])        # c0
        requant(tb[..., self.cb:], fb, self.iC[C.in_pos[4]], C.in_fps[C.in_pos[4]])        # c1
        t6 = time.perf_counter()
        if stub:
            time.sleep(self.sleep_s)
        else:
            attention_cpu(self.oB[B.qkv[0]], B.out_fps[B.qkv[0]], self.cfgs[1],
                          self.iC[C.in_pos[0]], C.in_fps[C.in_pos[0]], self.iC[C.in_pos[1]], C.in_fps[C.in_pos[1]])
        t7 = time.perf_counter()
        self.rC.wait(self.rC.execute_async(self.iC, self.oC))
        t8 = time.perf_counter()
        lv = yc.split_levels(self.head_t, self.head_s, imgsz=m.size, nc=80)
        boxes, sc, cl = yc.decode_e2e(lv, conf=self.args.conf, max_det=self.args.max_det, nc=80)
        boxes = yc.unletterbox(boxes, gain, pad, img.shape[1], img.shape[0])
        t9 = time.perf_counter()
        for k, dt in zip(STAGES[2:], (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5, t7 - t6, t8 - t7, t9 - t8)):
            t[k] += dt
        return boxes, sc, cl

    def warm(self, img, n):
        """Warm-up with the CPU attention (also in stub mode: it leaves real o / v in the buffers)."""
        z = {k: 0.0 for k in STAGES}
        for _ in range(max(n, 1)):
            self.frame(img, z, stub=False)

    def dpu_only(self):
        self.rA.wait(self.rA.execute_async(self.iA, self.oA))
        self.rB.wait(self.rB.execute_async(self.iB, self.oB))
        self.rC.wait(self.rC.execute_async(self.iC, self.oC))


def run_config(nthreads, mk_pipe, items, blobs, args, power_node):
    pipes = [mk_pipe() for _ in range(nthreads)]
    lock, state, n_items = threading.Lock(), {"next": 0}, len(items)
    per = [dict(t={k: 0.0 for k in STAGES}, lat=[], n=0, ndet=0, err=None) for _ in range(nthreads)]
    start_ev, stop_ev = threading.Event(), threading.Event()
    ready = [threading.Event() for _ in range(nthreads)]
    dpu_mode = args.mode == "dpu"

    def worker(ti):
        P, st = pipes[ti], per[ti]
        try:
            warm = cv2.imdecode(np.frombuffer(blobs[0], np.uint8), cv2.IMREAD_COLOR)
            P.warm(warm, args.warmup)
            ready[ti].set()
            start_ev.wait()
            if dpu_mode:
                while not stop_ev.is_set():
                    t0 = time.perf_counter()
                    P.dpu_only()
                    st["lat"].append(time.perf_counter() - t0)
                    st["n"] += 1
                return
            while True:
                with lock:
                    i = state["next"]
                    if i >= n_items:
                        break
                    state["next"] = i + 1
                t0 = time.perf_counter()
                buf = blobs[i]
                t1 = time.perf_counter()
                img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    raise RuntimeError("cannot decode %s" % items[i][1])
                t2 = time.perf_counter()
                boxes, sc, cl = P.frame(img, st["t"])
                t3 = time.perf_counter()
                st["t"]["read"] += t1 - t0
                st["t"]["jpeg"] += t2 - t1
                st["lat"].append(t3 - t0)
                st["n"] += 1
                st["ndet"] += int(sc.size)
        except Exception as e:
            st["err"] = repr(e)
        finally:
            ready[ti].set()

    ths = [threading.Thread(target=worker, args=(i,)) for i in range(nthreads)]
    for t in ths:
        t.start()
    for ev in ready:
        ev.wait()
    time.sleep(0.2)
    ps = bb.PowerSampler(power_node) if power_node else None
    if ps:
        ps.start()
    w0 = time.perf_counter()
    start_ev.set()
    if dpu_mode:
        time.sleep(args.dpu_secs)
        stop_ev.set()
    for t in ths:
        t.join()
    wall = time.perf_counter() - w0
    act, peak, nsamp = ps.stop() if ps else (float("nan"), float("nan"), 0)
    errs = [s["err"] for s in per if s["err"]]
    if errs:
        raise RuntimeError("worker failed: %s" % errs)
    n = sum(s["n"] for s in per)
    if not dpu_mode and n != n_items:
        raise RuntimeError("processed %d of %d images" % (n, n_items))
    lat = np.concatenate([np.asarray(s["lat"]) for s in per]) * 1000.0
    res = {"threads": nthreads, "images": n, "wall_s": wall, "fps": n / wall, "lat_mean_ms": float(lat.mean()),
           "lat_p50_ms": float(np.percentile(lat, 50)), "lat_p99_ms": float(np.percentile(lat, 99)),
           "active_W": act, "peak_W": peak, "power_samples": nsamp, "ndet": sum(s["ndet"] for s in per)}
    for k in STAGES:
        res[k] = 1000.0 * sum(s["t"][k] for s in per) / max(n, 1)
    del pipes
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--segA", required=True)
    ap.add_argument("--segB", required=True)
    ap.add_argument("--segC", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--ann", default="")
    ap.add_argument("--mode", choices=["fps", "dpu"], default="fps")
    ap.add_argument("--attn", choices=["cpu", "stub"], default="cpu")
    ap.add_argument("--engine_ms", type=float, default=0.93,
                    help="stub mode: time of BOTH attention blocks on our fabric engine (SPEC: 0.93 n, 1.86 s / m)")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--threads", default="1,2")
    ap.add_argument("--dpu_secs", type=float, default=20.0)
    ap.add_argument("--bit", default="/home/ubuntu/DPU-PYNQ/build/lib/pynq_dpu/dpu.bit")
    ap.add_argument("--pypath", default="/usr/lib/python3.10/site-packages:/home/ubuntu/DPU-PYNQ/build/lib")
    ap.add_argument("--fclk0_mhz", type=float, default=0.0,
                    help="set PL clock 0 after the overlay load (100 = design value, DPU 300 / 600 MHz); 0 = leave it")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--max_det", type=int, default=300)
    ap.add_argument("--in_round", choices=["half_up", "trunc"], default="half_up")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--cv_threads", type=int, default=-1,
                    help="cv2.setNumThreads for the OpenCV calls (resize, LUT); -1 = OpenCV default (all cores). "
                         "With several Python worker threads the OpenCV pool can oversubscribe the four A53 cores")
    ap.add_argument("--glue", choices=["lut", "ref"], default="lut",
                    help="hand-off re-quantization: lut = one cv2.LUT lookup per byte, ref = int16 shift (first run)")
    ap.add_argument("--out_dir", default="./bench_out")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.cv_threads >= 0:
        cv2.setNumThreads(args.cv_threads)
    print("OPENCV_THREADS", cv2.getNumThreads(), flush=True)

    if args.ann:
        a = json.load(open(args.ann))
        items = [(int(d["id"]), os.path.join(args.images, d["file_name"])) for d in sorted(a["images"], key=lambda d: d["id"])]
    else:
        items = [(int(os.path.splitext(os.path.basename(p))[0]), p) for p in sorted(glob.glob(os.path.join(args.images, "*.jpg")))]
    assert items, "no images under %s" % args.images
    items = items[:1] if args.mode == "dpu" else items[:args.n]

    for p in args.pypath.split(":"):
        if p and p not in sys.path:
            sys.path.insert(0, p)
    import xir
    import vart
    from pynq_dpu import DpuOverlay
    print("LOADING_OVERLAY", args.bit, flush=True)
    ov = DpuOverlay(args.bit)                              # programs the PL, copies the xclbin to /usr/lib
    fclk0 = bb.set_pl_clock(args.fclk0_mhz)                # before any runner exists (see bench_board.set_pl_clock)
    segs = [Seg(p, xir) for p in (args.segA, args.segB, args.segC)]

    def runners():
        return [vart.Runner.create_runner(s.sg, "run") for s in segs]

    first = runners()
    for s, r, nm in zip(segs, first, "ABC"):
        s.bind(r)
        s.describe("Seg" + nm)
    margs = argparse.Namespace(family="y26", conf=args.conf, iou=-1.0, max_det=args.max_det, rgb=1, pad=114,
                               lb_center=-1, multi_label=1, prototxt="", in_round=args.in_round, late_npz="")
    model = bb.Model(first[0], margs)
    if args.glue == "ref":
        global GLUE
        GLUE = "ref"
    requant_selfcheck()
    cfgs = [attn_cfg(segs[0].out_shapes[segs[0].qkv[0]][3]), attn_cfg(segs[1].out_shapes[segs[1].qkv[0]][3])]
    print("ATTENTION block1 %s tokens=%d | block2 %s tokens=%d" %
          (cfgs[0], segs[0].out_shapes[segs[0].qkv[0]][1] * segs[0].out_shapes[segs[0].qkv[0]][2],
           cfgs[1], segs[1].out_shapes[segs[1].qkv[0]][1] * segs[1].out_shapes[segs[1].qkv[0]][2]), flush=True)
    pool = [first]

    def mk_pipe():
        r = pool.pop() if pool else runners()
        return Pipeline(segs, r, model, args, cfgs)

    blobs = [open(p, "rb").read() for _, p in items]
    node, node_name = bb.find_power_node()
    idle = bb.idle_power(node)
    print("POWER_NODE %s NAME %s IDLE_W %.3f" % (node or "none", node_name or "none", idle), flush=True)
    print("BENCH_SPLIT tag=%s mode=%s attn=%s engine_ms=%g images=%d conf=%g" %
          (args.tag, args.mode, args.attn, args.engine_ms, len(items), args.conf), flush=True)

    csv_path = os.path.join(args.out_dir, "bench_split.csv")
    hdr = ["date", "tag", "mode", "attn", "engine_ms", "threads", "images", "fps", "lat_mean_ms", "lat_p50_ms",
           "lat_p99_ms"] + [k + "_ms" for k in STAGES] + \
          ["dpu_ms", "attn_ms", "glue_ms", "idle_W", "active_W", "peak_W", "fps_per_W", "dets_per_image",
           "fingerprint", "md5_A", "md5_B", "md5_C", "segA", "power_sensor", "in_round", "fclk0_mhz", "glue", "cv_threads"]
    new_file = not os.path.exists(csv_path)
    if not new_file:
        with open(csv_path) as f:
            old_hdr = f.readline().strip().split(",")
        if old_hdr != hdr:                               # never mix two layouts in one file
            csv_path = os.path.join(args.out_dir, "bench_split_%s.csv" % time.strftime("%Y%m%d_%H%M%S"))
            new_file = True
            print("CSV_HEADER_CHANGED writing a new file", csv_path, flush=True)
    for nt in [int(t) for t in args.threads.split(",") if t.strip()]:
        r = run_config(nt, mk_pipe, items, blobs, args, node)
        dpu = r["dpuA"] + r["dpuB"] + r["dpuC"]
        att = r["attn1"] + r["attn2"]
        glue = r["glueA"] + r["glueB"]
        fpw = r["fps"] / r["active_W"] if r["active_W"] == r["active_W"] and r["active_W"] > 0 else float("nan")
        if args.mode == "dpu":
            print("RESULT tag=%s mode=dpu threads=%d fps=%.2f ms_per_frame(A+B+C)=%.2f | W idle=%.3f active=%.3f" %
                  (args.tag, nt, r["fps"], r["lat_mean_ms"], idle, r["active_W"]), flush=True)
        else:
            print("RESULT tag=%s attn=%s threads=%d fps=%.2f lat_ms mean=%.2f p50=%.2f p99=%.2f | jpeg=%.2f pre=%.2f | "
                  "dpuA=%.2f dpuB=%.2f dpuC=%.2f (DPU %.2f) | attn1=%.2f attn2=%.2f (attn %.2f) | glueA=%.2f glueB=%.2f | "
                  "post=%.2f | W idle=%.3f active=%.3f fps/W=%.2f" %
                  (args.tag, args.attn, nt, r["fps"], r["lat_mean_ms"], r["lat_p50_ms"], r["lat_p99_ms"], r["jpeg"],
                   r["pre"], r["dpuA"], r["dpuB"], r["dpuC"], dpu, r["attn1"], r["attn2"], att, r["glueA"], r["glueB"],
                   r["post"], idle, r["active_W"], fpw), flush=True)
        with open(csv_path, "a", newline="") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(hdr)
                new_file = False
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), args.tag, args.mode, args.attn, args.engine_ms, nt,
                        r["images"], round(r["fps"], 3), round(r["lat_mean_ms"], 3), round(r["lat_p50_ms"], 3),
                        round(r["lat_p99_ms"], 3)] + [round(r[k], 3) for k in STAGES] +
                       [round(dpu, 3), round(att, 3), round(glue, 3), round(idle, 3), round(r["active_W"], 3),
                        round(r["peak_W"], 3), round(fpw, 3), round(r["ndet"] / max(r["images"], 1), 2),
                        segs[0].fp, segs[0].md5, segs[1].md5, segs[2].md5, args.segA, node_name, args.in_round,
                        round(fclk0, 3), GLUE, cv2.getNumThreads()])
        time.sleep(2.0)
    print("CSV_WRITTEN", csv_path, flush=True)
    print("BENCH_DONE", flush=True)


if __name__ == "__main__":
    main()
