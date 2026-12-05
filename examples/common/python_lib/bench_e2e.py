#!/usr/bin/env python3
# bench_e2e.py -- KV260 end-to-end run of the YOLO26 split model with the attention engine in the fabric (three DPU graphs, two engine blocks, NMS-free decode), Python pipeline.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
Run on the Kria as root in the PYNQ venv:  bash harness/run_py.sh e2e/bench_e2e.py ...
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HARNESS = os.path.join(os.path.dirname(HERE), "harness")
for _p in (HARNESS, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import y26_common as yc  # noqa: E402
import bench_board as bb  # noqa: E402
import bench_split as bs  # noqa: E402
import attn_golden as ag  # noqa: E402

import cv2  # noqa: E402

STAGES = bs.STAGES
EXTRA = ("lockw1", "engw1", "cyc1", "lockw2", "engw2", "cyc2")
ENG_BASE = 0xB0000000
R = dict(CTRL=0x00, STATUS=0x04, ID=0x08, VERSION=0x0C, SCRATCH=0x10, IN_ADDR=0x14, OUT_O=0x18,
         OUT_V=0x1C, N_TOK=0x20, N_HEADS=0x24, KMUL=0x28, KSH=0x2C, OSH=0x30, VSH=0x34, CYCLES=0x38,
         ERR=0x3C, BUILD=0x40, CHK=0x44, BUILD2=0x48, IRQ_STAT=0x4C, DBG=0x50)
ID_VAL = 0x59323641
DDR_LOW_END = 0x80000000          # the engine's master maps HP2_DDR_LOW only (32-bit addresses)
CFG_KEYS = ("IN_ADDR", "OUT_O", "OUT_V", "N_TOK", "N_HEADS", "KMUL", "KSH", "OSH", "VSH")
MARKER = None


def stage(s):
    """Marker line, synced before the step it names starts (as integ_bringup.py): if the board ever
    stops answering, the last line names the step."""
    if MARKER:
        with open(MARKER, "a") as f:
            f.write("%s %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), s))
            f.flush()
            os.fsync(f.fileno())
    print("STAGE", s, flush=True)


def md5_file(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


# ----------------------------------------------------------------------------- engine
class EngineError(RuntimeError):
    pass


class Engine:
    """The y26_attn engine behind its AXI4-Lite registers. Protocol of integ_bringup.Engine; the
    run is split in start() / finish() so that the caller may work between the two."""

    def __init__(self, eng_mhz, wait="sleep", overshoot_s=80e-6, timeout_s=3.0):
        from pynq import MMIO
        self.m = MMIO(ENG_BASE, 0x1000)
        self.mhz = float(eng_mhz)
        self.wait, self.overshoot_s, self.timeout_s = wait, overshoot_s, timeout_s
        self.lock = threading.Lock()
        self.shadow = {}
        self.hw_s = {}                      # (N_TOK, N_HEADS) -> seconds of the last run (CYCLES / clock)
        self.abort = None
        self.runs = 0
        idv, st, err = self.rd("ID"), self.rd("STATUS"), self.rd("ERR")
        build, build2, ver = self.rd("BUILD"), self.rd("BUILD2"), self.rd("VERSION")
        self.eb, self.q_par, self.n_max = (build >> 24) & 0xFF, (build >> 16) & 0xFF, build & 0xFFFF
        print("ENGINE_REGS ID 0x%08x VERSION 0x%08x BUILD 0x%08x (EB %d Q_PAR %d N_MAX %d) BUILD2 0x%08x "
              "STATUS 0x%x ERR 0x%x clock %.3f MHz" % (idv, ver, build, self.eb, self.q_par, self.n_max, build2,
                                                       st, err, self.mhz), flush=True)
        if idv != ID_VAL:
            raise EngineError("engine ID reads 0x%08x, expected 0x%08x" % (idv, ID_VAL))
        if st & 0x09:
            raise EngineError("engine not idle after the overlay load: STATUS 0x%x" % st)
        for v in (0xA5A55A5A, 0x12345678):                  # first write on this load
            self.wr("SCRATCH", v)
            g = self.rd("SCRATCH")
            if g != v:
                raise EngineError("SCRATCH reads 0x%08x after writing 0x%08x" % (g, v))

    def rd(self, name):
        return int(self.m.read(R[name])) & 0xFFFFFFFF

    def wr(self, name, v):
        self.m.write(R[name], int(v) & 0xFFFFFFFF)

    def configure_checked(self, job):
        """Every configuration register written and read back (set-up time only)."""
        with self.lock:
            for k in CFG_KEYS:
                self.wr(k, job[k])
                g = self.rd(k)
                if g != job[k]:
                    raise EngineError("register %s reads 0x%x after writing 0x%x" % (k, g, job[k]))
                self.shadow[k] = job[k]

    def start(self, job):
        """Takes the engine, writes the registers that differ from the last run, START.
        Returns the time spent waiting for the engine (s)."""
        t0 = time.perf_counter()
        if not self.lock.acquire(timeout=20.0):            # a holder that died between start and finish
            raise EngineError("engine lock not free after 20 s")
        t1 = time.perf_counter()
        try:
            if self.abort:
                raise EngineError("engine stopped earlier: %s" % self.abort)
            sh = self.shadow
            for k in CFG_KEYS:
                v = job[k]
                if sh.get(k) != v:
                    self.wr(k, v)
                    sh[k] = v
            self.key = (job["N_TOK"], job["N_HEADS"])
            self.wr("CTRL", 1)
            self.t_start = time.perf_counter()
        except BaseException:
            self.lock.release()
            raise
        return t1 - t0

    def finish(self):
        """Waits for DONE, reads CYCLES and CHK, gives the engine back.
        Returns (START-to-DONE wall s, cycles, chk). Never resets the engine."""
        try:
            ts = self.t_start
            if self.wait == "sleep":
                rem = self.hw_s.get(self.key, 0.0) - self.overshoot_s - (time.perf_counter() - ts)
                if rem > 20e-6:
                    time.sleep(rem)
            while True:
                st = self.rd("STATUS")
                t = time.perf_counter()
                if st & 0x2:
                    break
                if t - ts > self.timeout_s:
                    self.abort = "run did not finish in %.1f s: STATUS 0x%x DBG 0x%x ERR 0x%x (no reset issued)" % (
                        self.timeout_s, st, self.rd("DBG"), self.rd("ERR"))
                    stage("ENGINE_TIMEOUT " + self.abort)
                    raise EngineError(self.abort)
            cyc = self.rd("CYCLES")
            if st & 0x4:
                self.abort = "ERR 0x%x STATUS 0x%x after a run" % (self.rd("ERR"), st)
                stage("ENGINE_ERR " + self.abort)
                raise EngineError(self.abort)
            chk = self.rd("CHK")
            self.hw_s[self.key] = cyc / (self.mhz * 1e6)
            self.runs += 1
            return t - ts, cyc, chk
        finally:
            self.lock.release()


def checksum_fast(o, w, nh):
    """ag.checksum() without the Python loop. chk = rotl32(chk, 1) ^ fold(beat) is linear over
    GF(2): the result is the XOR of every beat's fold rotated by the number of beats after it."""
    n = o.shape[0]
    ob = np.ascontiguousarray(o).view(np.uint8).reshape(n, nh, ag.HD)
    wb = np.ascontiguousarray(w).view(np.uint8).reshape(n, nh, ag.HD)
    seq = np.stack([wb.transpose(1, 0, 2), ob.transpose(1, 0, 2)], axis=1)       # [nh, 2 (v, o), n, HD]
    words = np.ascontiguousarray(seq).reshape(-1, 4, 4).view("<u4").reshape(-1, 4)  # beat = 4 LE words
    fold = (words[:, 0] ^ words[:, 1] ^ words[:, 2] ^ words[:, 3]).astype(np.uint64)
    nb = fold.shape[0]
    rot = ((nb - 1 - np.arange(nb)) % 32).astype(np.uint64)
    v = ((fold << rot) | (fold >> (np.uint64(32) - rot))) & np.uint64(0xFFFFFFFF)
    return int(np.bitwise_xor.reduce(v))


# ----------------------------------------------------------------------------- pipeline
class Pipe:
    """Per-thread state: three runners, their buffers, the engine buffers, the frame function."""

    def __init__(self, segs, runners, model, args, cfgs, eng, attn, eb=10):
        self.A, self.B, self.C = segs
        self.rA, self.rB, self.rC = runners
        self.model, self.args, self.cfgs, self.eng, self.attn = model, args, cfgs, eng, attn
        self.iA, self.oA = self.A.buffers()
        self.iB, self.oB = self.B.buffers()
        self.iC, self.oC = self.C.buffers()
        A, B, C = self.A, self.B, self.C
        self.n_skip = len(A.taps) - 1
        assert len(B.in_pos) == 4 + self.n_skip and len(C.in_pos) == 5 and len(B.taps) == 2
        self.ca = A.out_shapes[A.taps[-1]][3] // 2               # t = a | b
        self.cb = B.out_shapes[B.taps[0]][3] // 2                # t2 = c0 | c1
        self.zc = bool(args.zero_copy)
        self.overlap = bool(args.overlap) and attn == "engine"
        self.blk = []
        self.chk = [0, 0]
        self.eb = eng.eb if eng is not None else eb
        self.perturb = None
        if attn == "engine":
            from pynq import allocate
        for k, (P, Q, oarr, iarr) in enumerate(((A, B, self.oA, self.iB), (B, C, self.oB, self.iC))):
            qp, po, pv = P.qkv[0], Q.in_pos[0], Q.in_pos[1]
            shq, sho, shv = P.out_shapes[qp], Q.in_shapes[po], Q.in_shapes[pv]
            cfg = cfgs[k]
            n, nh = shq[1] * shq[2], cfg["nh"]
            assert cfg["kd"] == ag.KD and cfg["hd"] == ag.HD, "engine constants are key_dim 32, head_dim 64"
            assert shq[3] == nh * ag.REC and sho == shv == (1, shq[1], shq[2], nh * ag.HD), (shq, sho, shv)
            assert 1 <= n <= 512 and 1 <= nh <= 8
            fq, fo, fv = P.out_fps[qp], Q.in_fps[po], Q.in_fps[pv]
            kmul, ksh = ag.kmul_ksh(cfg["scale"], fq)
            osh, vsh = fo - fq, fv - fq
            assert -16 <= osh <= 15 and -8 <= vsh <= 7, "fix_points outside the engine's shifts"
            par = dict(n=n, nh=nh, kmul=kmul, ksh=ksh, osh=osh, vsh=vsh, fq=fq, fo=fo, fv=fv,
                       src=(oarr, qp), dst_o=(iarr, po), dst_v=(iarr, pv))
            if attn != "engine":
                self.blk.append(par)
                continue
            assert n <= eng.n_max
            bq, bo, bv = (allocate(shape=s, dtype=np.int8, cacheable=int(args.buf_cacheable)) for s in (shq, sho, shv))
            for b in (bq, bo, bv):
                pa = int(b.device_address)
                if pa % 4096 or pa + b.nbytes > DDR_LOW_END:
                    raise EngineError("buffer at 0x%x is not page-aligned below 2 GB" % pa)
                b[...] = 0
                b.sync_to_device()                  # the last CPU write to o and v, flushed
            job = dict(IN_ADDR=int(bq.device_address), OUT_O=int(bo.device_address), OUT_V=int(bv.device_address),
                       N_TOK=n, N_HEADS=nh, KMUL=kmul, KSH=ksh, OSH=osh & 0x1F, VSH=vsh & 0xF)
            if self.zc:
                oarr[qp], iarr[po], iarr[pv] = bq, bo, bv
            par.update(job=job, bq=bq, bo=bo, bv=bv)
            self.blk.append(par)
        self.head_t = [self.oB[p] for p in B.head] + [self.oC[p] for p in C.head]
        self.head_s = [2.0 ** (-B.out_fps[p]) for p in B.head] + [2.0 ** (-C.out_fps[p]) for p in C.head]

    def describe(self, name):
        for k, b in enumerate(self.blk if self.attn == "engine" else []):
            j = b["job"]
            print("ENGINE_BLOCK %s block%d N=%d NH=%d fq=%d fo=%d fv=%d KMUL=%d KSH=%d OSH=%d VSH=%d "
                  "IN 0x%08x O 0x%08x V 0x%08x zero_copy=%d cacheable=%d" %
                  (name, k + 1, b["n"], b["nh"], b["fq"], b["fo"], b["fv"], b["kmul"], b["ksh"], b["osh"], b["vsh"],
                   j["IN_ADDR"], j["OUT_O"], j["OUT_V"], int(self.zc), int(self.args.buf_cacheable)), flush=True)

    # -- engine halves of one block
    def eng_start(self, k, t):
        b = self.blk[k]
        if not self.zc:
            np.copyto(b["bq"], b["src"][0][b["src"][1]])
        b["bq"].sync_to_device()
        t["lockw%d" % (k + 1)] += self.eng.start(b["job"])

    def eng_finish(self, k, t):
        b = self.blk[k]
        wall, cyc, chk = self.eng.finish()
        b["bo"].sync_from_device()
        b["bv"].sync_from_device()
        if not self.zc:
            np.copyto(b["dst_o"][0][b["dst_o"][1]], b["bo"])
            np.copyto(b["dst_v"][0][b["dst_v"][1]], b["bv"])
        self.chk[k] = chk
        t["engw%d" % (k + 1)] += wall
        t["cyc%d" % (k + 1)] += cyc

    def frame(self, img, t):
        """Runs one image; adds the stage times to dict t. Returns (boxes, scores, classes)."""
        A, B, C, m = self.A, self.B, self.C, self.model
        eng, ov, rq = self.attn == "engine", self.overlap, bs.requant
        t0 = time.perf_counter()
        gain, pad = m.pre(img, self.iA[0])
        t1 = time.perf_counter()
        self.rA.wait(self.rA.execute_async(self.iA, self.oA))
        t2 = time.perf_counter()
        if ov:
            self.eng_start(0, t)
        ta, fa = self.oA[A.taps[-1]], A.out_fps[A.taps[-1]]
        rq(ta[..., :self.ca], fa, self.iB[B.in_pos[2]], B.in_fps[B.in_pos[2]])        # a
        rq(ta[..., self.ca:], fa, self.iB[B.in_pos[3]], B.in_fps[B.in_pos[3]])        # b
        for k in range(self.n_skip):                                                  # skips
            p = B.in_pos[4 + k]
            rq(self.oA[A.taps[k]], A.out_fps[A.taps[k]], self.iB[p], B.in_fps[p])
        t3 = time.perf_counter()
        if eng:
            if not ov:
                self.eng_start(0, t)
            self.eng_finish(0, t)
        elif self.attn == "golden":
            self.attn_golden(0)
        else:
            bs.attention_cpu(self.oA[A.qkv[0]], A.out_fps[A.qkv[0]], self.cfgs[0],
                             self.iB[B.in_pos[0]], B.in_fps[B.in_pos[0]], self.iB[B.in_pos[1]], B.in_fps[B.in_pos[1]])
        t4 = time.perf_counter()
        self.rB.wait(self.rB.execute_async(self.iB, self.oB))
        t5 = time.perf_counter()
        if ov:
            self.eng_start(1, t)
        tb, fb = self.oB[B.taps[0]], B.out_fps[B.taps[0]]
        rq(self.oB[B.taps[1]], B.out_fps[B.taps[1]], self.iC[C.in_pos[2]], C.in_fps[C.in_pos[2]])   # bott
        rq(tb[..., :self.cb], fb, self.iC[C.in_pos[3]], C.in_fps[C.in_pos[3]])        # c0
        rq(tb[..., self.cb:], fb, self.iC[C.in_pos[4]], C.in_fps[C.in_pos[4]])        # c1
        t6 = time.perf_counter()
        if eng:
            if not ov:
                self.eng_start(1, t)
            self.eng_finish(1, t)
        elif self.attn == "golden":
            self.attn_golden(1)
        else:
            bs.attention_cpu(self.oB[B.qkv[0]], B.out_fps[B.qkv[0]], self.cfgs[1],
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

    def attn_golden(self, k):
        """The integer definition (attn_golden.attn_engine) on the ARM, ordinary NumPy buffers."""
        b = self.blk[k]
        x = np.ascontiguousarray(b["src"][0][b["src"][1]]).reshape(b["n"], -1)
        o, w = ag.attn_engine(x, b["nh"], b["kmul"], b["ksh"], b["osh"], b["vsh"], self.eb)
        od, vd = b["dst_o"][0][b["dst_o"][1]], b["dst_v"][0][b["dst_v"][1]]
        od[...] = o.reshape(od.shape)
        vd[...] = w.reshape(vd.shape)
        if k == 0 and self.perturb is not None:          # gate control: o of block 1 moved by 1 LSB at a given rate
            rs, rate = self.perturb
            flat = od.reshape(-1)
            m = rs.rand(flat.size) < rate
            d = np.where(rs.rand(flat.size) < 0.5, -1, 1)
            flat[m] = np.clip(flat[m].astype(np.int16) + d[m], -128, 127)

    def warm(self, img, n):
        z = new_t()
        for _ in range(max(n, 1)):
            self.frame(img, z)

    # -- the tensors of the frame that just ran, and the golden model on them
    def tensors(self, k):
        """(qkv, o, v) of block k as plain int8 arrays [N, C] (copies)."""
        b = self.blk[k]
        if self.attn == "engine":
            q, o, v = b["bq"], b["bo"], b["bv"]
        else:
            q, o, v = b["src"][0][b["src"][1]], b["dst_o"][0][b["dst_o"][1]], b["dst_v"][0][b["dst_v"][1]]
        return (np.array(q).reshape(b["n"], -1), np.array(o).reshape(b["n"], -1), np.array(v).reshape(b["n"], -1))

    def golden_check(self, k):
        """Engine buffers and CHK of block k against the integer definition on the same qkv.
        Returns (bytes compared, o bytes differing, v bytes differing, chk equal)."""
        b = self.blk[k]
        x, eo, ev = self.tensors(k)
        o, w = ag.attn_engine(x, b["nh"], b["kmul"], b["ksh"], b["osh"], b["vsh"], self.eb)
        return (2 * o.size, int(np.count_nonzero(o != eo)), int(np.count_nonzero(w != ev)),
                checksum_fast(o, w, b["nh"]) == self.chk[k])


def checksum_selfcheck():
    """The fast checksum against the golden file's own loop, on random data (two shapes)."""
    rs = np.random.RandomState(7)
    for n, nh in ((24, 2), (9, 4)):
        o_t = rs.randint(-128, 128, (n, nh * ag.HD)).astype(np.int8)
        w_t = rs.randint(-128, 128, (n, nh * ag.HD)).astype(np.int8)
        assert checksum_fast(o_t, w_t, nh) == ag.checksum(o_t, w_t, nh), "checksum_fast differs from attn_golden.checksum"
    print("CHECKSUM_FAST equals attn_golden.checksum on 2 random cases", flush=True)


def new_t():
    return {k: 0.0 for k in STAGES + EXTRA}


# ----------------------------------------------------------------------------- threaded run
def run_config(pipes, items, blobs, args, power_node, keep_dets, verify_every):
    nthreads = len(pipes)
    lock, state, n_items = threading.Lock(), {"next": 0}, len(items)
    per = [dict(t=new_t(), lat=[], n=0, ndet=0, err=None, dets=[], ver=[0, 0, 0, 0, 0]) for _ in range(nthreads)]
    start_ev = threading.Event()
    ready = [threading.Event() for _ in range(nthreads)]

    def worker(ti):
        P, st = pipes[ti], per[ti]
        try:
            warm = cv2.imdecode(np.frombuffer(blobs[0], np.uint8), cv2.IMREAD_COLOR)
            P.warm(warm, args.warmup)
            ready[ti].set()
            start_ev.wait()
            while True:
                with lock:
                    i = state["next"]
                    if i >= n_items:
                        break
                    state["next"] = i + 1
                t0 = time.perf_counter()
                buf = blobs[i] if blobs is not None and blobs[i] is not None else np.fromfile(items[i][1], dtype=np.uint8)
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
                if keep_dets:
                    st["dets"].append((items[i][0], boxes, sc, cl))
                if verify_every > 0 and i % verify_every == 0:      # off the latency clock, inside the wall time
                    for k in (0, 1):
                        nb, do, dv, ok = P.golden_check(k)
                        v = st["ver"]
                        v[0] += 1
                        v[1] += nb
                        v[2] += do
                        v[3] += dv
                        v[4] += 0 if ok else 1
                        if do or dv or not ok:
                            print("VERIFY_MISMATCH image %d block %d o %d v %d chk_ok %d" % (items[i][0], k + 1, do, dv, ok),
                                  flush=True)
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
    for t in ths:
        t.join()
    wall = time.perf_counter() - w0
    act, peak, nsamp = ps.stop() if ps else (float("nan"), float("nan"), 0)
    errs = [s["err"] for s in per if s["err"]]
    if errs:
        raise RuntimeError("worker failed: %s" % errs)
    n = sum(s["n"] for s in per)
    if n != n_items:
        raise RuntimeError("processed %d of %d images" % (n, n_items))
    lat = np.concatenate([np.asarray(s["lat"]) for s in per]) * 1000.0
    res = {"threads": nthreads, "images": n, "wall_s": wall, "fps": n / wall, "lat_mean_ms": float(lat.mean()),
           "lat_p50_ms": float(np.percentile(lat, 50)), "lat_p99_ms": float(np.percentile(lat, 99)),
           "active_W": act, "peak_W": peak, "power_samples": nsamp, "ndet": sum(s["ndet"] for s in per)}
    for k in STAGES + EXTRA:
        res[k] = sum(s["t"][k] for s in per) / max(n, 1) * (1.0 if k.startswith("cyc") else 1000.0)
    res["dets"] = [d for s in per for d in s["dets"]]
    res["ver"] = [sum(s["ver"][j] for s in per) for j in range(5)]
    return res


# ----------------------------------------------------------------------------- gate
def iou_matrix(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def det_compare(e, c, thr):
    """Engine-path detections against ARM-float-attention detections of the same image.
    One-to-one pairing: engine boxes in score order, each takes the unused float box of the same
    class with the highest IoU (the NMS-free head emits near-duplicates, so a free argmax would
    pair two engine boxes with one float box). Counted at IoU >= thr and at IoU >= 0.5."""
    (be, se, ce), (bc, sc, cc) = e, c
    nan = float("nan")
    d = dict(n_eng=int(se.size), n_cpu=int(sc.size), matched=0, matched50=0, iou_min=nan, iou_mean=nan,
             score_diff_max=nan, score_diff_mean=nan, coord_diff_max_px=nan,
             identical=int(se.size == sc.size and np.array_equal(ce, cc) and np.array_equal(be, bc) and np.array_equal(se, sc)))
    if se.size == 0 or sc.size == 0:
        return d
    iou = iou_matrix(be.astype(np.float64), bc.astype(np.float64))
    iou[ce[:, None] != cc[None, :]] = 0.0
    used = np.zeros(sc.size, dtype=bool)
    pairs = []
    for i in np.argsort(-se, kind="stable"):
        row = np.where(used, -1.0, iou[i])
        j = int(row.argmax())
        if row[j] >= 0.5:
            used[j] = True
            pairs.append((int(i), j, float(row[j])))
    d["matched50"] = len(pairs)
    hi = [p for p in pairs if p[2] >= thr]
    d["matched"] = len(hi)
    if pairs:
        ie = np.array([p[0] for p in pairs])
        ic = np.array([p[1] for p in pairs])
        io = np.array([p[2] for p in pairs])
        ds = np.abs(se[ie].astype(np.float64) - sc[ic])
        d.update(iou_min=float(io.min()), iou_mean=float(io.mean()), score_diff_max=float(ds.max()),
                 score_diff_mean=float(ds.mean()), coord_diff_max_px=float(np.abs(be[ie] - bc[ic]).max()))
    return d


def run_gate(pe, pg, pc, items, args, out_dir):
    """pe: engine pipeline; pg: the same frame with the integer definition on the ARM (attn_golden, ordinary
    NumPy buffers, own runners); pc: ARM float attention (bench_split.attention_cpu, own runners)."""
    rows, tot = [], dict(bytes=0, o_diff=0, v_diff=0, chk_bad=0, runs=0, qkv1_dpu_diff=0)
    keep = {}
    te, tg, tc = new_t(), new_t(), new_t()
    for idx, (iid, path) in enumerate(items):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        de = pe.frame(img, te)
        head_e = [np.array(h) for h in pe.head_t]
        row = dict(image_id=iid)
        eng_t = []
        for k in (0, 1):
            nb, do, dv, ok = pe.golden_check(k)
            eng_t.append(pe.tensors(k))
            tot["bytes"] += nb
            tot["o_diff"] += do
            tot["v_diff"] += dv
            tot["chk_bad"] += 0 if ok else 1
            tot["runs"] += 1
            row.update({"b%d_o_diff" % (k + 1): do, "b%d_v_diff" % (k + 1): dv, "b%d_chk_ok" % (k + 1): int(ok),
                        "b%d_chk" % (k + 1): "0x%08x" % pe.chk[k]})
        # the whole frame again with the integer definition on the ARM: every head value must be equal
        dg = pg.frame(img, tg)
        hg = np.concatenate([(a != np.asarray(b)).ravel() for a, b in zip(head_e, pg.head_t)])
        row.update(head_values=int(hg.size), head_differ_vs_arm_integer=int(np.count_nonzero(hg)),
                   dets_identical_to_arm_integer=int(all(np.array_equal(x, y) for x, y in zip(de, dg))))
        dc = pc.frame(img, tc)
        # block 1 has the same qkv in both paths (the DPU is deterministic): engine o against float o
        q_c = np.array(pc.oA[pc.A.qkv[0]]).reshape(eng_t[0][0].shape)
        o_c = np.array(pc.iB[pc.B.in_pos[0]]).reshape(eng_t[0][1].shape)
        v_c = np.array(pc.iB[pc.B.in_pos[1]]).reshape(eng_t[0][2].shape)
        dq = int(np.count_nonzero(q_c != eng_t[0][0]))
        tot["qkv1_dpu_diff"] += dq
        dlsb = np.abs(o_c.astype(np.int16) - eng_t[0][1].astype(np.int16))
        row.update(qkv1_diff_between_paths=dq, o1_vs_float_max_lsb=int(dlsb.max()), o1_vs_float_mean_lsb=float(dlsb.mean()),
                   o1_vs_float_equal_pct=float(100.0 * np.mean(dlsb == 0)),
                   v1_vs_float_diff=int(np.count_nonzero(v_c != eng_t[0][2])))
        # the six INT8 head tensors (what the decode reads) of the two paths
        hd = np.concatenate([np.abs(a.astype(np.int16) - np.asarray(b).astype(np.int16)).ravel()
                             for a, b in zip(head_e, pc.head_t)])
        row.update(head_differ=int(np.count_nonzero(hd)), head_max_lsb=int(hd.max()),
                   head_differ_gt1=int(np.count_nonzero(hd > 1)))
        row.update(det_compare(de, dc, args.gate_iou))
        # control: how far do the head tensors move when o of block 1 changes by 1 LSB at the rate measured
        # between the engine and the float attention? (ARM integer path, o1 perturbed at random, same image)
        if idx < args.gate_control:
            rate = 1.0 - row["o1_vs_float_equal_pct"] / 100.0
            pg.perturb = (np.random.RandomState(1000 + idx), rate)
            pg.frame(img, new_t())
            pg.perturb = None
            hp = np.concatenate([np.abs(a.astype(np.int16) - np.asarray(b).astype(np.int16)).ravel()
                                 for a, b in zip(head_e, pg.head_t)])
            row.update(ctl_rate_pct=100.0 * rate, ctl_head_differ=int(np.count_nonzero(hp)), ctl_head_max_lsb=int(hp.max()),
                       ctl_head_differ_gt1=int(np.count_nonzero(hp > 1)))
        else:
            row.update(ctl_rate_pct=float("nan"), ctl_head_differ=-1, ctl_head_max_lsb=-1, ctl_head_differ_gt1=-1)
        rows.append(row)
        if idx < 2:
            keep.update({"img%d_qkv1" % iid: eng_t[0][0], "img%d_o1" % iid: eng_t[0][1], "img%d_v1" % iid: eng_t[0][2],
                         "img%d_qkv2" % iid: eng_t[1][0], "img%d_o2" % iid: eng_t[1][1], "img%d_v2" % iid: eng_t[1][2],
                         "img%d_o1_float" % iid: o_c})
        print("GATE image %d | block1 o_diff %d v_diff %d chk %s | block2 o_diff %d v_diff %d chk %s | dets engine %d "
              "float %d paired IoU>=0.5 %d IoU>=%.2f %d iou_min %.4f score_diff_max %.4f identical %d | head INT8 differ "
              "%d of %d (max %d LSB) | o1 vs float: max %d LSB, equal %.1f %% | vs ARM integer path: head differ %d, "
              "dets identical %d" %
              (iid, row["b1_o_diff"], row["b1_v_diff"], "ok" if row["b1_chk_ok"] else "BAD",
               row["b2_o_diff"], row["b2_v_diff"], "ok" if row["b2_chk_ok"] else "BAD",
               row["n_eng"], row["n_cpu"], row["matched50"], args.gate_iou, row["matched"], row["iou_min"],
               row["score_diff_max"], row["identical"], row["head_differ"], row["head_values"], row["head_max_lsb"],
               row["o1_vs_float_max_lsb"], row["o1_vs_float_equal_pct"], row["head_differ_vs_arm_integer"],
               row["dets_identical_to_arm_integer"]), flush=True)
    n_eng = sum(r["n_eng"] for r in rows)
    n_cpu = sum(r["n_cpu"] for r in rows)
    matched = sum(r["matched"] for r in rows)
    matched50 = sum(r["matched50"] for r in rows)
    mm = [r for r in rows if r["matched50"]]
    wts = [r["matched50"] for r in mm]
    hv = sum(r["head_values"] for r in rows)
    summ = dict(images=len(rows), engine_runs=tot["runs"], output_bytes_compared=tot["bytes"], o_bytes_differ=tot["o_diff"],
                v_bytes_differ=tot["v_diff"], chk_mismatch=tot["chk_bad"], qkv1_bytes_differ_between_paths=tot["qkv1_dpu_diff"],
                conf=args.conf, iou_thr=args.gate_iou, dets_engine=n_eng, dets_float=n_cpu,
                dets_paired_iou50=matched50, dets_paired_iou50_pct=100.0 * matched50 / max(n_eng, 1),
                dets_paired_iou_thr=matched, dets_paired_iou_thr_pct=100.0 * matched / max(n_eng, 1),
                images_identical_dets=sum(r["identical"] for r in rows),
                images_same_count=sum(int(r["n_eng"] == r["n_cpu"]) for r in rows),
                iou_min=min((r["iou_min"] for r in mm), default=float("nan")),
                iou_mean=float(np.average([r["iou_mean"] for r in mm], weights=wts)) if mm else float("nan"),
                score_diff_max=max((r["score_diff_max"] for r in mm), default=float("nan")),
                score_diff_mean=float(np.average([r["score_diff_mean"] for r in mm], weights=wts)) if mm else float("nan"),
                coord_diff_max_px=max((r["coord_diff_max_px"] for r in mm), default=float("nan")),
                head_differ_vs_arm_integer=sum(r["head_differ_vs_arm_integer"] for r in rows),
                images_dets_identical_to_arm_integer=sum(r["dets_identical_to_arm_integer"] for r in rows),
                arm_integer_attention_ms_per_frame=1000.0 * (tg["attn1"] + tg["attn2"]) / max(len(rows), 1),
                head_values=hv, head_differ=sum(r["head_differ"] for r in rows),
                head_differ_pct=100.0 * sum(r["head_differ"] for r in rows) / max(hv, 1),
                head_differ_gt1=sum(r["head_differ_gt1"] for r in rows), head_max_lsb=max(r["head_max_lsb"] for r in rows),
                o1_vs_float_max_lsb=max(r["o1_vs_float_max_lsb"] for r in rows),
                o1_vs_float_mean_lsb=float(np.mean([r["o1_vs_float_mean_lsb"] for r in rows])),
                o1_vs_float_equal_pct=float(np.mean([r["o1_vs_float_equal_pct"] for r in rows])),
                v1_vs_float_differ=sum(r["v1_vs_float_diff"] for r in rows),
                arm_float_attention_ms_per_frame=1000.0 * (tc["attn1"] + tc["attn2"]) / max(len(rows), 1),
                engine_ms_per_frame_stage=1000.0 * (te["attn1"] + te["attn2"]) / max(len(rows), 1))
    ctl = [r for r in rows if r["ctl_head_differ"] >= 0]
    if ctl:
        summ.update(control_images=len(ctl), control_o1_changed_pct=float(np.mean([r["ctl_rate_pct"] for r in ctl])),
                    control_head_differ_pct=100.0 * sum(r["ctl_head_differ"] for r in ctl) / sum(r["head_values"] for r in ctl),
                    control_head_differ_gt1_pct=100.0 * sum(r["ctl_head_differ_gt1"] for r in ctl) / sum(r["head_values"] for r in ctl),
                    control_head_max_lsb=max(r["ctl_head_max_lsb"] for r in ctl),
                    same_images_float_head_differ_pct=100.0 * sum(r["head_differ"] for r in ctl) / sum(r["head_values"] for r in ctl),
                    same_images_float_head_differ_gt1_pct=100.0 * sum(r["head_differ_gt1"] for r in ctl) / sum(r["head_values"] for r in ctl))
    bit_ok = tot["o_diff"] == 0 and tot["v_diff"] == 0 and tot["chk_bad"] == 0
    e2e_ok = summ["head_differ_vs_arm_integer"] == 0 and summ["images_dets_identical_to_arm_integer"] == len(rows)
    summ["e2e_equal_to_arm_integer_path"] = bool(e2e_ok)
    det_ok = summ["dets_paired_iou50_pct"] >= 90.0
    summ["bit_exact"], summ["dets_near_identical"] = bool(bit_ok), bool(det_ok)
    with open(os.path.join(out_dir, "gate_%s.json" % args.tag), "w") as f:
        json.dump(dict(summary=summ, images=rows), f, indent=1)
    with open(os.path.join(out_dir, "gate_%s.csv" % args.tag), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(os.path.join(out_dir, "gate_%s_tensors.npz" % args.tag), **keep)
    print("GATE_SUMMARY", json.dumps(summ), flush=True)
    print("GATE_BITEXACT %s: %d engine runs, %d output bytes, o differ %d, v differ %d, CHK mismatches %d" %
          ("PASS" if bit_ok else "FAIL", tot["runs"], tot["bytes"], tot["o_diff"], tot["v_diff"], tot["chk_bad"]), flush=True)
    print("GATE_E2E_VS_ARM_INTEGER %s: head INT8 values differing %d of %d; images with identical detections %d of %d" %
          ("PASS" if e2e_ok else "FAIL", summ["head_differ_vs_arm_integer"], hv,
           summ["images_dets_identical_to_arm_integer"], len(rows)), flush=True)
    print("GATE_DETS %s (conf %.3g): engine path %d detections, float-attention path %d; paired one to one, same class: "
          "%d (%.2f %%) at IoU >= 0.5, %d (%.2f %%) at IoU >= %.2f; mean IoU %.4f, mean |score difference| %.4f, max %.4f; "
          "images with identical detections %d of %d | head INT8 values differing %d of %d (%.3f %%), max %d LSB, "
          "more than 1 LSB: %d" %
          ("PASS" if det_ok else "FAIL", args.conf, n_eng, n_cpu, matched50, summ["dets_paired_iou50_pct"], matched,
           summ["dets_paired_iou_thr_pct"], args.gate_iou, summ["iou_mean"], summ["score_diff_mean"], summ["score_diff_max"],
           summ["images_identical_dets"], len(rows), summ["head_differ"], hv, summ["head_differ_pct"], summ["head_max_lsb"],
           summ["head_differ_gt1"]), flush=True)
    if ctl:
        print("GATE_CONTROL %d images, ARM integer path with o of block 1 moved by 1 LSB in %.3f %% of its values at random: "
              "head INT8 values differing %.2f %% (more than 1 LSB: %.2f %%, max %d LSB). Engine path against float "
              "attention on the same images: %.2f %% (more than 1 LSB: %.2f %%)" %
              (len(ctl), summ["control_o1_changed_pct"], summ["control_head_differ_pct"], summ["control_head_differ_gt1_pct"],
               summ["control_head_max_lsb"], summ["same_images_float_head_differ_pct"],
               summ["same_images_float_head_differ_gt1_pct"]), flush=True)
    return bit_ok and e2e_ok and det_ok


# ----------------------------------------------------------------------------- main
def main():
    global MARKER
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--segA", required=True)
    ap.add_argument("--segB", required=True)
    ap.add_argument("--segC", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--ann", default="")
    ap.add_argument("--mode", choices=["gate", "fps", "map"], default="fps")
    ap.add_argument("--n", type=int, default=500, help="fps: images; gate: images (use 20)")
    ap.add_argument("--limit", type=int, default=0, help="map: only the first N images by id (0 = all)")
    ap.add_argument("--threads", default="1,2,4")
    ap.add_argument("--bit", default="integ/overlay/B150/dpu.bit", help="combined overlay (DPU + engine)")
    ap.add_argument("--pypath", default="/usr/lib/python3.10/site-packages:/home/ubuntu/DPU-PYNQ/build/lib")
    ap.add_argument("--fclk0_mhz", type=float, default=100.0, help="PL clock 0 after the overlay load (LESSONS 82)")
    ap.add_argument("--eng_mhz", type=float, default=150.0, help="engine clock at fclk0 = 100 MHz (build B150: 150)")
    ap.add_argument("--eng_wait", choices=["sleep", "spin"], default="sleep")
    ap.add_argument("--overlap", type=int, default=0, help="1: START the engine before the hand-off work, collect after")
    ap.add_argument("--zero_copy", type=int, default=1, help="1: the engine's DDR buffers are the VART arrays")
    ap.add_argument("--buf_cacheable", type=int, default=1,
                    help="pynq.allocate(cacheable=...) of the engine buffers: 1 = cached CPU mapping (flush before, "
                         "invalidate after each run); 0 = PYNQ default, write-combined mapping (slow CPU reads)")
    ap.add_argument("--conf", type=float, default=-1.0, help="default 0.25 (fps, gate) / 0.001 (map)")
    ap.add_argument("--max_det", type=int, default=300)
    ap.add_argument("--in_round", choices=["half_up", "trunc"], default="half_up")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--cv_threads", type=int, default=-1)
    ap.add_argument("--glue", choices=["lut", "ref"], default="lut")
    ap.add_argument("--verify_every", type=int, default=0,
                    help="fps / map: golden check of every K-th image's two blocks inside the run (0 = off)")
    ap.add_argument("--gate_iou", type=float, default=0.9)
    ap.add_argument("--gate_control", type=int, default=5, help="gate: images of the 1-LSB sensitivity control")
    ap.add_argument("--no_preload", action="store_true", help="read each JPEG from the SD card inside the loop")
    ap.add_argument("--out_dir", default="./e2e/out")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    if args.conf < 0:
        args.conf = 0.001 if args.mode == "map" else 0.25
    os.makedirs(args.out_dir, exist_ok=True)
    MARKER = os.path.join(args.out_dir, "stage.txt")
    if args.cv_threads >= 0:
        cv2.setNumThreads(args.cv_threads)
    print("OPENCV_THREADS", cv2.getNumThreads(), flush=True)
    for nm, p in (("bench_e2e.py", os.path.abspath(__file__)), ("attn_golden.py", ag.__file__), ("bench_split.py", bs.__file__),
                  ("bench_board.py", bb.__file__), ("y26_common.py", yc.__file__)):
        print("SOURCE %s md5=%s" % (nm, md5_file(p)), flush=True)

    if args.ann:
        a = json.load(open(args.ann))
        items = [(int(d["id"]), os.path.join(args.images, d["file_name"])) for d in sorted(a["images"], key=lambda d: d["id"])]
        del a
    else:
        items = [(int(os.path.splitext(os.path.basename(p))[0]), p) for p in sorted(glob.glob(os.path.join(args.images, "*.jpg")))]
    assert items, "no images under %s" % args.images
    if args.mode == "map":
        items = items[:args.limit] if args.limit > 0 else items
    else:
        items = items[:args.n]
    tlist = [int(t) for t in args.threads.split(",") if t.strip()]
    if args.mode == "gate":
        tlist = [1]
    elif args.mode == "map":
        tlist = tlist[:1]

    for p in args.pypath.split(":"):
        if p and p not in sys.path:
            sys.path.insert(0, p)
    import pynq
    import xir
    import vart
    from pynq_dpu import DpuOverlay
    trio = [os.path.splitext(args.bit)[0] + e for e in (".bit", ".hwh", ".xclbin")]
    for p in trio:
        assert os.path.isfile(p), "missing %s" % p
    bit_md5 = md5_file(trio[0])
    stage("start tag=%s mode=%s images=%d threads=%s" % (args.tag, args.mode, len(items), tlist))
    stage("overlay_load %s md5=%s" % (args.bit, bit_md5))
    ov = DpuOverlay(args.bit)                              # programs the PL
    stage("overlay_loaded fclk0=%.3f" % float(pynq.Clocks.fclk0_mhz))
    fclk0 = bb.set_pl_clock(args.fclk0_mhz)                # before any runner or engine access exists
    time.sleep(0.5)
    stage("clock fclk0 %.3f MHz" % fclk0)
    if args.fclk0_mhz > 0 and abs(fclk0 - args.fclk0_mhz) > 0.5:
        raise SystemExit("fclk0 reads %.3f MHz, wanted %.3f" % (fclk0, args.fclk0_mhz))
    os.environ["XLNX_VART_FIRMWARE"] = trio[2]
    eng_mhz = args.eng_mhz * fclk0 / 100.0
    segs = [bs.Seg(p, xir) for p in (args.segA, args.segB, args.segC)]

    def runners():
        return [vart.Runner.create_runner(s.sg, "run") for s in segs]

    stage("dpu_runners")
    first = runners()
    for s, r, nm in zip(segs, first, "ABC"):
        s.bind(r)
        s.describe("Seg" + nm)
    margs = argparse.Namespace(family="y26", conf=args.conf, iou=-1.0, max_det=args.max_det, rgb=1, pad=114,
                               lb_center=-1, multi_label=1, prototxt="", in_round=args.in_round, late_npz="")
    model = bb.Model(first[0], margs)
    if args.glue == "ref":
        bs.GLUE = "ref"
    bs.requant_selfcheck()
    cfgs = [bs.attn_cfg(segs[0].out_shapes[segs[0].qkv[0]][3]), bs.attn_cfg(segs[1].out_shapes[segs[1].qkv[0]][3])]
    print("ATTENTION block1 %s | block2 %s" % (cfgs[0], cfgs[1]), flush=True)
    checksum_selfcheck()
    stage("engine_open")
    eng = Engine(eng_mhz, wait=args.eng_wait)
    pool = [first]
    pipes = []
    for i in range(max(tlist)):
        P = Pipe(segs, pool.pop() if pool else runners(), model, args, cfgs, eng, "engine")
        P.describe("thread%d" % i)
        pipes.append(P)
    stage("engine_configure_check")
    for b in pipes[0].blk:
        eng.configure_checked(b["job"])
    stage("engine_first_runs")
    img0 = cv2.imread(items[0][1], cv2.IMREAD_COLOR)
    z = new_t()
    pipes[0].frame(img0, z)
    for k in (0, 1):
        nb, do, dv, ok = pipes[0].golden_check(k)
        print("ENGINE_FIRST_RUN block%d cycles %d = %.4f ms at %.3f MHz | wall %.4f ms | golden: o differ %d v differ %d "
              "of %d bytes, CHK %s" % (k + 1, z["cyc%d" % (k + 1)], z["cyc%d" % (k + 1)] / (eng_mhz * 1e3), eng_mhz,
                                       1e3 * z["engw%d" % (k + 1)], do, dv, nb, "equal" if ok else "DIFFERENT"), flush=True)
        if do or dv or not ok:
            stage("FAIL first engine run differs from the golden model")
            raise SystemExit(1)

    node, node_name = bb.find_power_node()
    idle = bb.idle_power(node)
    print("POWER_NODE %s NAME %s IDLE_W %.3f" % (node or "none", node_name or "none", idle), flush=True)
    print("BENCH_E2E tag=%s mode=%s attn=engine images=%d conf=%g max_det=%d overlap=%d zero_copy=%d buf_cacheable=%d eng_wait=%s bit_md5=%s" %
          (args.tag, args.mode, len(items), args.conf, args.max_det, args.overlap, args.zero_copy, args.buf_cacheable,
           args.eng_wait, bit_md5),
          flush=True)

    if args.mode == "gate":
        stage("gate_begin")
        pg = Pipe(segs, runners(), model, args, cfgs, None, "golden", eb=eng.eb)
        pc = Pipe(segs, runners(), model, args, cfgs, None, "cpu")
        ok = run_gate(pipes[0], pg, pc, items, args, args.out_dir)
        stage("GATE_PASS" if ok else "GATE_FAIL")
        print("BENCH_DONE", flush=True)
        sys.exit(0 if ok else 1)

    blobs = None
    if not args.no_preload:
        blobs = [open(p, "rb").read() for _, p in items]
        print("PRELOADED %d JPEGs, %.1f MB" % (len(blobs), sum(len(b) for b in blobs) / 1e6), flush=True)
    else:
        blobs = [open(items[0][1], "rb").read()] + [None] * (len(items) - 1)

    csv_path = os.path.join(args.out_dir, "bench_e2e.csv")
    hdr = ["date", "tag", "mode", "attn", "threads", "images", "fps", "lat_mean_ms", "lat_p50_ms", "lat_p99_ms"] + \
          [k + "_ms" for k in STAGES] + \
          ["dpu_ms", "attn_ms", "glue_ms", "eng_lockwait_ms", "eng_start_to_done_ms", "eng_hw_ms", "eng_cycles_b1",
           "eng_cycles_b2", "eng_mhz", "idle_W", "active_W", "peak_W", "fps_per_W", "power_samples", "dets_per_image", "conf",
           "verify_runs", "verify_bytes", "verify_o_diff", "verify_v_diff", "verify_chk_bad",
           "fingerprint", "md5_A", "md5_B", "md5_C", "bit_md5", "segA", "power_sensor", "in_round", "fclk0_mhz", "glue",
           "cv_threads", "overlap", "zero_copy", "eng_wait", "preload", "buf_cacheable"]
    new_file = not os.path.exists(csv_path)
    if not new_file:
        with open(csv_path) as f:
            old_hdr = f.readline().strip().split(",")
        if old_hdr != hdr:                               # never mix two layouts in one file
            csv_path = os.path.join(args.out_dir, "bench_e2e_%s.csv" % time.strftime("%Y%m%d_%H%M%S"))
            new_file = True
    rc = 0
    for nt in tlist:
        stage("run_begin threads=%d" % nt)
        keep = args.mode == "map"
        r = run_config(pipes[:nt], items, blobs, args, node, keep, args.verify_every)
        dpu = r["dpuA"] + r["dpuB"] + r["dpuC"]
        att = r["attn1"] + r["attn2"]
        glue = r["glueA"] + r["glueB"]
        lockw = r["lockw1"] + r["lockw2"]
        engw = r["engw1"] + r["engw2"]
        hw = (r["cyc1"] + r["cyc2"]) / (eng_mhz * 1e3)
        fpw = r["fps"] / r["active_W"] if r["active_W"] == r["active_W"] and r["active_W"] > 0 else float("nan")
        ver = r["ver"]
        print("RESULT tag=%s attn=engine threads=%d fps=%.2f lat_ms mean=%.2f p50=%.2f p99=%.2f | jpeg=%.2f pre=%.2f | "
              "dpuA=%.2f dpuB=%.2f dpuC=%.2f (DPU %.2f) | engine1=%.3f engine2=%.3f (stage %.3f: lock wait %.3f, "
              "START-to-DONE %.3f, hardware %.3f = %d + %d cycles at %.2f MHz) | glueA=%.2f glueB=%.2f | post=%.2f | "
              "W idle=%.3f active=%.3f fps/W=%.2f | dets/img %.2f" %
              (args.tag, nt, r["fps"], r["lat_mean_ms"], r["lat_p50_ms"], r["lat_p99_ms"], r["jpeg"], r["pre"],
               r["dpuA"], r["dpuB"], r["dpuC"], dpu, r["attn1"], r["attn2"], att, lockw, engw, hw, round(r["cyc1"]),
               round(r["cyc2"]), eng_mhz, r["glueA"], r["glueB"], r["post"], idle, r["active_W"], fpw,
               r["ndet"] / max(r["images"], 1)), flush=True)
        if args.verify_every > 0:
            bad = ver[2] or ver[3] or ver[4]
            rc = rc or (1 if bad else 0)
            print("VERIFY threads=%d engine runs checked %d, output bytes %d, o differ %d, v differ %d, CHK mismatches %d: %s" %
                  (nt, ver[0], ver[1], ver[2], ver[3], ver[4], "FAIL" if bad else "BIT_EXACT"), flush=True)
        with open(csv_path, "a", newline="") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(hdr)
                new_file = False
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), args.tag, args.mode, "engine", nt, r["images"], round(r["fps"], 3),
                        round(r["lat_mean_ms"], 3), round(r["lat_p50_ms"], 3), round(r["lat_p99_ms"], 3)] +
                       [round(r[k], 3) for k in STAGES] +
                       [round(dpu, 3), round(att, 3), round(glue, 3), round(lockw, 4), round(engw, 4), round(hw, 4),
                        round(r["cyc1"], 1), round(r["cyc2"], 1), round(eng_mhz, 3), round(idle, 3), round(r["active_W"], 3),
                        round(r["peak_W"], 3), round(fpw, 3), r["power_samples"], round(r["ndet"] / max(r["images"], 1), 2),
                        args.conf] + ver +
                       [segs[0].fp, segs[0].md5, segs[1].md5, segs[2].md5, bit_md5, args.segA, node_name, args.in_round,
                        round(fclk0, 3), bs.GLUE, cv2.getNumThreads(), args.overlap, args.zero_copy, args.eng_wait,
                        int(not args.no_preload), args.buf_cacheable])
        if keep:
            dets = sorted(r["dets"], key=lambda d: d[0])
            jp = os.path.join(args.out_dir, "dets_%s_map.json" % args.tag)
            if os.path.exists(jp) or os.path.exists(jp + ".gz"):       # results are never overwritten
                jp = os.path.join(args.out_dir, "dets_%s_map_%s.json" % (args.tag, time.strftime("%Y%m%d_%H%M%S")))
            nrows = 0
            with open(jp, "w") as f:                     # the same rows as bench_board.py, written image by image
                f.write("[")
                sep = ""
                for iid, boxes, sc, cl in dets:
                    rows = yc.to_coco(iid, boxes, sc, cl)
                    if rows:
                        f.write(sep + json.dumps(rows)[1:-1])
                        sep = ", "
                        nrows += len(rows)
                f.write("]")
            with open(jp + ".ids.json", "w") as f:
                json.dump(sorted(d[0] for d in dets), f)
            with open(jp + ".bench.json", "w") as f:     # the conditions this JSON was produced under
                json.dump({"tag": args.tag, "family": "y26", "mode": "map", "attention": "y26_attn engine in fabric",
                           "conf": args.conf, "max_det": args.max_det, "imgsz": model.size, "images": len(dets),
                           "rows": nrows, "segA": args.segA, "md5_A": segs[0].md5, "md5_B": segs[1].md5, "md5_C": segs[2].md5,
                           "fingerprint": segs[0].fp, "bit": args.bit, "bit_md5": bit_md5, "in_fix_point": model.in_fp,
                           "in_round": model.in_round, "lb_center": int(model.center), "rgb": int(model.rgb),
                           "pad": model.pad, "fclk0_mhz": fclk0, "eng_mhz": eng_mhz, "engine_eb": eng.eb,
                           "engine_blocks": [{k: b[k] for k in ("n", "nh", "fq", "fo", "fv", "kmul", "ksh", "osh", "vsh")}
                                             for b in pipes[0].blk],
                           "zero_copy": args.zero_copy, "buf_cacheable": args.buf_cacheable, "overlap": args.overlap,
                           "verify_every": args.verify_every, "verify": dict(zip(
                               ("engine_runs_checked", "bytes", "o_diff", "v_diff", "chk_bad"), ver)),
                           "engine_runs_total": eng.runs, "threads": nt, "fps": r["fps"],
                           "date": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)
            print("DETS_WRITTEN %d rows %d images -> %s" % (nrows, len(dets), jp), flush=True)
        stage("run_done threads=%d fps=%.2f" % (nt, r["fps"]))
        time.sleep(2.0)
    st, err = eng.rd("STATUS"), eng.rd("ERR")
    print("ENGINE_END runs %d STATUS 0x%x ERR 0x%x" % (eng.runs, st, err), flush=True)
    print("CSV_WRITTEN", csv_path, flush=True)
    stage("BENCH_DONE rc=%d" % rc)
    print("BENCH_DONE", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
