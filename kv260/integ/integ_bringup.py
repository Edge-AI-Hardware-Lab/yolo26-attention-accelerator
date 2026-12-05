#!/usr/bin/env python3
# integ_bringup.py -- Board bring-up of a combined overlay: DPU output against the stock overlay, engine golden cases, concurrent DPU and engine stress, and restore of the stock overlay.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
Run as root through harness/run_py.sh, from /home/ubuntu/yolo26_amd:
  run_py.sh integ/integ_bringup.py dpu  --bit <stock dpu.bit> --xmodel <xmodel> --save integ/out/dpu_ref_stock.npz
  run_py.sh integ/integ_bringup.py full --bit integ/overlay/<v>/dpu.bit --xmodel <xmodel> --ref integ/out/dpu_ref_stock.npz --vectors <dirs> --eng-mhz <MHz> --tag <v>
  run_py.sh integ/integ_bringup.py restore
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np

sys.path.insert(0, "/usr/lib/python3.10/site-packages")
sys.path.insert(0, "/home/ubuntu/DPU-PYNQ/build/lib")

STOCK_BIT = "/home/ubuntu/DPU-PYNQ/build/lib/pynq_dpu/dpu.bit"
ENG_BASE = 0xB0000000
R = dict(CTRL=0x00, STATUS=0x04, ID=0x08, VERSION=0x0C, SCRATCH=0x10, IN_ADDR=0x14, OUT_O=0x18,
         OUT_V=0x1C, N_TOK=0x20, N_HEADS=0x24, KMUL=0x28, KSH=0x2C, OSH=0x30, VSH=0x34, CYCLES=0x38,
         ERR=0x3C, BUILD=0x40, CHK=0x44, BUILD2=0x48, IRQ_STAT=0x4C, DBG=0x50)
ID_VAL = 0x59323641
MAGIC = 0x59323643
GUARD = 4096
IN_MAX = 512 * 8 * 128
OUT_MAX = 512 * 8 * 64
DDR_LOW_END = 0x80000000          # the engine's master maps HP2_DDR_LOW only (32-bit addresses)

A = None
SUMMARY = {"stages": [], "fail": []}


def stage(s):
    os.makedirs(os.path.dirname(A.marker), exist_ok=True)
    with open(A.marker, "a") as f:
        f.write("%s %s %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), A.tag, s))
        f.flush()
        os.fsync(f.fileno())
    os.sync()
    SUMMARY["stages"].append(s)
    print("STAGE", s, flush=True)


def fail(msg):
    SUMMARY["fail"].append(msg)
    print("FAIL", msg, flush=True)
    stage("FAIL " + msg)
    write_summary()
    sys.exit(1)


def write_summary():
    if A is not None and getattr(A, "summary", ""):
        with open(A.summary, "w") as f:
            json.dump(SUMMARY, f, indent=1, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())


# ----------------------------------------------------------------------------- overlay, clock
def load_overlay(bit, fclk0):
    import pynq
    from pynq_dpu import DpuOverlay
    for ext in (".bit", ".hwh", ".xclbin"):
        p = os.path.splitext(bit)[0] + ext
        if not os.path.isfile(p):
            fail("missing %s" % p)
    stage("overlay_load %s" % bit)
    ov = DpuOverlay(bit)
    before = float(pynq.Clocks.fclk0_mhz)
    stage("overlay_loaded fclk0=%.3f" % before)
    if fclk0 > 0 and abs(before - fclk0) > 0.01:
        stage("clock_set_begin %.3f" % fclk0)            # before any runner or engine access exists
        pynq.Clocks.fclk0_mhz = float(fclk0)
        time.sleep(1.5)                                  # MMCM relock + reset release
    after = float(pynq.Clocks.fclk0_mhz)
    stage("clock fclk0 %.3f -> %.3f MHz" % (before, after))
    SUMMARY["fclk0_before_mhz"] = before
    SUMMARY["fclk0_mhz"] = after
    if fclk0 > 0 and abs(after - fclk0) > 0.5:
        fail("fclk0 reads %.3f MHz, wanted %.3f" % (after, fclk0))
    os.environ["XLNX_VART_FIRMWARE"] = os.path.splitext(bit)[0] + ".xclbin"
    return ov


# ----------------------------------------------------------------------------- DPU
def dpu_hw_fingerprint():
    """Fingerprint read from the DPU in the PL by xdputil (the tool AMD ships for it)."""
    try:
        r = subprocess.run(["xdputil", "query"], capture_output=True, text=True, timeout=120)
        txt = r.stdout
        s = txt[txt.index("{"):]
        j = json.loads(s)
        k = j.get("kernels", [{}])[0]
        info = {"fingerprint": k.get("fingerprint"), "arch": k.get("DPU Arch"), "name": k.get("name"),
                "cu_addr": k.get("cu_addr"), "freq_mhz": k.get("DPU Frequency (MHz)")}
        print("XDPUTIL", json.dumps(info), flush=True)
        return info
    except Exception as e:                                  # reported, never fatal by itself
        print("XDPUTIL_ERROR", repr(e), flush=True)
        return {"error": repr(e)}


class Dpu:
    def __init__(self, xmodel):
        import xir
        import vart
        self.graph = xir.Graph.deserialize(xmodel)
        subs = [s for s in self.graph.get_root_subgraph().toposort_child_subgraph()
                if s.has_attr("device") and s.get_attr("device").upper() == "DPU"]
        if len(subs) != 1:
            fail("%s has %d DPU subgraphs, need 1" % (xmodel, len(subs)))
        self.sg = subs[0]
        self.fp = hex(self.sg.get_attr("dpu_fingerprint")) if self.sg.has_attr("dpu_fingerprint") else "none"
        self.vart = vart
        self.r = vart.Runner.create_runner(self.sg, "run")
        self.it = self.r.get_input_tensors()
        self.ot = self.r.get_output_tensors()
        self.ishape = [tuple(t.dims) for t in self.it]
        self.oshape = [tuple(t.dims) for t in self.ot]
        self.onames = [t.name for t in self.ot]

    def new_runner(self):
        return self.vart.Runner.create_runner(self.sg, "run")

    def run(self, x, runner=None):
        r = runner or self.r
        out = [np.zeros(s, np.int8) for s in self.oshape]
        r.wait(r.execute_async([x], out))
        return out

    def make_inputs(self):
        """Three deterministic inputs: uniform random, Gaussian, one real image."""
        sh = self.ishape[0]
        rng = np.random.RandomState(26)
        xs = [rng.randint(-128, 128, size=sh).astype(np.int8),
              np.clip(np.round(rng.normal(0.0, 30.0, size=sh)), -128, 127).astype(np.int8)]
        try:
            import cv2
            fn = sorted(glob.glob("coco/val2017/*.jpg"))[0]
            img = cv2.cvtColor(cv2.imread(fn), cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (sh[2], sh[1]), interpolation=cv2.INTER_LINEAR)
            fp = self.it[0].get_attr("fix_point")
            xs.append(np.clip(np.floor(img.astype(np.float64) / 255.0 * 2.0 ** fp + 0.5), -128, 127)
                      .astype(np.int8).reshape(sh))
            print("DPU_INPUT real image", fn, "fix_point", fp, flush=True)
        except Exception as e:
            print("DPU_INPUT no real image (%r): third input is a second random tensor" % (e,), flush=True)
            xs.append(rng.randint(-128, 128, size=sh).astype(np.int8))
        return xs


def dpu_outputs(dpu, xs, reps):
    """Every input `reps` times; all repetitions must agree with the first (determinism)."""
    res, ms = [], []
    for i, x in enumerate(xs):
        first = None
        for k in range(reps):
            t0 = time.perf_counter()
            o = dpu.run(x)
            ms.append(1e3 * (time.perf_counter() - t0))
            if first is None:
                first = o
            elif any(not np.array_equal(a, b) for a, b in zip(first, o)):
                fail("DPU output of input %d changed between repetitions" % i)
        res.append(first)
    return res, float(np.median(ms))


def compare_ref(ref, xs_n, outs, what):
    bad = tot = 0
    for i in range(xs_n):
        for j, o in enumerate(outs[i]):
            r = ref["out_%d_%d" % (i, j)]
            if r.shape != o.shape:
                fail("%s: output %d of input %d has shape %s, reference %s" % (what, j, i, o.shape, r.shape))
            d = int(np.count_nonzero(r != o))
            bad += d
            tot += o.size
            print("DPU_COMPARE %s input %d output %d shape %s differing_values %d of %d nonzero_ref %d" %
                  (what, i, j, o.shape, d, o.size, int(np.count_nonzero(r))), flush=True)
    return bad, tot


# ----------------------------------------------------------------------------- engine
def load_case(d):
    cfg = [int(t, 16) for t in open(os.path.join(d, "cfg.hex")).read().split()]
    if cfg[0] != MAGIC:
        fail("bad cfg.hex in %s" % d)

    def rd(fn):
        b = b"".join(bytes.fromhex(l)[::-1] for l in open(os.path.join(d, fn)).read().split())
        return np.frombuffer(b, dtype=np.uint8)
    c = dict(dir=d, name=os.path.basename(os.path.dirname(d)) + "/" + os.path.basename(d), n=cfg[1], nh=cfg[2],
             kmul=cfg[3], ksh=cfg[4], osh=cfg[5], vsh=cfg[6], eb=cfg[7], chk=cfg[8],
             x=rd("in.hex"), o=rd("exp_o.hex"), v=rd("exp_v.hex"))
    try:
        c["label"] = open(os.path.join(d, "note.txt")).readline().strip()
    except OSError:
        c["label"] = ""
    if c["x"].size != c["n"] * c["nh"] * 128 or c["o"].size != c["n"] * c["nh"] * 64 or c["v"].size != c["o"].size:
        fail("size mismatch in %s" % d)
    return c


class Engine:
    def __init__(self, eng_mhz):
        from pynq import MMIO, allocate
        self.m = MMIO(ENG_BASE, 0x1000)
        self.mhz = eng_mhz
        self.bin = allocate(shape=(IN_MAX,), dtype=np.uint8)
        self.bo = allocate(shape=(OUT_MAX + 2 * GUARD,), dtype=np.uint8)
        self.bv = allocate(shape=(OUT_MAX + 2 * GUARD,), dtype=np.uint8)
        for nm, b in (("in", self.bin), ("o", self.bo), ("v", self.bv)):
            pa = int(b.device_address)
            print("ENGINE_BUFFER %s phys 0x%09x bytes %d" % (nm, pa, b.nbytes), flush=True)
            if pa % 4096 or pa + b.nbytes > DDR_LOW_END:
                fail("buffer %s at 0x%x is not page-aligned below 2 GB" % (nm, pa))
        self.lock = threading.Lock()

    def rd(self, name):
        return int(self.m.read(R[name])) & 0xFFFFFFFF

    def wr(self, name, v):
        self.m.write(R[name], int(v) & 0xFFFFFFFF)

    def idle_check(self, where):
        st = self.rd("STATUS")
        if st & 0x09:                      # BUSY or RIP
            fail("engine not idle at %s: STATUS 0x%x" % (where, st))
        return st

    def configure(self, c, check=True):
        cfg = dict(IN_ADDR=int(self.bin.device_address), OUT_O=int(self.bo.device_address) + GUARD,
                   OUT_V=int(self.bv.device_address) + GUARD, N_TOK=c["n"], N_HEADS=c["nh"], KMUL=c["kmul"],
                   KSH=c["ksh"], OSH=c["osh"], VSH=c["vsh"])
        for k, v in cfg.items():
            self.wr(k, v)
        if check:
            for k, v in cfg.items():
                g = self.rd(k)
                if g != v:
                    fail("register %s reads 0x%x after writing 0x%x" % (k, g, v))

    def fire(self, timeout_s=3.0):
        """START and poll STATUS until DONE. Returns (wall ms, cycles, err, chk, status)."""
        t0 = time.perf_counter()
        self.wr("CTRL", 1)
        while True:
            st = self.rd("STATUS")
            t1 = time.perf_counter()
            if st & 0x2:
                break
            if t1 - t0 > timeout_s:
                stage("ENGINE_TIMEOUT STATUS 0x%x DBG 0x%x ERR 0x%x (no reset issued)" %
                      (st, self.rd("DBG"), self.rd("ERR")))
                fail("engine run did not finish in %.1f s" % timeout_s)
        return 1e3 * (t1 - t0), self.rd("CYCLES"), self.rd("ERR"), self.rd("CHK"), st

    def load(self, c, sentinels=True):
        self.bin[:c["x"].size] = c["x"]
        self.bin.sync_to_device()
        if sentinels:
            self.bo[:] = 0xA5
            self.bv[:] = 0x5A
            self.bo.sync_to_device()
            self.bv.sync_to_device()

    def check(self, c, err, chk, guards=True):
        """Compare the two output tensors, the checksum and the guard pages. Returns a list of problems."""
        nb = c["o"].size
        self.bo.sync_from_device()
        self.bv.sync_from_device()
        p = []
        do = int(np.count_nonzero(np.asarray(self.bo[GUARD:GUARD + nb]) != c["o"]))
        dv = int(np.count_nonzero(np.asarray(self.bv[GUARD:GUARD + nb]) != c["v"]))
        if do:
            p.append("o: %d of %d bytes differ" % (do, nb))
        if dv:
            p.append("v: %d of %d bytes differ" % (dv, nb))
        if chk != c["chk"]:
            p.append("CHK 0x%08x, golden 0x%08x" % (chk, c["chk"]))
        if err:
            p.append("ERR 0x%x" % err)
        if guards:
            for nm, b, val in (("o", self.bo, 0xA5), ("v", self.bv, 0x5A)):
                a = np.asarray(b)
                g = int(np.count_nonzero(a[:GUARD] != val)) + int(np.count_nonzero(a[GUARD + nb:] != val))
                if g:
                    p.append("%s buffer: %d bytes outside the tensor were overwritten" % (nm, g))
        return p

    def run_case(self, c, guards=True):
        with self.lock:
            self.idle_check(c["name"])
            self.load(c, sentinels=guards)
            self.configure(c)
            ms, cyc, err, chk, st = self.fire()
            return ms, cyc, self.check(c, err, chk, guards), st


def ps_port_widths():
    """PS register read-back of the two ports the engine uses (reads only)."""
    from pynq import MMIO
    hp2 = MMIO(0xFD3A0000, 0x1000)          # AFIFM4 = S_AXI_HP2_FPD
    rdctrl, wrctrl = int(hp2.read(0x000)), int(hp2.read(0x014))
    slcr = MMIO(0xFD615000, 0x1000)         # FPD_SLCR.afi_fs
    afi_fs = int(slcr.read(0x000))
    w = {0: 128, 1: 64, 2: 32}
    m = {0: 32, 1: 64, 2: 128}
    info = dict(hp2_rdctrl=rdctrl, hp2_wrctrl=wrctrl, afi_fs=afi_fs,
                hp2_read_width=w.get(rdctrl & 3), hp2_write_width=w.get(wrctrl & 3),
                hpm0_width=m.get((afi_fs >> 8) & 3), hpm1_width=m.get((afi_fs >> 10) & 3))
    print("PS_PORTS", json.dumps(info), flush=True)
    return info


def engine_block(eng, dpu, ref_x, ref_o):
    # ---- reads first (a read cannot leave a write response open)
    stage("engine_read_id")
    idv = eng.rd("ID")
    ver, build, build2, st, err = eng.rd("VERSION"), eng.rd("BUILD"), eng.rd("BUILD2"), eng.rd("STATUS"), eng.rd("ERR")
    SUMMARY["engine_regs"] = dict(ID="0x%08x" % idv, VERSION="0x%08x" % ver, BUILD="0x%08x" % build,
                                  BUILD2="0x%08x" % build2, STATUS="0x%x" % st, ERR="0x%x" % err)
    stage("engine_regs ID 0x%08x VERSION 0x%08x BUILD 0x%08x BUILD2 0x%08x STATUS 0x%x ERR 0x%x" %
          (idv, ver, build, build2, st, err))
    if idv != ID_VAL:
        fail("engine ID reads 0x%08x, expected 0x%08x" % (idv, ID_VAL))
    if st != 0x10 or err != 0:
        fail("engine not idle and clean after load: STATUS 0x%x ERR 0x%x" % (st, err))
    # ---- first write on silicon: SCRATCH
    stage("engine_scratch_write_begin")
    for v in (0xA5A55A5A, 0x00000000, 0xFFFFFFFF, 0x12345678):
        eng.wr("SCRATCH", v)
        g = eng.rd("SCRATCH")
        if g != v:
            fail("SCRATCH reads 0x%08x after writing 0x%08x" % (g, v))
    stage("engine_scratch_ok")
    # ---- bad configuration: N = 0 must end at once with ERR[0], no bus traffic
    stage("engine_badcfg_begin")
    eng.configure(dict(n=0, nh=2, kmul=33428, ksh=17, osh=0, vsh=0), check=True)
    ms, cyc, err, chk, st = eng.fire()
    stage("engine_badcfg STATUS 0x%x ERR 0x%x cycles %d" % (st, err, cyc))
    if not (err & 1) or not (st & 0x4):
        fail("N = 0 did not raise ERR[0]")
    # ---- golden vectors
    cases = []
    for root in A.vectors:
        for d in sorted(glob.glob(os.path.join(root, "c[0-9][0-9][0-9]"))):
            cases.append(load_case(d))
    if A.limit > 0:
        cases = cases[:A.limit]
    stage("engine_golden_begin %d cases" % len(cases))
    rows, nbad, nbytes = [], 0, 0
    for c in cases:
        ms, cyc, prob, st = eng.run_case(c)
        nbytes += 2 * c["o"].size
        ok = not prob
        nbad += 0 if ok else 1
        rows.append(dict(case=c["name"], label=c["label"], n=c["n"], heads=c["nh"], cycles=cyc,
                         ms_cycles=cyc / (eng.mhz * 1e3), ms_wall=ms, ok=ok, problems=prob))
        print("ENGINE_CASE %-16s %-28s N=%3d NH=%d cycles=%7d  %.4f ms at %.1f MHz  wall %.3f ms  %s %s" %
              (c["name"], c["label"], c["n"], c["nh"], cyc, cyc / (eng.mhz * 1e3), eng.mhz, ms,
               "BIT_EXACT+CHK" if ok else "MISMATCH", "; ".join(prob)), flush=True)
    SUMMARY["engine_cases"] = rows
    SUMMARY["engine_golden"] = dict(cases=len(cases), failed=nbad, output_bytes_compared=nbytes)
    stage("engine_golden_done cases %d failed %d bytes %d" % (len(cases), nbad, nbytes))
    if nbad:
        fail("%d of %d golden cases differ" % (nbad, len(cases)))
    # ---- timing of the real n / s / m tensors (N = 400), DPU idle
    stage("engine_timing_begin")
    timing = {}
    for key, pat in (("n", "r_n_"), ("s", "r_s_"), ("m", "r_m_")):
        sel = [c for c in cases if c["label"].startswith(pat)]
        if not sel:
            continue
        cyc_l, ms_l = [], []
        for c in sel:
            for _ in range(A.reps):
                ms, cyc, prob, st = eng.run_case(c, guards=False)
                if prob:
                    fail("timing repetition of %s differs: %s" % (c["name"], "; ".join(prob)))
                cyc_l.append(cyc)
                ms_l.append(ms)
        cy = np.array(cyc_l, dtype=np.float64)
        wl = np.array(ms_l)
        timing[key] = dict(tensors=len(sel), runs=len(cyc_l), heads=sel[0]["nh"], n=sel[0]["n"],
                           cycles_min=int(cy.min()), cycles_median=float(np.median(cy)), cycles_max=int(cy.max()),
                           ms_block_median=float(np.median(cy)) / (eng.mhz * 1e3),
                           ms_block_max=float(cy.max()) / (eng.mhz * 1e3),
                           wall_ms_min=float(wl.min()), wall_ms_median=float(np.median(wl)), wall_ms_max=float(wl.max()),
                           mhz_from_wall_min=float(np.median(cy)) / (float(wl.min()) * 1e3))
        print("ENGINE_TIMING", key, json.dumps(timing[key]), flush=True)
    SUMMARY["engine_timing_dpu_idle"] = timing
    # ---- both at once: DPU inferences in a thread while the engine runs golden cases
    if dpu is not None and A.concurrent_s > 0:
        stage("concurrent_begin %.0f s" % A.concurrent_s)
        sel = [c for c in cases if c["label"].startswith(("r_n_", "r_s_"))] or cases[-2:]
        stop = threading.Event()
        box = dict(dpu_runs=0, dpu_bad=0, err=None)

        def worker():
            try:
                r = dpu.new_runner()
                while not stop.is_set():
                    o = dpu.run(ref_x[0], r)
                    box["dpu_runs"] += 1
                    if any(not np.array_equal(a, b) for a, b in zip(o, ref_o[0])):
                        box["dpu_bad"] += 1
            except Exception as e:
                box["err"] = repr(e)
        th = threading.Thread(target=worker)
        th.start()
        t_end = time.time() + A.concurrent_s
        runs = bad = 0
        cyc_c = {}
        while time.time() < t_end and box["err"] is None:
            for c in sel:
                ms, cyc, prob, st = eng.run_case(c, guards=False)
                runs += 1
                cyc_c.setdefault(c["nh"], []).append(cyc)
                if prob:
                    bad += 1
                    print("CONCURRENT_MISMATCH", c["name"], "; ".join(prob), flush=True)
        stop.set()
        th.join()
        conc = dict(seconds=A.concurrent_s, engine_runs=runs, engine_bad=bad, dpu_runs=box["dpu_runs"],
                    dpu_bad=box["dpu_bad"], dpu_error=box["err"],
                    cycles={str(k): dict(min=int(min(v)), median=float(np.median(v)), max=int(max(v)),
                                         ms_block_median=float(np.median(v)) / (eng.mhz * 1e3))
                            for k, v in cyc_c.items()})
        SUMMARY["concurrent"] = conc
        stage("concurrent_done " + json.dumps(conc))
        if bad or box["dpu_bad"] or box["err"] or box["dpu_runs"] == 0:
            fail("concurrent run: engine_bad %d dpu_bad %d dpu_runs %d err %s" % (bad, box["dpu_bad"], box["dpu_runs"], box["err"]))
    st = eng.idle_check("end")
    stage("engine_end STATUS 0x%x ERR 0x%x" % (st, eng.rd("ERR")))


# ----------------------------------------------------------------------------- modes
def mode_dpu():
    load_overlay(A.bit, A.fclk0_mhz)
    stage("dpu_fingerprint")
    hw = dpu_hw_fingerprint()
    dpu = Dpu(A.xmodel)
    stage("dpu_runner xmodel_fp %s hw_fp %s in %s out %s" % (dpu.fp, hw.get("fingerprint"), dpu.ishape, dpu.oshape))
    xs = [np.load(A.inputs)["in_%d" % i] for i in range(3)] if A.inputs else dpu.make_inputs()
    stage("dpu_execute_begin")
    outs, ms = dpu_outputs(dpu, xs, A.dpu_reps)
    stage("dpu_execute_done median %.3f ms" % ms)
    d = {"in_%d" % i: x for i, x in enumerate(xs)}
    for i, o in enumerate(outs):
        for j, a in enumerate(o):
            d["out_%d_%d" % (i, j)] = a
    os.makedirs(os.path.dirname(A.save), exist_ok=True)
    np.savez(A.save, **d)
    SUMMARY.update(dict(mode="dpu", bit=A.bit, xmodel=A.xmodel, xmodel_fingerprint=dpu.fp, hw=hw,
                        dpu_ms_median=ms, outputs=[list(s) for s in dpu.oshape], saved=A.save))
    stage("DPU_REF_SAVED %s" % A.save)


def mode_full():
    load_overlay(A.bit, A.fclk0_mhz)
    eng_mhz = A.eng_mhz * SUMMARY["fclk0_mhz"] / 100.0
    SUMMARY.update(dict(mode="full", bit=A.bit, xmodel=A.xmodel, engine_mhz=eng_mhz))
    # ---- DPU first: the part of the design that is known to work with this flow
    stage("dpu_fingerprint")
    hw = dpu_hw_fingerprint()
    dpu = Dpu(A.xmodel)
    SUMMARY.update(dict(hw=hw, xmodel_fingerprint=dpu.fp))
    stage("dpu_runner xmodel_fp %s hw_fp %s" % (dpu.fp, hw.get("fingerprint")))
    if hw.get("fingerprint") and int(hw["fingerprint"], 16) != int(dpu.fp, 16):
        fail("DPU fingerprint %s differs from the xmodel's %s" % (hw["fingerprint"], dpu.fp))
    ref = np.load(A.ref)
    xs = [ref["in_%d" % i] for i in range(3)]
    stage("dpu_execute_begin")
    outs, ms = dpu_outputs(dpu, xs, A.dpu_reps)
    bad, tot = compare_ref(ref, 3, outs, "before_engine")
    SUMMARY["dpu_vs_stock_before_engine"] = dict(differing=bad, values=tot, ms_median=ms)
    stage("dpu_execute_done differing %d of %d median %.3f ms" % (bad, tot, ms))
    if bad:
        fail("DPU output differs from the stock overlay's (%d of %d values)" % (bad, tot))
    # ---- PS ports of the engine, then the engine
    stage("ps_ports_read")
    pp = ps_port_widths()
    SUMMARY["ps_ports"] = pp
    if pp["hp2_read_width"] != 128 or pp["hp2_write_width"] != 128 or pp["hpm1_width"] != 128:
        fail("PS port widths are not the design's (HP2 128/128, HPM1 128): %s" % json.dumps(pp))
    eng = Engine(eng_mhz)
    engine_block(eng, dpu, xs, outs)
    # ---- DPU again after the engine ran
    stage("dpu_execute_again")
    outs2, ms2 = dpu_outputs(dpu, xs, A.dpu_reps)
    bad, tot = compare_ref(ref, 3, outs2, "after_engine")
    SUMMARY["dpu_vs_stock_after_engine"] = dict(differing=bad, values=tot, ms_median=ms2)
    if bad:
        fail("DPU output differs from the stock overlay's after the engine ran (%d of %d)" % (bad, tot))
    stage("BRINGUP_PASS")


def mode_restore():
    load_overlay(STOCK_BIT, 0.0)
    stage("RESTORED stock overlay (fclk0 left as PYNQ sets it)")


def main():
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["dpu", "full", "restore"])
    ap.add_argument("--bit", default=STOCK_BIT)
    ap.add_argument("--xmodel", default="xm/y26a_v2_split.xmodel")
    ap.add_argument("--fclk0_mhz", type=float, default=100.0)
    ap.add_argument("--eng-mhz", dest="eng_mhz", type=float, default=200.0, help="engine clock at fclk0 = 100 MHz")
    ap.add_argument("--save", default="integ/out/dpu_ref_stock.npz")
    ap.add_argument("--inputs", default="")
    ap.add_argument("--ref", default="integ/out/dpu_ref_stock.npz")
    ap.add_argument("--vectors", nargs="*", default=["integ/vectors/eb10", "integ/vectors/kw_eb10"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--reps", type=int, default=25)
    ap.add_argument("--dpu_reps", type=int, default=3)
    ap.add_argument("--concurrent_s", type=float, default=20.0)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--marker", default="integ/out/stage.txt")
    ap.add_argument("--summary", default="")
    A = ap.parse_args()
    if not A.summary:
        A.summary = "integ/out/summary_%s_%s.json" % (A.mode, A.tag)
    stage("start mode=%s bit=%s" % (A.mode, A.bit))
    {"dpu": mode_dpu, "full": mode_full, "restore": mode_restore}[A.mode]()
    write_summary()
    print("SUMMARY_WRITTEN", A.summary, flush=True)


if __name__ == "__main__":
    main()
