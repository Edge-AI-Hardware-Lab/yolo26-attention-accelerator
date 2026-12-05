#!/usr/bin/env python3
# bench_board.py -- KV260 end-to-end benchmark on real COCO val2017 images for our YOLO26 xmodels and the AMD Model Zoo detectors (timing per stage, board power, detections JSON).
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
Run on the Kria as root in the PYNQ venv:
  python3 bench_board.py --xmodel ... --images /home/ubuntu/coco/val2017 --mode fps|map|dpu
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

import cv2  # noqa: E402


# ----------------------------------------------------------------------------- power
def find_power_node():
    """The SAME node choice as accel_measure_p2.py (power_W): the first of hwmon2, hwmon1,
    hwmon0, hwmon3 that has power1_input (microwatts). On the K26 SOM that is the INA260
    `ina260_u14`, the SOM input rail, and it is the node behind every reported W figure.
    Returns (path, sensor name). The name goes to the log and to the CSV; main() flags a
    name without "ina260", because the number would then be another rail."""
    for n in (2, 1, 0, 3):
        d = "/sys/class/hwmon/hwmon%d" % n
        p = d + "/power1_input"
        if os.path.exists(p):
            try:
                name = open(d + "/name").read().strip()
            except Exception:
                name = "?"
            return p, name
    return "", ""


class PowerSampler(threading.Thread):
    def __init__(self, node, period=0.02):
        super().__init__(daemon=True)
        self.node, self.period, self.vals, self._halt = node, period, [], threading.Event()

    def run(self):
        while not self._halt.is_set():
            try:
                self.vals.append(int(open(self.node).read()) / 1e6)
            except Exception:
                pass
            time.sleep(self.period)

    def stop(self):
        self._halt.set()
        self.join()
        v = np.asarray(self.vals) if self.vals else np.asarray([np.nan])
        return float(np.mean(v)), float(np.max(v)), int(v.size)


def idle_power(node, secs=2.0):
    if not node:
        return float("nan")
    s = PowerSampler(node)
    s.start()
    time.sleep(secs)
    return s.stop()[0]


# ----------------------------------------------------------------------------- prototxt
def parse_prototxt(path):
    """Minimal reader for a Vitis AI Library model prototxt (repeated `key: value` lines)."""
    txt = open(path).read()
    def nums(key):
        return [float(x) for x in re.findall(r"\b%s\s*:\s*([-+0-9.eE]+)" % key, txt)]
    d = {"mean": nums("mean"), "scale": nums("scale"), "biases": nums("biases"),
         "conf_threshold": nums("conf_threshold"), "nms_threshold": nums("nms_threshold"),
         "num_classes": nums("num_classes"), "anchorCnt": nums("anchorCnt"), "stride": nums("stride"),
         "layer_name": re.findall(r"layer_name\s*:\s*\"([^\"]+)\"", txt),
         "model_type": re.findall(r"model_type\s*:\s*(\w+)", txt)}
    return d


def anchors_for_tensors(p, onames, oshs):
    """Anchor groups in the order y26_common.decode_yolov5 expects (largest map first), built
    the way AMD's library builds it (xnnpp ofa_yolo.cpp / yolov3.cpp): the output tensors are
    sorted by the prototxt `layer_name` list (substring match on the tensor name), walked from
    the LAST to the first, and the j-th tensor of that walk takes the j-th `biases` group.
    Returns (anchors or None, text for the log). None = no biases in the prototxt.
    If the layer names cannot be matched one to one, the groups are used in file order for
    maps of decreasing size (the usual prototxt layout) and the log line says so."""
    b = p["biases"]
    if not b:
        return None, "no biases in the prototxt: built-in yolov5 anchors"
    na = int(p["anchorCnt"][0]) if p["anchorCnt"] else 3
    groups = [b[i:i + 2 * na] for i in range(0, len(b), 2 * na)]
    n = len(onames)
    if len(groups) != n:
        raise SystemExit("prototxt has %d anchor groups but the xmodel has %d outputs" % (len(groups), n))
    order_h = sorted(range(n), key=lambda i: -oshs[i][1])            # tensor indices, largest map first
    fallback = list(groups)
    names = p["layer_name"]
    hit = []
    for ln in names:
        m = [i for i in range(n) if ln in onames[i]]
        hit.append(m[0] if len(m) >= 1 else -1)
    if len(names) != n or -1 in hit or len(set(hit)) != n:
        return fallback, "layer_name not matched (%s vs %s): biases in file order, largest map first" % (names, onames)
    walk = hit[::-1]                                                 # AMD: i = out_num-1 .. 0, j = 0 ..
    by_tensor = {ti: groups[j] for j, ti in enumerate(walk)}
    anchors = [by_tensor[ti] for ti in order_h]
    note = "anchors by layer_name"
    if anchors != fallback:
        note += " (DIFFERENT from file order: check the first decoded boxes)"
    return anchors, note


# ----------------------------------------------------------------------------- DPU
def set_pl_clock(want_mhz):
    """PL clock 0 feeds the clk_wiz of the DPU-PYNQ overlay, which multiplies it by 3 (DPU aclk)
    and by 6 (DSP clock); the design value is 100 MHz -> 300 / 600 MHz. Found on the board:
    on this Kria Ubuntu image PYNQ leaves fclk0 at 66.666 MHz after loading the overlay (it writes
    the divisor 15 of the hwh, computed for a 1500 MHz IOPLL, while the boot firmware runs the
    IOPLL at 1000 MHz), so the DPU runs at 200 / 400 MHz and every model is 1.5 times slower
    than at the design clock. want_mhz > 0 sets fclk0 right after the overlay load, BEFORE any
    runner exists (the MMCM relocks and the reset is released while the DPU is idle).
    Returns the value read back (MHz), which goes to the CSV."""
    import pynq
    before = float(pynq.Clocks.fclk0_mhz)
    if want_mhz and want_mhz > 0 and abs(before - want_mhz) > 0.01:
        pynq.Clocks.fclk0_mhz = float(want_mhz)
        time.sleep(1.0)
    after = float(pynq.Clocks.fclk0_mhz)
    print("PL_CLOCK fclk0 %.3f MHz -> %.3f MHz (DPU aclk = 3 x fclk0 = %.1f MHz; design 100 -> 300)" %
          (before, after, 3 * after), flush=True)
    return after


def setup_runtime(args):
    for p in args.pypath.split(":"):
        if p and p not in sys.path:
            sys.path.insert(0, p)
    import xir
    import vart
    ov = None
    if args.bit:
        from pynq_dpu import DpuOverlay
        print("LOADING_OVERLAY", args.bit, flush=True)
        ov = DpuOverlay(args.bit)
        args.fclk0_read = set_pl_clock(getattr(args, "fclk0_mhz", 0.0))
        xcl = os.path.splitext(args.bit)[0] + ".xclbin"
        if os.path.exists(xcl):                       # VART finds the DPU through this file
            os.environ.setdefault("XLNX_VART_FIRMWARE", xcl)
    graph = xir.Graph.deserialize(args.xmodel)
    subs = [s for s in graph.get_root_subgraph().toposort_child_subgraph()
            if s.has_attr("device") and s.get_attr("device").upper() == "DPU"]
    print("DPU_SUBGRAPHS", len(subs), flush=True)
    if len(subs) != 1:
        raise SystemExit("this harness runs single-DPU-subgraph xmodels; %s has %d" % (args.xmodel, len(subs)))
    sg = subs[0]
    fp = hex(sg.get_attr("dpu_fingerprint")) if sg.has_attr("dpu_fingerprint") else "none"
    first = None
    if args.runner == "dpuoverlay":
        assert ov is not None, "--runner dpuoverlay needs --bit"
        ov.load_model(args.xmodel)
        first = ov.runner

    def new_runner(i):
        if i == 0 and first is not None:
            return first
        return vart.Runner.create_runner(sg, "run")
    return new_runner, fp, graph, ov


class Model:
    """Tensor metadata + per-family pre/post parameters, shared read-only by the workers."""

    def __init__(self, runner, args):
        it, ot = runner.get_input_tensors(), runner.get_output_tensors()
        self.ish = tuple(it[0].dims)
        self.in_fp = int(it[0].get_attr("fix_point"))
        self.size = int(self.ish[1])
        assert self.ish[1] == self.ish[2] and self.ish[3] == 3, "unexpected input shape %s" % (self.ish,)
        self.oshs = [tuple(t.dims) for t in ot]
        self.ofps = [int(t.get_attr("fix_point")) for t in ot]
        self.oscales = [2.0 ** (-f) for f in self.ofps]
        self.onames = [t.name for t in ot]
        self.family, self.conf, self.iou, self.max_det = args.family, args.conf, args.iou, args.max_det
        self.rgb, self.pad = bool(args.rgb), int(args.pad)
        self.center = bool(args.lb_center) if args.lb_center >= 0 else (args.family != "yolox")
        self.multi_label = bool(args.multi_label)
        mean, scale = (0.0, 0.0, 0.0), (1 / 255.0,) * 3
        self.anchors, self.nc = None, 80
        if args.family != "y26" and not args.prototxt:
            print("WARNING zoo model without --prototxt: mean/scale default to 0 and 1/255, anchors to the "
                  "yolov5 COCO set. A wrong value gives a wrong mAP without any error.", flush=True)
        if args.prototxt:
            p = parse_prototxt(args.prototxt)
            if len(p["mean"]) == 3:
                mean = tuple(p["mean"])
            if len(p["scale"]) == 3:
                scale = tuple(p["scale"])
            if p["num_classes"]:
                self.nc = int(p["num_classes"][0])
            note = ""
            if self.family == "yolov5":
                self.anchors, note = anchors_for_tensors(p, self.onames, self.oshs)
            if args.iou < 0 and p["nms_threshold"]:
                self.iou = p["nms_threshold"][0]
            print("PROTOTXT type=%s mean(BGR)=%s scale(BGR)=%s anchors=%s [%s] stride_in_file=%s conf_in_file=%s "
                  "nms_in_file=%s" % (p["model_type"], mean, scale, self.anchors, note, p["stride"],
                                      p["conf_threshold"], p["nms_threshold"]), flush=True)
        if self.iou < 0:
            self.iou = 0.65
        # AMD's library indexes mean/scale by the channel of the BGR image it is given
        # (image_util.cpp NormalizeInputDataRGB: value from channel c, written to position 2-c).
        # pre() converts to RGB before the lookup, so the table columns are reversed for RGB nets.
        if self.rgb:
            mean, scale = tuple(mean[::-1]), tuple(scale[::-1])
        self.in_round = args.in_round
        lut = yc.make_input_lut(self.in_fp, mean, scale, rounding=args.in_round)
        self.lut = [np.ascontiguousarray(lut[:, c]) for c in range(3)]
        # cv2.LUT does the same lookup in C with the GIL released (np.take holds the GIL, which
        # serialises the worker threads). It is used only if it reproduces np.take bit for bit.
        self.lut_cv = None
        try:
            t = np.ascontiguousarray(lut.reshape(256, 1, 3))
            probe = np.random.RandomState(0).randint(0, 256, (8, 8, 3)).astype(np.uint8)
            got = cv2.LUT(probe, t)
            ref = np.stack([lut[:, c][probe[:, :, c]] for c in range(3)], axis=2)
            if got.dtype == np.int8 and got.shape == ref.shape and np.array_equal(got, ref):
                self.lut_cv = t
        except Exception as e:
            print("CV_LUT_UNAVAILABLE %r" % (e,), flush=True)
        print("INPUT_LUT rounding=%s path=%s letterbox_center=%d rgb=%d pad=%d" %
              (args.in_round, "cv2.LUT" if self.lut_cv is not None else "numpy.take", int(self.center),
               int(self.rgb), self.pad), flush=True)
        self.late = None
        if args.late_npz:
            z = np.load(args.late_npz)
            self.late = {int(k[1:]): (z[k], z["b" + k[1:]]) for k in z.files if k.startswith("w")}
        print("INPUT %s fix_point %d" % (self.ish, self.in_fp), flush=True)
        for s, f, n in zip(self.oshs, self.ofps, self.onames):
            print("OUT %s fix_point %d %s" % (s, f, n), flush=True)

    def pre(self, img_bgr, dst):
        lb, gain, pad = yc.letterbox(img_bgr, self.size, self.pad, center=self.center)
        if self.lut_cv is not None:
            if self.rgb:
                lb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
            dst[0] = cv2.LUT(lb, self.lut_cv)
        else:
            if self.rgb:
                lb = lb[:, :, ::-1]
            for c in range(3):
                np.take(self.lut[c], lb[:, :, c], out=dst[0, :, :, c], mode="clip")
        return gain, pad

    def post(self, outs):
        if self.family == "y26":
            lv = yc.split_levels(outs, self.oscales, imgsz=self.size, nc=self.nc, late=self.late)
            return yc.decode_e2e(lv, conf=self.conf, max_det=self.max_det, nc=self.nc)
        if self.family == "yolov5":
            return yc.decode_yolov5(outs, self.oscales, imgsz=self.size, nc=self.nc, anchors=self.anchors,
                                    conf=self.conf, iou_thr=self.iou, max_det=self.max_det,
                                    multi_label=self.multi_label)
        if self.family == "yolov6":
            return yc.decode_yolov6(outs, self.oscales, imgsz=self.size, nc=self.nc, conf=self.conf,
                                    iou_thr=self.iou, max_det=self.max_det, multi_label=self.multi_label)
        return yc.decode_yolox(outs, self.oscales, imgsz=self.size, nc=self.nc, conf=self.conf,
                               iou_thr=self.iou, max_det=self.max_det, multi_label=self.multi_label)


# ----------------------------------------------------------------------------- one run
STAGES = ("read", "jpeg", "pre", "dpu", "post")


def run_config(nthreads, new_runner, model, items, blobs, args, power_node, keep_dets):
    runners = [new_runner(i) for i in range(nthreads)]
    lock = threading.Lock()
    state = {"next": 0}
    n_items = len(items)
    per_thread = [dict(t={k: 0.0 for k in STAGES}, lat=[], rows=[], ids=[], n=0, err=None) for _ in range(nthreads)]
    start_ev = threading.Event()
    ready = [threading.Event() for _ in range(nthreads)]

    def worker(ti):
        r, st = runners[ti], per_thread[ti]
        inp = [np.empty(model.ish, dtype=np.int8)]
        out = [np.empty(s, dtype=np.int8) for s in model.oshs]
        try:
            warm = cv2.imdecode(np.frombuffer(blobs[0], np.uint8), cv2.IMREAD_COLOR) if blobs is not None \
                else cv2.imread(items[0][1], cv2.IMREAD_COLOR)
            model.pre(warm, inp[0])
            for _ in range(args.warmup):
                r.wait(r.execute_async(inp, out))
            if args.warmup > 0:
                model.post(out)                          # first decode call (caches) off the clock
            ready[ti].set()
            start_ev.wait()
            while True:
                with lock:
                    i = state["next"]
                    if i >= n_items:
                        break
                    state["next"] = i + 1
                iid, path = items[i]
                t0 = time.perf_counter()
                buf = blobs[i] if blobs is not None else np.fromfile(path, dtype=np.uint8)
                t1 = time.perf_counter()
                img = cv2.imdecode(np.frombuffer(buf, np.uint8) if blobs is not None else buf, cv2.IMREAD_COLOR)
                if img is None:
                    raise RuntimeError("cannot decode %s" % path)
                t2 = time.perf_counter()
                gain, pad = model.pre(img, inp[0])
                t3 = time.perf_counter()
                r.wait(r.execute_async(inp, out))
                t4 = time.perf_counter()
                boxes, sc, cl = model.post(out)
                boxes = yc.unletterbox(boxes, gain, pad, img.shape[1], img.shape[0])
                t5 = time.perf_counter()
                for k, dt in zip(STAGES, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4)):
                    st["t"][k] += dt
                st["lat"].append(t5 - t0)
                st["n"] += 1
                if keep_dets:
                    st["rows"] += yc.to_coco(iid, boxes, sc, cl)
                    st["ids"].append(iid)
        except Exception as e:  # surfaced after join; a silent dead worker would fake a low FPS
            st["err"] = repr(e)
        finally:
            ready[ti].set()                              # never leave the main thread waiting

    ths = [threading.Thread(target=worker, args=(i,)) for i in range(nthreads)]
    for t in ths:
        t.start()
    # The clock starts only when EVERY worker has finished its warm-up runs. (A fixed sleep
    # was too short for the heavy zoo models with several threads: their warm-up then ran
    # inside the timed window and lowered their FPS.)
    for ev in ready:
        ev.wait()
    time.sleep(0.2)
    ps = PowerSampler(power_node) if power_node else None
    if ps:
        ps.start()
    w0 = time.perf_counter()
    start_ev.set()
    for t in ths:
        t.join()
    wall = time.perf_counter() - w0
    act, peak, nsamp = ps.stop() if ps else (float("nan"), float("nan"), 0)
    errs = [s["err"] for s in per_thread if s["err"]]
    if errs:
        raise RuntimeError("worker failed: %s" % errs)
    n = sum(s["n"] for s in per_thread)
    if n != n_items:
        raise RuntimeError("processed %d of %d images" % (n, n_items))
    lat = np.concatenate([np.asarray(s["lat"]) for s in per_thread]) * 1000.0
    res = {"threads": nthreads, "images": n, "wall_s": wall, "fps_e2e": n / wall,
           "lat_mean_ms": float(lat.mean()), "lat_p50_ms": float(np.percentile(lat, 50)),
           "lat_p99_ms": float(np.percentile(lat, 99)), "active_W": act, "peak_W": peak, "power_samples": nsamp}
    for k in STAGES:
        res[k + "_ms"] = 1000.0 * sum(s["t"][k] for s in per_thread) / n
    res["rows"] = [r for s in per_thread for r in s["rows"]]
    res["ids"] = [i for s in per_thread for i in s["ids"]]
    del runners
    return res


def run_dpu_only(nthreads, new_runner, model, img_bgr, secs, power_node):
    """DPU-only throughput: nthreads runners, each executing the same pre-processed real image
    for `secs` seconds. Nothing but execute_async + wait is inside the window (the condition of
    npu_bench_v2_mt.py, with a real image as input). Returns a dict shaped like run_config's."""
    runners = [new_runner(i) for i in range(nthreads)]
    counts, lats, errs = [0] * nthreads, [[] for _ in range(nthreads)], [None] * nthreads
    start_ev, stop_ev = threading.Event(), threading.Event()
    ready = [threading.Event() for _ in range(nthreads)]

    def worker(ti):
        r = runners[ti]
        inp = [np.empty(model.ish, dtype=np.int8)]
        out = [np.empty(s, dtype=np.int8) for s in model.oshs]
        try:
            model.pre(img_bgr, inp[0])
            for _ in range(5):
                r.wait(r.execute_async(inp, out))
            ready[ti].set()
            start_ev.wait()
            n = 0
            while not stop_ev.is_set():
                t0 = time.perf_counter()
                r.wait(r.execute_async(inp, out))
                lats[ti].append(time.perf_counter() - t0)
                n += 1
            counts[ti] = n
        except Exception as e:
            errs[ti] = repr(e)
        finally:
            ready[ti].set()

    ths = [threading.Thread(target=worker, args=(i,)) for i in range(nthreads)]
    for t in ths:
        t.start()
    for ev in ready:
        ev.wait()
    time.sleep(0.2)
    ps = PowerSampler(power_node) if power_node else None
    if ps:
        ps.start()
    w0 = time.perf_counter()
    start_ev.set()
    time.sleep(secs)
    stop_ev.set()
    for t in ths:
        t.join()
    wall = time.perf_counter() - w0
    act, peak, nsamp = ps.stop() if ps else (float("nan"), float("nan"), 0)
    if any(errs):
        raise RuntimeError("worker failed: %s" % [e for e in errs if e])
    n = sum(counts)
    lat = np.concatenate([np.asarray(x) for x in lats]) * 1000.0
    res = {"threads": nthreads, "images": n, "wall_s": wall, "fps_e2e": n / wall,
           "lat_mean_ms": float(lat.mean()), "lat_p50_ms": float(np.percentile(lat, 50)),
           "lat_p99_ms": float(np.percentile(lat, 99)), "active_W": act, "peak_W": peak, "power_samples": nsamp,
           "read_ms": 0.0, "jpeg_ms": 0.0, "pre_ms": 0.0, "dpu_ms": float(lat.mean()), "post_ms": 0.0,
           "rows": [], "ids": []}
    del runners
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xmodel", required=True)
    ap.add_argument("--family", choices=["y26", "yolov5", "yolox", "yolov6"], default="y26")
    ap.add_argument("--prototxt", default="", help="zoo model prototxt (mean/scale/anchors/thresholds)")
    ap.add_argument("--late_npz", default="", help="y26 late-box head weights (late_box.npz from train_qat.py)")
    ap.add_argument("--images", required=True, help="folder with COCO val2017 JPEGs")
    ap.add_argument("--ann", default="", help="optional instances_val2017.json (image order/ids); else ids from file names")
    ap.add_argument("--mode", choices=["fps", "map", "dpu"], default="fps")
    ap.add_argument("--dpu_secs", type=float, default=20.0, help="dpu mode: length of the timed window")
    ap.add_argument("--n", type=int, default=500, help="fps mode: number of images")
    ap.add_argument("--limit", type=int, default=0, help="map mode: only the first N images by id (0 = all); the ids file records them")
    ap.add_argument("--threads", default="1,2")
    ap.add_argument("--runner", choices=["dpuoverlay", "vart"], default="dpuoverlay")
    ap.add_argument("--bit", default="/home/ubuntu/DPU-PYNQ/build/lib/pynq_dpu/dpu.bit",
                    help="DPU bitstream to load ('' = PL already programmed, vart runner only)")
    ap.add_argument("--pypath", default="/usr/lib/python3.10/site-packages:/home/ubuntu/DPU-PYNQ/build/lib")
    ap.add_argument("--fclk0_mhz", type=float, default=0.0,
                    help="set PL clock 0 after the overlay load (100 = the design value of the DPU-PYNQ overlay, "
                         "DPU at 300 / 600 MHz); 0 = leave what PYNQ set (66.666 on this image: DPU at 200 / 400)")
    ap.add_argument("--conf", type=float, default=-1.0, help="default 0.25 (fps) / 0.001 (map)")
    ap.add_argument("--iou", type=float, default=-1.0, help="NMS IoU for zoo models (default: prototxt, else 0.65)")
    ap.add_argument("--max_det", type=int, default=300)
    ap.add_argument("--rgb", type=int, default=1, help="1: network takes RGB (YOLO26, yolov5, OFA); 0: BGR (YOLOX)")
    ap.add_argument("--pad", type=int, default=114)
    ap.add_argument("--lb_center", type=int, default=-1,
                    help="letterbox placement: 1 centred, 0 top-left (default: 0 for yolox, 1 otherwise)")
    ap.add_argument("--in_round", choices=["half_up", "trunc"], default="half_up",
                    help="input quantization rounding: half_up = the quantizer's rule (default, every family); "
                         "trunc = AMD Vitis AI Library default, to reproduce AMD's own pipeline")
    ap.add_argument("--multi_label", type=int, default=1,
                    help="zoo decode: 1 = every class above conf per box (yolov5 val rule), 0 = best class only")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--no_preload", action="store_true", help="read each JPEG from the SD card inside the timed loop")
    ap.add_argument("--save_dets", action="store_true", help="fps mode: also write the detections JSON")
    ap.add_argument("--out_dir", default="./bench_out")
    ap.add_argument("--tag", default="", help="label for file names and the CSV (default: xmodel stem)")
    args = ap.parse_args()
    if args.conf < 0:
        args.conf = 0.25 if args.mode == "fps" else 0.001
    tag = args.tag or os.path.splitext(os.path.basename(args.xmodel))[0]
    os.makedirs(args.out_dir, exist_ok=True)

    if args.ann:
        a = json.load(open(args.ann))
        items = [(int(d["id"]), os.path.join(args.images, d["file_name"])) for d in sorted(a["images"], key=lambda d: d["id"])]
    else:
        items = [(int(os.path.splitext(os.path.basename(p))[0]), p) for p in sorted(glob.glob(os.path.join(args.images, "*.jpg")))]
    assert items, "no images found under %s" % args.images
    if args.mode == "fps":
        items = items[:args.n]
    elif args.mode == "dpu":
        items = items[:1]
    elif args.limit > 0:
        items = items[:args.limit]
    md5 =hashlib.md5(open(args.xmodel, "rb").read()).hexdigest()
    print("BENCH tag=%s mode=%s images=%d conf=%g xmodel_md5=%s" % (tag, args.mode, len(items), args.conf, md5), flush=True)

    new_runner, fp, _graph, _ov = setup_runtime(args)
    probe = new_runner(0)
    model = Model(probe, args)
    blobs = None
    if not args.no_preload:
        blobs = [open(p, "rb").read() for _, p in items]
        print("PRELOADED %d JPEGs, %.1f MB" % (len(blobs), sum(len(b) for b in blobs) / 1e6), flush=True)
    node, node_name = find_power_node()
    idle = idle_power(node)
    print("POWER_NODE %s NAME %s IDLE_W %.3f" % (node or "none", node_name or "none", idle), flush=True)
    if node and "ina260" not in node_name.lower():
        print("WARNING power node %s is '%s', not the INA260 of the banked measurements: the W columns "
              "are not comparable until this is explained" % (node, node_name), flush=True)

    csv_path = os.path.join(args.out_dir, "bench_board.csv")
    hdr = ["date", "tag", "family", "mode", "runner", "threads", "images", "input", "conf", "fps_e2e",
           "lat_mean_ms", "lat_p50_ms", "lat_p99_ms", "read_ms", "jpeg_ms", "pre_ms", "dpu_ms", "post_ms",
           "idle_W", "active_W", "peak_W", "fps_per_W", "preload", "fingerprint", "xmodel_md5", "xmodel",
           "power_sensor", "power_samples", "in_round", "lb_center", "rgb", "iou", "multi_label", "pre_path", "fclk0_mhz"]
    new_file = not os.path.exists(csv_path)
    if not new_file:
        with open(csv_path) as f:
            old_hdr = f.readline().strip().split(",")
        if old_hdr != hdr:                               # never mix two layouts in one file
            csv_path = os.path.join(args.out_dir, "bench_board_%s.csv" % time.strftime("%Y%m%d_%H%M%S"))
            new_file = True
            print("CSV_HEADER_CHANGED writing a new file", csv_path, flush=True)
    tlist = [int(t) for t in args.threads.split(",") if t.strip()]
    for ti, nt in enumerate(tlist):
        keep = (args.mode == "map" or args.save_dets) and ti == 0      # one JSON, from the first thread count
        if args.mode == "dpu":
            keep = False
            img0 = cv2.imread(items[0][1], cv2.IMREAD_COLOR)
            r = run_dpu_only(nt, new_runner, model, img0, args.dpu_secs, node)
        else:
            r = run_config(nt, new_runner, model, items, blobs, args, node, keep)
        fpw = r["fps_e2e"] / r["active_W"] if r["active_W"] == r["active_W"] and r["active_W"] > 0 else float("nan")
        print("RESULT tag=%s threads=%d fps_e2e=%.2f lat_ms mean=%.2f p50=%.2f p99=%.2f | read=%.2f jpeg=%.2f pre=%.2f "
              "dpu=%.2f post=%.2f | W idle=%.3f active=%.3f peak=%.3f fps/W=%.2f" %
              (tag, nt, r["fps_e2e"], r["lat_mean_ms"], r["lat_p50_ms"], r["lat_p99_ms"], r["read_ms"], r["jpeg_ms"],
               r["pre_ms"], r["dpu_ms"], r["post_ms"], idle, r["active_W"], r["peak_W"], fpw), flush=True)
        with open(csv_path, "a", newline="") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(hdr)
                new_file = False
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), tag, args.family, args.mode, args.runner, nt, r["images"],
                        "%dx%d" % (model.size, model.size), args.conf, round(r["fps_e2e"], 3),
                        round(r["lat_mean_ms"], 3), round(r["lat_p50_ms"], 3), round(r["lat_p99_ms"], 3),
                        round(r["read_ms"], 3), round(r["jpeg_ms"], 3), round(r["pre_ms"], 3), round(r["dpu_ms"], 3),
                        round(r["post_ms"], 3), round(idle, 3), round(r["active_W"], 3), round(r["peak_W"], 3),
                        round(fpw, 3), int(blobs is not None), fp, md5, args.xmodel,
                        node_name, r["power_samples"], model.in_round, int(model.center), int(model.rgb),
                        model.iou, int(model.multi_label), "cv2.LUT" if model.lut_cv is not None else "numpy.take",
                        round(getattr(args, "fclk0_read", float("nan")), 3)])
        if keep:
            jp = os.path.join(args.out_dir, "dets_%s_%s.json" % (tag, args.mode))
            if os.path.exists(jp):                       # results are never overwritten
                jp = os.path.join(args.out_dir, "dets_%s_%s_%s.json" % (tag, args.mode, time.strftime("%Y%m%d_%H%M%S")))
            with open(jp, "w") as f:
                json.dump(r["rows"], f)
            with open(jp + ".ids.json", "w") as f:
                json.dump(sorted(r["ids"]), f)
            with open(jp + ".bench.json", "w") as f:     # the conditions this JSON was produced under
                json.dump({"tag": tag, "family": args.family, "mode": args.mode, "conf": args.conf,
                           "iou": model.iou, "max_det": args.max_det, "imgsz": model.size, "images": len(r["ids"]),
                           "xmodel": args.xmodel, "xmodel_md5": md5, "fingerprint": fp, "prototxt": args.prototxt,
                           "late_npz": args.late_npz, "in_fix_point": model.in_fp, "out_fix_points": model.ofps,
                           "out_shapes": [list(s) for s in model.oshs], "in_round": model.in_round,
                           "lb_center": int(model.center), "rgb": int(model.rgb), "pad": model.pad,
                           "multi_label": int(model.multi_label), "anchors": model.anchors,
                           "fclk0_mhz": getattr(args, "fclk0_read", None),
                           "threads": nt, "date": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)
            print("DETS_WRITTEN %d rows %d images -> %s" % (len(r["rows"]), len(r["ids"]), jp), flush=True)
            if len(r["rows"]) == 0:
                print("WARNING zero detections: check --family, --rgb, the prototxt and the fix_points above", flush=True)
        time.sleep(2.0)
    print("CSV_WRITTEN", csv_path, flush=True)
    print("BENCH_DONE", flush=True)


if __name__ == "__main__":
    main()
