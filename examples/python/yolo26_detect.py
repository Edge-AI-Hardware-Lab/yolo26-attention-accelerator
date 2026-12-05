#!/usr/bin/env python3
# yolo26_detect.py -- Object detection on the KV260 with YOLO26 for images, video files, USB and IP cameras (Python / PYNQ version of examples 1 to 5).
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
"""
Run it through detect.sh (PYNQ's Python environment, as root):   sudo bash python/detect.sh --source photo.jpg
"""
import argparse
import os
import re
import subprocess
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EX = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EX, "common", "python_lib"))
import y26_common as yc  # noqa: E402
import bench_board as bb  # noqa: E402
import bench_split as bs  # noqa: E402
import bench_e2e as be  # noqa: E402
import cv2  # noqa: E402

PYPATH = "/usr/lib/python3.10/site-packages:/home/ubuntu/DPU-PYNQ/build/lib"
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")
COCO80_TO_91 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33,
                34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
                62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90]
PALETTE = [(56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255), (49, 210, 207), (10, 249, 72), (23, 204, 146),
           (134, 219, 61), (52, 147, 26), (187, 212, 0), (168, 153, 44), (255, 194, 0), (147, 69, 52), (255, 115, 100),
           (236, 24, 0), (255, 56, 132), (133, 0, 82), (255, 56, 203), (200, 149, 255), (199, 55, 255)]
STOP = threading.Event()


# --------------------------------------------------------------------------------------------- model table
def read_models(path):
    table = {}
    for line in open(path):
        line = line.split("#", 1)[0].split()
        if not line:
            continue
        if len(line) < 4:
            raise SystemExit("models file: incomplete line for %s" % line[0])
        table[line[0]] = dict(name=line[0], family=line[1], names=line[2], graphs=line[3:])
    return table


def read_names(path):
    names = [ln.strip() for ln in open(path) if ln.strip()]
    if not names:
        raise SystemExit("no class names in %s" % path)
    return names


def parse_classes(s, names):
    if not s:
        return None
    keep = set()
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        cid = int(tok) if tok.isdigit() else (names.index(tok) if tok in names else -1)
        if not 0 <= cid < len(names):
            raise SystemExit("--classes: unknown class '%s' (a name from the class-name file or an id)" % tok)
        keep.add(cid)
    return keep


# --------------------------------------------------------------------------------------------- pipeline
class SegQ(bs.Seg):
    """bench_split.Seg with the QAT input names accepted too (bench_split.Seg.bind knows only "input_<k>"); the class
    of ultralytics_derived/board_gates/gate_py_ref_l3.py (Seg4) and board_gates/gate_py_ref_y11.py (SegQ), the rule of the C++ bind_roles:
    PTQ exports name a graph input "input_<k>", QAT exports "QuantStub_qin__ModuleList_<k>__<n>" (or "QuantStub_qin__<n>")."""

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


class PipeNC(be.Pipe):
    """bench_e2e.Pipe with the class count of the model and an optional per-axis box gain. frame() is
    bench_e2e.Pipe.frame (attention on the engine) with nc=self.nc instead of 80 in the decode."""

    def __init__(self, *a, nc=80, exact_unletterbox=False, **k):
        super().__init__(*a, **k)
        self.nc, self.exact = nc, exact_unletterbox

    def frame(self, img, t):
        A, B, C, m = self.A, self.B, self.C, self.model
        ov, rq = self.overlap, bs.requant
        gain, pad = m.pre(img, self.iA[0])
        self.rA.wait(self.rA.execute_async(self.iA, self.oA))
        if ov:
            self.eng_start(0, t)
        ta, fa = self.oA[A.taps[-1]], A.out_fps[A.taps[-1]]
        rq(ta[..., :self.ca], fa, self.iB[B.in_pos[2]], B.in_fps[B.in_pos[2]])        # a
        rq(ta[..., self.ca:], fa, self.iB[B.in_pos[3]], B.in_fps[B.in_pos[3]])        # b
        for k in range(self.n_skip):                                                  # skips
            p = B.in_pos[4 + k]
            rq(self.oA[A.taps[k]], A.out_fps[A.taps[k]], self.iB[p], B.in_fps[p])
        if not ov:
            self.eng_start(0, t)
        self.eng_finish(0, t)
        self.rB.wait(self.rB.execute_async(self.iB, self.oB))
        if ov:
            self.eng_start(1, t)
        tb, fb = self.oB[B.taps[0]], B.out_fps[B.taps[0]]
        rq(self.oB[B.taps[1]], B.out_fps[B.taps[1]], self.iC[C.in_pos[2]], C.in_fps[C.in_pos[2]])   # bott
        rq(tb[..., :self.cb], fb, self.iC[C.in_pos[3]], C.in_fps[C.in_pos[3]])        # c0
        rq(tb[..., self.cb:], fb, self.iC[C.in_pos[4]], C.in_fps[C.in_pos[4]])        # c1
        if not ov:
            self.eng_start(1, t)
        self.eng_finish(1, t)
        self.rC.wait(self.rC.execute_async(self.iC, self.oC))
        lv = yc.split_levels(self.head_t, self.head_s, imgsz=m.size, nc=self.nc)
        boxes, sc, cl = yc.decode_e2e(lv, conf=self.args.conf, max_det=self.args.max_det, nc=self.nc)
        if self.exact:
            gain = yc.letterbox_gain_xy(img.shape[0], img.shape[1], m.size)
        boxes = yc.unletterbox(boxes, gain, pad, img.shape[1], img.shape[0])
        return boxes, sc, cl


def setup(args, graphs, nc, first, nthreads):
    for p in PYPATH.split(":"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import pynq  # noqa: F401
    import xir
    import vart
    from pynq_dpu import DpuOverlay
    trio = [os.path.splitext(args.bit)[0] + e for e in (".bit", ".hwh", ".xclbin")]
    for p in trio:
        if not os.path.isfile(p):
            raise SystemExit("missing %s" % p)
    DpuOverlay(args.bit)                                    # programs the FPGA
    fclk0 = bb.set_pl_clock(100.0)                          # DPU 300 MHz, engine 150 MHz (before any runner exists)
    time.sleep(0.5)
    if abs(fclk0 - 100.0) > 0.5:
        raise SystemExit("PL clock reads %.3f MHz, wanted 100" % fclk0)
    os.environ["XLNX_VART_FIRMWARE"] = trio[2]
    eng_mhz = args.eng_mhz * fclk0 / 100.0
    segs = [SegQ(p, xir) for p in graphs]

    def runners():
        return [vart.Runner.create_runner(s.sg, "run") for s in segs]

    rfirst = runners()
    for s, r, nm in zip(segs, rfirst, "ABC"):
        s.bind(r)
    margs = argparse.Namespace(family="y26", conf=args.conf, iou=-1.0, max_det=args.max_det, rgb=1, pad=114,
                               lb_center=-1, multi_label=1, prototxt="", in_round="half_up", late_npz="")
    model = bb.Model(rfirst[0], margs)
    bs.requant_selfcheck()
    cfgs = [bs.attn_cfg(segs[0].out_shapes[segs[0].qkv[0]][3]), bs.attn_cfg(segs[1].out_shapes[segs[1].qkv[0]][3])]
    eng = be.Engine(eng_mhz, wait="sleep")
    pargs = argparse.Namespace(zero_copy=1, overlap=1, buf_cacheable=1, conf=args.conf, max_det=args.max_det)
    pipes = []
    for i in range(nthreads):
        pipes.append(PipeNC(segs, rfirst if i == 0 else runners(), model, pargs, cfgs, eng, "engine",
                            nc=nc, exact_unletterbox=bool(args.exact_unletterbox)))
    for b in pipes[0].blk:
        eng.configure_checked(b["job"])
    z = be.new_t()
    pipes[0].frame(first, z)                                # first frame: engine against the integer reference model
    for k in (0, 1):
        nb, do, dv, ok = pipes[0].golden_check(k)
        print("ENGINE_CHECK block%d %.4f ms at %.1f MHz, output equal to the reference model: %s" %
              (k + 1, z["cyc%d" % (k + 1)] / (eng_mhz * 1e3), eng_mhz, "yes" if not (do or dv or not ok) else "NO"), flush=True)
        if do or dv or not ok:
            raise SystemExit("first engine run differs from the reference model")
    for P in pipes:
        P.warm(first, 2)
    return pipes, eng, eng_mhz


# --------------------------------------------------------------------------------------------- drawing
def draw_dets(img, boxes, sc, cl, names):
    th = max(1, int(round(img.shape[1] / 320.0)))
    fs = max(0.35, 0.45 * img.shape[1] / 640.0)
    for b, s, c in zip(boxes, sc, cl):
        c = int(c)
        col = PALETTE[c % 20]
        p1, p2 = (int(round(float(b[0]))), int(round(float(b[1])))), (int(round(float(b[2]))), int(round(float(b[3]))))
        cv2.rectangle(img, p1, p2, col, th, cv2.LINE_AA)
        lab = "%s %.2f" % (names[c] if 0 <= c < len(names) else "?", float(s))
        (tw, tht), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        ty = p1[1] - 3 if p1[1] - 3 >= tht + 2 else p1[1] + tht + 3
        tx = max(0, min(p1[0], img.shape[1] - tw - 2))
        cv2.rectangle(img, (tx, ty - tht - 3), (tx + tw + 2, ty + 2), col, cv2.FILLED)
        cv2.putText(img, lab, (tx + 1, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)


def draw_hud(img, fps, ndet, caption):
    s = max(0.6, img.shape[1] / 640.0)
    t = "FPS %.1f  |  %d objects" % (fps, ndet)
    (tw, tht), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.7 * s, 2)
    cv2.rectangle(img, (0, 0), (tw + int(14 * s), tht + int(16 * s)), (0, 0, 0), cv2.FILLED)
    cv2.putText(img, t, (int(7 * s), tht + int(8 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * s, (0, 255, 0), 2, cv2.LINE_AA)
    bh = int(20 * s)
    if img.shape[0] > 3 * bh:
        img[-bh:] = (img[-bh:] * 0.35).astype(np.uint8)
        cv2.putText(img, caption, (int(6 * s), img.shape[0] - int(6 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.43 * s,
                    (255, 255, 255), 1, cv2.LINE_AA)


class VideoOut:
    """H.264 MP4 through ffmpeg. realtime False: every frame once at the input frame rate (video files);
    realtime True: constant 30 fps on the wall clock, each slot holds the frame on screen at that time (live)."""

    def __init__(self, path, w, h, fps, realtime):
        self.fps, self.realtime, self.written, self.prev, self.next = fps, realtime, 0, None, 0.0
        cmd = ["/usr/bin/ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", "%dx%d" % (w, h), "-r", "%g" % fps, "-i", "-", "-an", "-c:v", "libx264", "-preset", "superfast",
               "-crf", "26", "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def _put(self, img):
        self.p.stdin.write(np.ascontiguousarray(img).tobytes())
        self.written += 1

    def push(self, img, t):
        if not self.realtime:
            self._put(img)
            return
        if self.prev is None:
            self.next = t
        while self.prev is not None and self.next < t:
            self._put(self.prev)
            self.next += 1.0 / self.fps
        self.prev = img.copy()
        self.last_t = t

    def close(self):
        if self.realtime and self.prev is not None:
            while self.next <= self.last_t + 1e-9:
                self._put(self.prev)
                self.next += 1.0 / self.fps
        self.p.stdin.close()
        return self.p.wait()


# --------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="YOLO26 object detection on the Kria KV260 (Python / PYNQ).")
    ap.add_argument("--source", required=True, help="image, folder, video file, /dev/videoN or rtsp:// http:// URL")
    ap.add_argument("--model", default="yolo26s", help="model name from common/models.txt (family y26)")
    ap.add_argument("--conf", type=float, default=0.25, help="keep boxes with score >= this (default 0.25)")
    ap.add_argument("--classes", default="", help="only these classes, names or ids, comma separated")
    ap.add_argument("--threads", type=int, default=4, help="worker threads, each runs whole frames (default 4)")
    ap.add_argument("--output", default="yolo26_out", help="folder for images / video / detections.json")
    ap.add_argument("--show", type=int, default=-1, help="1 = live window (default: 1 for camera and stream)")
    ap.add_argument("--save_images", type=int, default=1)
    ap.add_argument("--save_video", type=int, default=1)
    ap.add_argument("--json", type=int, default=-1, help="detections.json (default: 1 for images and video)")
    ap.add_argument("--record", type=int, default=0, help="camera / stream: also write an MP4")
    ap.add_argument("--hud", type=int, default=-1, help="FPS text on the frames (default: 0 for images)")
    ap.add_argument("--seconds", type=float, default=0, help="stop after N seconds")
    ap.add_argument("--max_frames", type=int, default=0, help="stop after N frames / images")
    ap.add_argument("--max_det", type=int, default=300)
    ap.add_argument("--cam_w", type=int, default=640)
    ap.add_argument("--cam_h", type=int, default=480)
    ap.add_argument("--cam_fps", type=float, default=30)
    ap.add_argument("--rtsp_tcp", type=int, default=1)
    ap.add_argument("--reconnect", type=int, default=5)
    ap.add_argument("--exact_unletterbox", type=int, default=0, help="1 = one box gain per axis (very wide images)")
    ap.add_argument("--coco_json", default="", help="images input: detections in COCO results format")
    ap.add_argument("--models_file", default=os.path.join(EX, "common", "models.txt"))
    ap.add_argument("--models_dir", default="/home/ubuntu/yolo26_amd/xm")
    ap.add_argument("--bit", default="/home/ubuntu/yolo26_amd/integ/overlay/B150/dpu.bit")
    ap.add_argument("--eng_mhz", type=float, default=150.0)
    args = ap.parse_args()

    table = read_models(args.models_file)
    if args.model not in table:
        raise SystemExit("unknown --model %s; models in %s: %s" % (args.model, args.models_file, " ".join(table)))
    ms = table[args.model]
    if ms["family"] != "y26":
        raise SystemExit("%s (family %s) runs in the C++ version only: sudo bash cpp/detect.sh --model %s ..." %
                         (ms["name"], ms["family"], ms["name"]))
    graphs = [g if g.startswith("/") else os.path.join(args.models_dir, g) for g in ms["graphs"]]
    for g in graphs:
        if not os.path.isfile(g):
            raise SystemExit("model file not found: %s" % g)
    npath = ms["names"] if ms["names"].startswith("/") else os.path.join(os.path.dirname(args.models_file), ms["names"])
    names = read_names(npath)
    nc = len(names)
    keep = parse_classes(args.classes, names)
    cv2.setNumThreads(1)

    src = args.source
    if src.split("://")[0] in ("rtsp", "rtsps", "http", "https", "rtmp", "udp", "tcp") and "://" in src:
        kind = "stream"
    elif src.startswith("/dev/video") or src.isdigit():
        kind = "camera"
    elif os.path.isdir(src) or os.path.splitext(src)[1].lower() in IMG_EXT:
        kind = "images"
    elif os.path.isfile(src):
        kind = "video"
    else:
        raise SystemExit("--source %s: no such file, folder, camera or URL" % src)
    live = kind in ("camera", "stream")
    show = bool(args.show if args.show >= 0 else live)
    hud = bool(args.hud if args.hud >= 0 else kind != "images")
    want_json = bool(args.json if args.json >= 0 else not live)
    save_images = kind == "images" and bool(args.save_images)
    record = bool(args.save_video) if kind == "video" else (live and bool(args.record))
    if want_json or save_images or record:
        os.makedirs(args.output, exist_ok=True)
    caption = "%s on Kria KV260, attention on the FPGA engine" % ms["name"]
    print("YOLO26_DETECT_PY model=%s classes=%d source=%s threads=%d conf=%g output=%s" %
          (ms["name"], nc, src, args.threads, args.conf, args.output), flush=True)

    # ---- input
    cap, files, src_fps = None, [], 30.0

    def open_stream():
        if src.startswith("rtsp") and args.rtsp_tcp:
            os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")   # a value you set yourself wins
        c = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
        return c if c.isOpened() else cv2.VideoCapture(src)

    if kind == "images":
        paths = sorted(os.path.join(src, n) for n in os.listdir(src) if os.path.splitext(n)[1].lower() in IMG_EXT) \
            if os.path.isdir(src) else [src]
        if not paths:
            raise SystemExit("no .jpg / .png / .bmp images in %s" % src)
        stems = [os.path.splitext(os.path.basename(p))[0] for p in paths]
        numeric = all(s.isdigit() for s in stems)
        files = [(int(s) if numeric else i + 1, p) for i, (s, p) in enumerate(zip(stems, paths))]
        if args.max_frames > 0:
            files = files[:args.max_frames]
        first = cv2.imdecode(np.frombuffer(open(files[0][1], "rb").read(), np.uint8), cv2.IMREAD_COLOR)
        print("INPUT %d image(s) from %s" % (len(files), src), flush=True)
    elif kind == "video":
        cap = cv2.VideoCapture(src)
        ok, first = cap.read()
        if not ok:
            raise SystemExit("cannot read video %s" % src)
        f = cap.get(cv2.CAP_PROP_FPS)
        src_fps = f if 1 < f < 240 else 30.0
        print("INPUT video %s %dx%d %.2f fps" % (src, first.shape[1], first.shape[0], src_fps), flush=True)
    elif kind == "camera":
        dev = "/dev/video" + src if src.isdigit() else src
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        if not cap.isOpened():
            raise SystemExit("cannot open camera %s (try: v4l2-ctl --list-devices)" % dev)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.cam_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.cam_h)
        cap.set(cv2.CAP_PROP_FPS, args.cam_fps)
        first = None
        for _ in range(15):                                 # auto exposure settles
            ok, f = cap.read()
            first = f if ok else first
        if first is None:
            raise SystemExit("camera gives no frames: %s" % dev)
        print("INPUT camera %s %dx%d" % (dev, first.shape[1], first.shape[0]), flush=True)
    else:
        cap = open_stream()
        first = None
        for _ in range(50):
            ok, f = cap.read()
            if ok:
                first = f
                break
        if first is None:
            raise SystemExit("cannot read stream %s (check the URL, user/password and network)" % src)
        print("INPUT stream %s %dx%d" % (src, first.shape[1], first.shape[0]), flush=True)
    if first is None:
        raise SystemExit("cannot decode the first input frame")

    pipes, eng, eng_mhz = setup(args, graphs, nc, first, max(1, args.threads))
    print("READY model %s, %d worker threads, engine %.1f MHz" % (ms["name"], len(pipes), eng_mhz), flush=True)

    win = "%s on Kria KV260 (q to quit)" % ms["name"]
    if show:
        try:
            cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
            cv2.imshow(win, first)
            cv2.waitKey(1)
        except cv2.error as e:
            print("WARNING this OpenCV build cannot open a window (%s); continuing without --show. The C++ version "
                  "shows the live window." % str(e).strip().splitlines()[-1], flush=True)
            show = False
    vout, video_path = None, ""
    if record:
        video_path = os.path.join(args.output, "%s_%s.mp4" % (
            os.path.splitext(os.path.basename(src))[0] if kind == "video" else kind, ms["name"]))
        vout = VideoOut(video_path, first.shape[1], first.shape[0], src_fps if kind == "video" else 30.0, kind != "video")

    # ---- threads: input -> workers (one Pipe each) -> frames in input order
    lock = threading.Condition()
    jobs, done = [], {}
    st = dict(accepted=0, shown=0, dropped=0, feed_done=False, err=None)
    max_inflight = max(2, 2 * len(pipes))
    annotate = save_images or record or show

    def worker(P):
        try:
            while True:
                with lock:
                    while not jobs and not st["feed_done"]:
                        lock.wait()
                    if not jobs:
                        return
                    j = jobs.pop(0)
                t0 = time.perf_counter()
                b, s, c = P.frame(j["img"], be.new_t())
                j["t_inf"] = time.perf_counter() - t0
                if keep is not None and len(c):
                    m = np.array([int(x) in keep for x in c], bool)
                    b, s, c = b[m], s[m], c[m]
                j["dets"] = (b, s, c)
                if annotate:
                    draw_dets(j["img"], b, s, c, names)
                with lock:
                    done[j["seq"]] = j
                    lock.notify_all()
        except Exception as e:                              # noqa: BLE001
            with lock:
                st["err"] = "worker: %r" % (e,)
                STOP.set()
                lock.notify_all()

    def push(j):
        with lock:
            j["seq"] = st["accepted"]
            st["accepted"] += 1
            jobs.append(j)
            lock.notify_all()

    def wait_room():
        with lock:
            while st["accepted"] - st["shown"] >= max_inflight and not STOP.is_set():
                lock.wait(0.05)

    def source():
        try:
            if kind == "images":
                for iid, p in files:
                    if STOP.is_set():
                        break
                    wait_room()
                    img = cv2.imdecode(np.frombuffer(open(p, "rb").read(), np.uint8), cv2.IMREAD_COLOR)
                    if img is None:
                        raise RuntimeError("cannot decode %s" % p)
                    push(dict(img=img, id=iid, name=os.path.basename(p), t_cap=time.perf_counter()))
            elif kind == "video":
                k, img = 0, first
                while not STOP.is_set() and (args.max_frames <= 0 or k < args.max_frames):
                    if k > 0:
                        ok, img = cap.read()
                        if not ok:
                            break
                    wait_room()
                    push(dict(img=img.copy(), id=k, t_video=k / src_fps, t_cap=time.perf_counter()))
                    k += 1
            else:
                c, tries = cap, args.reconnect
                while not STOP.is_set():
                    ok, img = c.read()
                    if not ok:
                        if kind == "stream" and tries > 0:
                            tries -= 1
                            print("STREAM read failed, reconnecting (%d tries left)" % tries, flush=True)
                            c.release()
                            time.sleep(1.0)
                            c = open_stream()
                            continue
                        raise RuntimeError("stream ended or failed" if kind == "stream" else "camera read failed")
                    with lock:
                        full = st["accepted"] - st["shown"] >= max_inflight
                        if full:
                            st["dropped"] += 1
                    if not full:
                        push(dict(img=img, id=st["accepted"], t_cap=time.perf_counter()))
                        if 0 < args.max_frames <= st["accepted"]:
                            break
        except Exception as e:                              # noqa: BLE001
            with lock:
                if not live or st["accepted"] == 0:
                    st["err"] = "input: %r" % (e,)
                    STOP.set()
                else:
                    print("INPUT ended: %r" % (e,), flush=True)
        with lock:
            st["feed_done"] = True
            lock.notify_all()

    t_start = time.perf_counter()
    ths = [threading.Thread(target=worker, args=(P,), daemon=True) for P in pipes]
    for t in ths:
        t.start()
    tsrc = threading.Thread(target=source, daemon=True)
    tsrc.start()

    coco_rows, entries, lat, inf, win1 = [], [], [], [], []
    nxt, fps_now, total = 0, 0.0, 0
    try:
        while True:
            with lock:
                while nxt not in done and not (st["feed_done"] and nxt >= st["accepted"]) and st["err"] is None:
                    lock.wait(0.1)
                    if args.seconds > 0 and time.perf_counter() - t_start >= args.seconds:
                        STOP.set()
                if st["err"] is not None:
                    break
                if nxt not in done:
                    break
                r = done.pop(nxt)
            nxt += 1
            td = time.perf_counter()
            win1.append(td)
            while win1 and td - win1[0] > 1.0:
                win1.pop(0)
            if len(win1) >= 2:
                fps_now = (len(win1) - 1) / (win1[-1] - win1[0])
            lat.append(1e3 * (td - r["t_cap"]))
            inf.append(1e3 * r["t_inf"])
            b, s, c = r["dets"]
            total += len(s)
            img = r["img"]
            if hud and annotate:
                draw_hud(img, fps_now, len(s), caption)
            if save_images:
                n = r["name"]
                ext = os.path.splitext(n)[1].lower()
                cv2.imwrite(os.path.join(args.output, n if ext in (".jpg", ".jpeg", ".png") else os.path.splitext(n)[0] + ".jpg"), img)
            if kind == "images" and args.coco_json:
                coco_rows.append((r["id"], b, s, c))
            if want_json:
                if kind == "images":
                    head = '{"image": "%s", "width": %d, "height": %d, "detections": [' % (
                        r["name"].replace("\\", "\\\\").replace('"', '\\"'), img.shape[1], img.shape[0])
                elif kind == "video":
                    head = '{"frame": %d, "time_s": %.3f, "width": %d, "height": %d, "detections": [' % (
                        r["id"], r["t_video"], img.shape[1], img.shape[0])
                else:
                    head = '{"frame": %d, "time_s": %.3f, "width": %d, "height": %d, "detections": [' % (
                        nxt - 1, td - t_start, img.shape[1], img.shape[0])
                rows = ['{"class_id": %d, "class": "%s", "score": %.5f, "box_xyxy": [%.2f, %.2f, %.2f, %.2f]}' %
                        (int(ci), names[int(ci)], float(si), float(bi[0]), float(bi[1]), float(bi[2]), float(bi[3]))
                        for bi, si, ci in zip(b, s, c)]
                entries.append(head + ", ".join(rows) + "]}")
            if show:
                cv2.imshow(win, img)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    STOP.set()
            if vout is not None:
                vout.push(img, td)
            with lock:
                st["shown"] += 1
                lock.notify_all()
            if args.seconds > 0 and td - t_start >= args.seconds:
                STOP.set()
            if (live or kind == "video") and nxt % 30 == 0:
                print("PROGRESS %.1f s: %d frames, %.1f FPS, %d objects in the last frame%s" %
                      (td - t_start, nxt, fps_now, len(s), (", skipped %d" % st["dropped"]) if live else ""), flush=True)
    except KeyboardInterrupt:
        STOP.set()
    STOP.set()
    with lock:
        lock.notify_all()
    tsrc.join(5)
    for t in ths:
        t.join(5)
    wall = time.perf_counter() - t_start
    if st["err"] is not None:
        raise SystemExit("stopped: %s" % st["err"])
    if vout is not None:
        rc = vout.close()
        print("VIDEO %s (%d frames written, ffmpeg rc %d)" % (video_path, vout.written, rc), flush=True)
    if show:
        cv2.destroyAllWindows()
    if want_json:
        jp = os.path.join(args.output, "detections.json")
        with open(jp, "w") as f:
            f.write('{"model": "%s", "source": "%s", "conf": %g, "classes": [%s],\n "%s": [\n %s\n]}\n' % (
                ms["name"], src.replace("\\", "\\\\").replace('"', '\\"'), args.conf,
                ", ".join('"%s"' % n for n in names), "images" if kind == "images" else "frames", ",\n ".join(entries)))
        print("JSON %s (%d %s, %d objects)" % (jp, len(entries), "images" if kind == "images" else "frames", total), flush=True)
    if args.coco_json:                                      # the same text as the C++ program's --coco_json
        coco_rows.sort(key=lambda x: x[0])
        parts = []
        for iid, b, s, c in coco_rows:
            for bi, si, ci in zip(b, s, c):
                x1, y1, x2, y2 = (float(v) for v in bi)
                parts.append('{"image_id": %d, "category_id": %d, "bbox": [%.3f, %.3f, %.3f, %.3f], "score": %.5f}' %
                             (iid, COCO80_TO_91[int(ci)] if nc == 80 else int(ci) + 1, x1, y1, x2 - x1, y2 - y1, float(si)))
        with open(args.coco_json, "w") as f:
            f.write("[" + ", ".join(parts) + "]")
        print("COCO_JSON %d rows, %d images -> %s" % (len(parts), len(coco_rows), args.coco_json), flush=True)
    if save_images:
        print("IMAGES %d annotated image(s) in %s" % (st["shown"], args.output), flush=True)
    print("SUMMARY frames %d in %.2f s = %.2f FPS (%d threads) | inference per frame median %.1f ms | input-to-output median %.1f ms%s" %
          (st["shown"], wall, st["shown"] / wall if wall > 0 else 0.0, len(pipes), np.median(inf) if inf else float("nan"),
           np.median(lat) if lat else float("nan"), (" | skipped while busy %d" % st["dropped"]) if live else ""), flush=True)
    print("ENGINE_END runs %d STATUS 0x%x ERR 0x%x" % (eng.runs, eng.rd("STATUS"), eng.rd("ERR")), flush=True)
    print("DONE", flush=True)
    os._exit(0 if eng.rd("ERR") == 0 else 3)


if __name__ == "__main__":
    main()
