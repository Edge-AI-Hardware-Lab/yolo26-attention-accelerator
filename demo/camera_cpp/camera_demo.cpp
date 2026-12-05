// camera_demo.cpp -- Live USB camera demo of YOLO26s on the KV260 (DPU plus attention engine, threaded in-order frame loop, fullscreen window and optional MP4), with a file mode for the correctness gate.
// yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
#define main g13_bench_main_unused
#include "bench_cpp_g13.cpp"
#undef main

#include <csignal>
#include <opencv2/highgui.hpp>
#include <opencv2/videoio.hpp>

static const char* COCO_NAMES[80] = {
    "person",        "bicycle",      "car",           "motorcycle",    "airplane",     "bus",           "train",
    "truck",         "boat",         "traffic light", "fire hydrant",  "stop sign",    "parking meter", "bench",
    "bird",          "cat",          "dog",           "horse",         "sheep",        "cow",           "elephant",
    "bear",          "zebra",        "giraffe",       "backpack",      "umbrella",     "handbag",       "tie",
    "suitcase",      "frisbee",      "skis",          "snowboard",     "sports ball",  "kite",          "baseball bat",
    "baseball glove", "skateboard",  "surfboard",     "tennis racket", "bottle",       "wine glass",    "cup",
    "fork",          "knife",        "spoon",         "bowl",          "banana",       "apple",         "sandwich",
    "orange",        "broccoli",     "carrot",        "hot dog",       "pizza",        "donut",         "cake",
    "chair",         "couch",        "potted plant",  "bed",           "dining table", "toilet",        "tv",
    "laptop",        "mouse",        "remote",        "keyboard",      "cell phone",   "microwave",     "oven",
    "toaster",       "sink",         "refrigerator",  "book",          "clock",        "vase",          "scissors",
    "teddy bear",    "hair drier",   "toothbrush"};

static const char* CAPTION = "YOLO26s, attention on our INT8 engine, AMD DPU B4096, Kria KV260";

static std::atomic<bool> G_STOP{false};
static void on_signal(int) { G_STOP.store(true); }

static cv::Scalar class_color(int c) {                               // fixed BGR palette, 20 colours cycled
  static const int P[20][3] = {{56, 56, 255},  {151, 157, 255}, {31, 112, 255}, {29, 178, 255}, {49, 210, 207},
                               {10, 249, 72},  {23, 204, 146},  {134, 219, 61}, {52, 147, 26},  {187, 212, 0},
                               {168, 153, 44}, {255, 194, 0},   {147, 69, 52},  {255, 115, 100}, {236, 24, 0},
                               {255, 56, 132}, {133, 0, 82},    {255, 56, 203}, {200, 149, 255}, {199, 55, 255}};
  const int* p = P[((c % 20) + 20) % 20];
  return cv::Scalar(p[0], p[1], p[2]);
}

static void draw_dets(cv::Mat& img, const std::vector<Det>& d) {
  const int th = std::max(1, (int)std::lround(img.cols / 320.0));
  const double fs = 0.45 * img.cols / 640.0;
  for (const Det& b : d) {
    const cv::Scalar col = class_color(b.cls);
    cv::Point p1((int)std::lround(b.x1), (int)std::lround(b.y1)), p2((int)std::lround(b.x2), (int)std::lround(b.y2));
    cv::rectangle(img, p1, p2, col, th, cv::LINE_AA);
    char lab[64];
    snprintf(lab, sizeof lab, "%s %.2f", (b.cls >= 0 && b.cls < 80) ? COCO_NAMES[b.cls] : "?", (double)b.score);
    int base = 0;
    cv::Size ts = cv::getTextSize(lab, cv::FONT_HERSHEY_SIMPLEX, fs, 1, &base);
    int ty = p1.y - 3 >= ts.height + 2 ? p1.y - 3 : p1.y + ts.height + 3;
    int tx = std::max(0, std::min(p1.x, img.cols - ts.width - 2));
    cv::rectangle(img, cv::Point(tx, ty - ts.height - 3), cv::Point(tx + ts.width + 2, ty + 2), col, cv::FILLED);
    cv::putText(img, lab, cv::Point(tx + 1, ty - 1), cv::FONT_HERSHEY_SIMPLEX, fs, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
  }
}

static void draw_hud(cv::Mat& img, double fps, double lat_ms, int ndet) {
  const double s = img.cols / 640.0;
  char t[96];
  snprintf(t, sizeof t, "FPS %.1f", fps);
  cv::rectangle(img, cv::Point(0, 0), cv::Point((int)(250 * s), (int)(54 * s)), cv::Scalar(0, 0, 0), cv::FILLED);
  cv::putText(img, t, cv::Point((int)(8 * s), (int)(28 * s)), cv::FONT_HERSHEY_SIMPLEX, 0.85 * s, cv::Scalar(0, 255, 0), 2, cv::LINE_AA);
  snprintf(t, sizeof t, "camera to display %.0f ms, %d objects", lat_ms, ndet);
  cv::putText(img, t, cv::Point((int)(8 * s), (int)(47 * s)), cv::FONT_HERSHEY_SIMPLEX, 0.42 * s, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
  const int bh = (int)(22 * s);
  cv::Mat bar = img(cv::Rect(0, img.rows - bh, img.cols, bh));
  bar *= 0.35;                                                       // darkened strip under the caption
  cv::putText(img, CAPTION, cv::Point((int)(6 * s), img.rows - (int)(7 * s)), cv::FONT_HERSHEY_SIMPLEX, 0.43 * s,
              cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
}

struct Job {
  long seq = 0;
  long long id = 0;
  cv::Mat img;
  double t_cap = 0;
};

struct Done {
  long seq = 0;
  long long id = 0;
  cv::Mat img;
  std::vector<Det> dets;
  double t_cap = 0, t_inf = 0;
};

// ---------------------------------------------------------------------------------------------- video writer
// Annotated frames go to ffmpeg (libx264) as raw BGR on a pipe. The file is constant 30 fps on the wall clock:
// each output slot k (t0 + k/30) holds the frame that was on the screen at that time, so the clip plays in real
// time whatever the display rate was (frames are repeated or skipped, never re-timed).
struct VideoOut {
  FILE* ff = nullptr;
  std::thread th;
  std::mutex mu;
  std::condition_variable cv;
  std::deque<std::pair<cv::Mat, double>> q;
  bool closing = false;
  double fps = 30;
  long written = 0, dropped = 0, got = 0;
  bool open(const std::string& path, int w, int h, double rate, int crf, const std::string& preset) {
    fps = rate;
    char cmd[1024];
    snprintf(cmd, sizeof cmd,
             "/usr/bin/ffmpeg -hide_banner -loglevel error -y -f rawvideo -pix_fmt bgr24 -s %dx%d -r %g -i - -an -c:v libx264 "
             "-preset %s -crf %d -threads 2 -pix_fmt yuv420p -movflags +faststart '%s'",
             w, h, rate, preset.c_str(), crf, path.c_str());
    printf("VIDEO_CMD %s\n", cmd);
    ff = popen(cmd, "w");
    if (!ff) return false;
    th = std::thread([this] { loop(); });
    return true;
  }
  void push(const cv::Mat& m, double t) {
    std::lock_guard<std::mutex> lk(mu);
    got++;
    if (q.size() > 60) {                                             // encoder 2 s behind: skip (the slot repeats the last frame)
      dropped++;
      return;
    }
    q.emplace_back(m, t);
    cv.notify_one();
  }
  void put(const cv::Mat& m) {
    if (fwrite(m.data, 1, (size_t)m.rows * m.cols * 3, ff) == (size_t)m.rows * m.cols * 3) written++;
  }
  void loop() {
    cv::Mat prev;
    double next = 0, tlast = 0;
    for (;;) {
      std::pair<cv::Mat, double> it;
      {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return !q.empty() || closing; });
        if (q.empty()) break;
        it = std::move(q.front());
        q.pop_front();
      }
      if (prev.empty()) {
        next = it.second;
      } else {
        while (next < it.second) {
          put(prev);
          next += 1.0 / fps;
        }
      }
      prev = it.first;
      tlast = it.second;
    }
    if (!prev.empty())
      while (next <= tlast + 1e-9) {
        put(prev);
        next += 1.0 / fps;
      }
  }
  int close() {
    if (!ff) return 0;
    {
      std::lock_guard<std::mutex> lk(mu);
      closing = true;
      cv.notify_one();
    }
    if (th.joinable()) th.join();
    return pclose(ff);
  }
};

// --------------------------------------------------------------------------------------------- y26 setup
// The y26 branch of bench_cpp_g13's main(), engine attention only (attn_kind 0), unchanged in its arithmetic.
static void setup_y26(const Args& a, Y26Shared& ys, Engine& eng, XrtMem& mem, std::vector<Worker>& workers, const cv::Mat& img0,
                      double conf, int max_det, double& eng_mhz) {
  const double fclk0 = a.f("fclk0_read", NAN);
  ys.y11 = false;
  ys.nblk = 2;
  ys.cpu_attn = false;
  ys.attn_kind = 0;
  ys.attn_threads = 1;
  G_Y11 = false;
  ys.A.load(a.s("segA"));
  ys.B.load(a.s("segB"));
  ys.C.load(a.s("segC"));
  {
    auto r1 = ys.A.runner();
    auto r2 = ys.B.runner();
    ys.A.bind(r1.get());
    ys.B.bind(r2.get());
    auto r3 = ys.C.runner();
    ys.C.bind(r3.get());
  }
  ys.A.bind_roles();
  ys.B.bind_roles();
  ys.C.bind_roles();
  ys.A.describe("SegA");
  ys.B.describe("SegB");
  ys.C.describe("SegC");
  Graph &A = ys.A, &B = ys.B, &C = ys.C;
  const int n_skip = (int)A.taps.size() - 1;
  if ((int)B.in_pos.size() != 4 + n_skip || C.in_pos.size() != 5 || B.taps.size() != 2 || A.qkv.size() != 1 || B.qkv.size() != 1)
    die("unexpected split-graph layout");
  Model& m = ys.model;
  m.family = "y26";
  m.size = A.in[0].shape[1];
  m.nc = a.i("nc", 80);
  G_LB_SIZE = m.size;
  if (A.in[0].shape[1] != A.in[0].shape[2] || A.in[0].shape[3] != 3) die("unexpected input shape");
  m.in_fp = A.in[0].fp;
  m.rgb = true;
  m.center = true;
  m.pad = 114;
  m.max_det = max_det;
  m.conf = conf;
  m.make_lut();
  if (m.row_selfcheck()) die("NEON input table differs from the scalar table");
  printf("INPUT_LUT rounding=half_up letterbox_center=1 rgb=1 pad=114\nINPUT (1, %d, %d, 3) fix_point %d\n", m.size, m.size, m.in_fp);
  if (requant_selfcheck()) die("hand-off re-quantization self-check failed");
  auto add = [&](std::vector<GlueOp>& ops, const Graph& P, int src, int c0, int cn, const Graph& Q, int dst) {
    const TInfo& s = P.out[src];
    const TInfo& d = Q.in[dst];
    GlueOp op;
    op.src = src;
    op.dst = dst;
    op.src_c = s.shape[3];
    op.c0 = c0;
    op.cn = cn;
    op.npix = (size_t)s.shape[1] * s.shape[2];
    op.d = d.fp - s.fp;
    op.aliased = false;
    if (d.shape[1] != s.shape[1] || d.shape[2] != s.shape[2] || d.shape[3] != cn) die("hand-off shapes do not match");
    ops.push_back(op);
  };
  const int ta = A.taps.back(), ca = A.out[ta].shape[3] / 2;
  add(ys.glueA, A, ta, 0, ca, B, B.in_pos[2]);
  add(ys.glueA, A, ta, ca, ca, B, B.in_pos[3]);
  for (int k = 0; k < n_skip; k++) add(ys.glueA, A, A.taps[k], 0, A.out[A.taps[k]].shape[3], B, B.in_pos[4 + k]);
  {
    const int tb = B.taps[0], cb = B.out[tb].shape[3] / 2;
    add(ys.glueB, B, B.taps[1], 0, B.out[B.taps[1]].shape[3], C, C.in_pos[2]);
    add(ys.glueB, B, tb, 0, cb, C, C.in_pos[3]);
    add(ys.glueB, B, tb, cb, cb, C, C.in_pos[4]);
  }
  const bool alias = a.i("alias", 1) != 0;
  for (auto* ops : {&ys.glueA, &ys.glueB})
    for (auto& op : *ops) {
      op.aliased = alias && op.d == 0 && op.cn == op.src_c;
      printf("GLUE %s out%d[%d:%d] -> in%d shift %d %s\n", ops == &ys.glueA ? "A->B" : "B->C", op.src, op.c0, op.c0 + op.cn, op.dst,
             op.d, op.aliased ? "ALIASED (no copy)" : "");
    }
  for (int p : B.head) ys.head_info.push_back(B.out[p]);
  for (int p : C.head) ys.head_info.push_back(C.out[p]);
  stage("engine_open");
  eng_mhz = a.f("eng_mhz", 150.0) * (std::isnan(fclk0) ? 100.0 : fclk0) / 100.0;
  eng.open_regs(eng_mhz, a.s("eng_wait", "sleep") == "sleep");
  eng.overshoot_s = a.f("eng_overshoot_us", 60.0) * 1e-6;
  mem.open_dev((unsigned)a.i("xrt_memidx", 0));
  ys.eng = &eng;
  ys.mem = &mem;
  ys.overlap = a.i("overlap", 1) != 0;
  for (int k = 0; k < ys.nblk; k++) {
    Graph& P = k == 0 ? A : B;
    Graph& Q = k == 0 ? B : C;
    const TInfo& tq = P.out[P.qkv[0]];
    const TInfo& to = Q.in[Q.in_pos[0]];
    const TInfo& tv = Q.in[Q.in_pos[1]];
    const int cq = tq.shape[3], dim = cq / 2, nh = std::max(dim / 64, 1), hd = dim / nh, kd = hd / 2;
    if (nh * (2 * kd + hd) != cq || kd != KD || hd != HD) die("engine constants are key_dim 32, head_dim 64");
    const int n = tq.shape[1] * tq.shape[2];
    if (to.shape[3] != nh * HD || tv.shape[3] != nh * HD || to.shape[1] != tq.shape[1] || tv.shape[1] != tq.shape[1])
      die("engine output shapes do not match the consumer graph");
    if (n < 1 || n > 512 || nh < 1 || nh > 8 || n > eng.n_max) die("tokens / heads outside the engine's range");
    ys.nh[k] = nh;
    ys.ntok[k] = n;
    ys.fq[k] = tq.fp;
    ys.fo[k] = to.fp;
    ys.fv[k] = tv.fp;
    kmul_ksh(std::pow((double)kd, -0.5), tq.fp, ys.kmul[k], ys.ksh[k]);
    ys.osh[k] = to.fp - tq.fp;
    ys.vsh[k] = tv.fp - tq.fp;
    if (ys.osh[k] < -16 || ys.osh[k] > 15 || ys.vsh[k] < -8 || ys.vsh[k] > 7) die("fix_points outside the engine's shifts");
    EngJob& j = ys.job_tmpl[k];
    j.n = n;
    j.nh = nh;
    j.v[0] = j.v[1] = j.v[2] = 0;
    j.v[3] = n;
    j.v[4] = nh;
    j.v[5] = ys.kmul[k];
    j.v[6] = ys.ksh[k];
    j.v[7] = (uint32_t)ys.osh[k] & 0x1F;
    j.v[8] = (uint32_t)ys.vsh[k] & 0xF;
  }
  for (size_t i = 0; i < workers.size(); i++) {
    y26_setup_worker(ys, workers[i]);
    for (int k = 0; k < ys.nblk; k++)
      printf("ENGINE_BLOCK thread%zu block%d N=%d NH=%d KMUL=%d KSH=%d OSH=%d VSH=%d\n", i, k + 1, ys.ntok[k], ys.nh[k], ys.kmul[k],
             ys.ksh[k], ys.osh[k], ys.vsh[k]);
  }
  stage("engine_configure_check");
  for (int k = 0; k < ys.nblk; k++) eng.configure_checked(workers[0].blk[k].job);
  stage("engine_first_runs");
  {
    Worker& W = workers[0];
    W.reset();
    std::vector<Det> out;
    y26_frame(ys, W, img0, conf, out);
    for (int k = 0; k < ys.nblk; k++) {
      long nb, od, vd;
      bool ok;
      golden_check(ys, W, k, nb, od, vd, ok);
      double cyc = W.t[k == 0 ? T_CYC1 : T_CYC2];
      printf("ENGINE_FIRST_RUN block%d cycles %.0f = %.4f ms at %.3f MHz | golden (C++): o differ %ld v differ %ld of %ld bytes, CHK %s\n",
             k + 1, cyc, cyc / (eng_mhz * 1e3), eng_mhz, od, vd, nb, ok ? "equal" : "DIFFERENT");
      if (od || vd || !ok) die("first engine run differs from the golden model");
      golden_check(ys, W, k, nb, od, vd, ok, true);
      if (od != 1 || ok) die("golden check did not report a perturbed byte");
    }
    printf("GOLDEN_CHECK_CAN_FAIL yes (a 1-LSB change of one o byte is reported in both blocks)\n");
  }
}

static std::vector<int> parse_classes(const std::string& s) {
  std::vector<int> v;
  if (s.empty()) return v;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    while (!tok.empty() && tok.front() == ' ') tok.erase(tok.begin());
    while (!tok.empty() && tok.back() == ' ') tok.pop_back();
    if (tok.empty()) continue;
    int id = -1;
    if (std::all_of(tok.begin(), tok.end(), ::isdigit)) {
      id = atoi(tok.c_str());
    } else {
      for (int c = 0; c < 80; c++)
        if (tok == COCO_NAMES[c]) id = c;
    }
    if (id < 0 || id >= 80) die("--classes: unknown class '" + tok + "' (COCO name or id 0-79)");
    v.push_back(id);
  }
  return v;
}

// ------------------------------------------------------------------------------------------------- main
int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  signal(SIGINT, on_signal);
  signal(SIGTERM, on_signal);
  signal(SIGPIPE, SIG_IGN);
  Args a;
  a.parse(argc, argv);
  const std::string input = a.s("input", "camera");                 // camera | files
  if (input != "camera" && input != "files") die("--input camera|files");
  const bool files = input == "files";
  const double conf = a.f("conf", 0.25);
  const int max_det = a.i("max_det", 300);
  const int nthreads = std::max(1, a.i("threads", 4));
  const std::vector<int> cls = parse_classes(a.s("classes"));
  std::vector<bool> keep_cls(80, cls.empty());
  for (int c : cls) keep_cls[c] = true;
  const bool display = a.i("display", files ? 0 : 1) != 0;
  const std::string annot_first = a.s("annot_first");               // file mode: annotated copy of the first frame (visual check)
  const bool annotate = a.i("annotate", (display || !a.s("save").empty() || !annot_first.empty()) ? 1 : 0) != 0;
  const double seconds = a.f("seconds", 0);
  const std::string save = a.s("save");
  const int cv_threads = a.i("cv_threads", 1);                       // bench_cpp_g13 default
  if (cv_threads >= 0) cv::setNumThreads(cv_threads);
  G_TURBO = a.s("jpeg", "turbo") == "turbo";
  char exe[512] = {0};
  if (readlink("/proc/self/exe", exe, sizeof exe - 1) > 0) printf("BINARY %s md5=%s\n", exe, md5_file(exe).c_str());
  printf("DEMO input=%s threads=%d conf=%g max_det=%d classes=%s display=%d save=%s seconds=%g fclk0=%s bit_md5=%s\n", input.c_str(),
         nthreads, conf, max_det, a.s("classes", "all").c_str(), (int)display, save.empty() ? "-" : save.c_str(), seconds,
         a.s("fclk0_read", "nan").c_str(), a.s("bit_md5", "unknown").c_str());

  // ---- frame source
  cv::VideoCapture cap;
  std::vector<Item> items;
  std::vector<std::vector<uint8_t>> blobs;
  cv::Mat first;
  int cam_w = a.i("cam_w", 640), cam_h = a.i("cam_h", 480);
  double cam_fps = a.f("cam_fps", 30);
  if (files) {
    const std::string dir = a.s("images");
    DIR* d = opendir(dir.c_str());
    if (!d) die("cannot open --images " + dir);
    std::vector<std::string> names;
    while (dirent* e = readdir(d)) {
      std::string n = e->d_name;
      if (n.size() > 4 && (n.substr(n.size() - 4) == ".jpg" || n.substr(n.size() - 4) == ".png")) names.push_back(n);
    }
    closedir(d);
    std::sort(names.begin(), names.end());
    for (auto& n : names) items.push_back(Item{atoll(n.substr(0, n.size() - 4).c_str()), dir + "/" + n});
    const size_t n = (size_t)a.i("n", 20);
    if (n < items.size()) items.resize(n);
    if (items.empty()) die("no images under " + dir);
    for (auto& it : items) blobs.push_back(read_file(it.path));
    decode_jpeg(blobs[0].data(), blobs[0].size(), first);
    if (first.empty()) die("cannot decode " + items[0].path);
    printf("FILES %zu images from %s\n", items.size(), dir.c_str());
  } else {
    const std::string dev = a.s("cam", "/dev/video0");
    if (!cap.open(dev, cv::CAP_V4L2)) die("cannot open camera " + dev);
    const std::string fcc = a.s("cam_fourcc", "YUYV");
    if (fcc.size() == 4) cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc(fcc[0], fcc[1], fcc[2], fcc[3]));
    cap.set(cv::CAP_PROP_FRAME_WIDTH, cam_w);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, cam_h);
    cap.set(cv::CAP_PROP_FPS, cam_fps);
    for (int k = 0; k < 15; k++) cap.read(first);                    // auto exposure settles
    if (first.empty()) die("camera gives no frames");
    cam_w = first.cols;
    cam_h = first.rows;
    const int f4 = (int)cap.get(cv::CAP_PROP_FOURCC);
    printf("CAMERA %s %dx%d fourcc %c%c%c%c fps(set) %g fps(driver) %g backend %s\n", dev.c_str(), cam_w, cam_h, f4 & 255, (f4 >> 8) & 255,
           (f4 >> 16) & 255, (f4 >> 24) & 255, cam_fps, cap.get(cv::CAP_PROP_FPS), cap.getBackendName().c_str());
  }

  // ---- DPU graphs + engine (bench_cpp_g13 y26 path), first-run golden check on the first frame
  Y26Shared ys;
  Engine eng;
  XrtMem mem;
  std::vector<Worker> workers(nthreads);
  double eng_mhz = NAN;
  setup_y26(a, ys, eng, mem, workers, first, conf, max_det, eng_mhz);
  {                                                                  // warm-up of every worker (bench: 5 frames)
    std::vector<Det> out;
    for (auto& W : workers) {
      for (int k = 0; k < a.i("warmup", 5); k++) y26_frame(ys, W, first, conf, out);
      W.reset();
    }
  }
  std::string node, node_name;
  find_power_node(node, node_name);
  const double idle_W = idle_power(node);
  printf("POWER_NODE %s NAME %s IDLE_W %.3f\n", node.empty() ? "none" : node.c_str(), node_name.c_str(), idle_W);

  // ---- display and video
  const std::string win = "YOLO26s on Kria KV260";
  if (display) {
    cv::namedWindow(win, cv::WINDOW_NORMAL);
    if (a.i("fullscreen", 1)) cv::setWindowProperty(win, cv::WND_PROP_FULLSCREEN, cv::WINDOW_FULLSCREEN);
    cv::imshow(win, first);
    cv::waitKey(1);
  }
  VideoOut vout;
  if (!save.empty() && !vout.open(save, cam_w, cam_h, a.f("save_fps", 30), a.i("crf", 28), a.s("preset", "superfast")))
    die("cannot start ffmpeg for " + save);

  // ---- threaded pipeline: source -> N workers (each frame whole on one worker, as bench_cpp_g13) -> in-order output
  std::mutex qmu, dmu;
  std::condition_variable qcv, dcv;
  std::deque<Job> jobs;
  std::map<long, Done> done;
  std::atomic<long> accepted{0}, shown{0}, captured{0}, dropped{0};
  std::atomic<bool> feed_done{false};
  std::string werr;
  std::mutex emu;
  std::atomic<bool> failed{false};
  const long max_inflight = a.i("max_inflight", 2 * nthreads);

  auto worker = [&](int ti) {
    Worker& W = workers[ti];
    prctl(PR_SET_TIMERSLACK, 1000UL, 0, 0, 0);
    try {
      std::vector<Det> out;
      for (;;) {
        Job j;
        {
          std::unique_lock<std::mutex> lk(qmu);
          qcv.wait(lk, [&] { return !jobs.empty() || feed_done.load(); });
          if (jobs.empty()) break;
          j = std::move(jobs.front());
          jobs.pop_front();
        }
        double t0 = now();
        y26_frame(ys, W, j.img, conf, out);
        double t1 = now();
        Done r;
        r.seq = j.seq;
        r.id = j.id;
        r.t_cap = j.t_cap;
        r.t_inf = t1 - t0;
        for (auto& b : out)
          if (b.cls >= 0 && b.cls < 80 && keep_cls[b.cls]) r.dets.push_back(b);
        if (annotate) draw_dets(j.img, r.dets);
        r.img = j.img;
        {
          std::lock_guard<std::mutex> lk(dmu);
          done.emplace(r.seq, std::move(r));
        }
        dcv.notify_all();
      }
    } catch (const std::exception& e) {
      std::lock_guard<std::mutex> lk(emu);
      werr += std::string("worker ") + std::to_string(ti) + ": " + e.what() + "; ";
      failed.store(true);
      G_STOP.store(true);
    }
    dcv.notify_all();
  };

  auto push_job = [&](Job&& j) {
    {
      std::lock_guard<std::mutex> lk(qmu);
      jobs.push_back(std::move(j));
    }
    qcv.notify_one();
  };

  auto source = [&] {
    try {
      if (files) {
        for (size_t i = 0; i < items.size() && !G_STOP.load(); i++) {
          while (accepted.load() - shown.load() >= max_inflight && !G_STOP.load()) std::this_thread::sleep_for(std::chrono::microseconds(200));
          Job j;
          j.img = cv::Mat();
          decode_jpeg(blobs[i].data(), blobs[i].size(), j.img);       // the bench's decode path
          if (j.img.empty()) throw std::runtime_error("cannot decode " + items[i].path);
          j.id = items[i].id;
          j.t_cap = now();
          j.seq = accepted.load();
          captured++;
          accepted++;
          push_job(std::move(j));
        }
      } else {
        while (!G_STOP.load()) {
          cv::Mat f;
          if (!cap.read(f) || f.empty()) throw std::runtime_error("camera read failed");
          const double t = now();
          captured++;
          if (accepted.load() - shown.load() >= max_inflight) {     // pipeline full: newest frame skipped
            dropped++;
            continue;
          }
          Job j;
          j.img = f;
          j.t_cap = t;
          j.id = captured.load();
          j.seq = accepted.load();
          accepted++;
          push_job(std::move(j));
        }
      }
    } catch (const std::exception& e) {
      std::lock_guard<std::mutex> lk(emu);
      werr += std::string("source: ") + e.what() + "; ";
      failed.store(true);
      G_STOP.store(true);
    }
    {
      std::lock_guard<std::mutex> lk(qmu);
      feed_done.store(true);
    }
    qcv.notify_all();
    dcv.notify_all();
  };

  std::unique_ptr<PowerSampler> ps;
  if (!node.empty()) {
    ps.reset(new PowerSampler(node));
    ps->start();
  }
  stage("stream_begin");
  const double t_start = now();
  std::vector<std::thread> ths;
  for (int i = 0; i < nthreads; i++) ths.emplace_back(worker, i);
  std::thread src(source);

  std::vector<std::pair<long long, std::vector<Det>>> all_dets;       // file mode
  std::vector<double> t_disp, lat_ms, show_ms, inf_ms;
  std::deque<double> win1;                                            // display times of the last second
  long next = 0;
  bool quit_key = false;
  double fps_now = 0;
  for (;;) {
    Done r;
    {
      std::unique_lock<std::mutex> lk(dmu);
      dcv.wait_for(lk, std::chrono::milliseconds(100), [&] {
        return done.count(next) || (feed_done.load() && next >= accepted.load()) || failed.load();
      });
      if (failed.load()) break;
      auto it = done.find(next);
      if (it == done.end()) {
        if (feed_done.load() && next >= accepted.load()) break;
        if (seconds > 0 && now() - t_start >= seconds) G_STOP.store(true);
        continue;
      }
      r = std::move(it->second);
      done.erase(it);
    }
    next++;
    const double td = now();
    win1.push_back(td);
    while (!win1.empty() && td - win1.front() > 1.0) win1.pop_front();
    if (win1.size() >= 2) fps_now = (win1.size() - 1) / (win1.back() - win1.front());
    t_disp.push_back(td);
    lat_ms.push_back(1e3 * (td - r.t_cap));
    inf_ms.push_back(1e3 * r.t_inf);
    if (files) all_dets.emplace_back(r.id, r.dets);
    if (annotate) draw_hud(r.img, fps_now, lat_ms.back(), (int)r.dets.size());
    if (files && next == 1 && !annot_first.empty()) cv::imwrite(annot_first, r.img);
    if (display) {
      const double s0 = now();
      cv::imshow(win, r.img);
      int key = cv::waitKey(1) & 0xFF;
      show_ms.push_back(1e3 * (now() - s0));
      if (key == 'q' || key == 'Q' || key == 27) {
        quit_key = true;
        G_STOP.store(true);
      }
    }
    if (!save.empty()) vout.push(r.img, td);
    shown++;
    if (seconds > 0 && td - t_start >= seconds) G_STOP.store(true);
    if (!files && next % 30 == 0) {
      printf("LIVE t=%.1f s shown %ld fps %.2f latency %.1f ms dets %zu dropped %ld\n", td - t_start, next, fps_now, lat_ms.back(),
             r.dets.size(), dropped.load());
    }
  }
  G_STOP.store(true);
  src.join();
  for (auto& t : ths) t.join();
  const double wall = now() - t_start;
  double pw_mean = NAN, pw_peak = NAN;
  int pw_n = 0;
  if (ps) ps->stop(pw_mean, pw_peak, pw_n);
  if (failed.load()) die("pipeline failed: " + werr);
  const int vrc = vout.close();
  if (display) cv::destroyAllWindows();
  if (!files) cap.release();

  // ---- statistics: frames reaching the display per wall-clock second (first 2 s and the last partial second excluded)
  std::vector<double> per_sec;
  if (!t_disp.empty()) {
    const double t0 = t_disp.front();
    const int nsec = (int)std::floor(t_disp.back() - t0);
    std::vector<int> cnt(std::max(nsec, 0) + 1, 0);
    for (double t : t_disp) {
      int k = (int)std::floor(t - t0);
      if (k < (int)cnt.size()) cnt[k]++;
    }
    for (int k = 2; k < nsec; k++) per_sec.push_back(cnt[k]);
  }
  const double cap_rate = captured.load() / wall;
  printf("DEMO_RESULT input=%s threads=%d frames_shown=%ld wall=%.2f s fps_mean=%.2f fps_median_per_second=%.2f (n=%zu, min %.0f max %.0f) "
         "camera_fps=%.2f dropped=%ld latency_ms median=%.1f p90=%.1f infer_ms median=%.1f imshow_ms median=%.2f W idle=%.3f active=%.3f "
         "peak=%.3f samples=%d quit_key=%d\n", input.c_str(), nthreads, shown.load(), wall, shown.load() / wall, percentile(per_sec, 50),
         per_sec.size(), per_sec.empty() ? NAN : *std::min_element(per_sec.begin(), per_sec.end()),
         per_sec.empty() ? NAN : *std::max_element(per_sec.begin(), per_sec.end()), cap_rate, dropped.load(), percentile(lat_ms, 50),
         percentile(lat_ms, 90), percentile(inf_ms, 50), show_ms.empty() ? NAN : percentile(show_ms, 50), idle_W, pw_mean, pw_peak, pw_n,
         (int)quit_key);
  if (!save.empty())
    printf("VIDEO %s frames_written=%ld (30 fps slots) frames_received=%ld skipped_by_encoder_backlog=%ld ffmpeg_rc=%d\n", save.c_str(),
           vout.written, vout.got, vout.dropped, vrc);
  {
    const std::string pcsv = a.s("per_second_csv");
    if (!pcsv.empty()) {
      FILE* f = fopen(pcsv.c_str(), "w");
      if (f) {
        fprintf(f, "second,frames_shown\n");
        for (size_t k = 0; k < per_sec.size(); k++) fprintf(f, "%zu,%.0f\n", k + 2, per_sec[k]);
        fclose(f);
      }
    }
  }
  if (files) {                                                       // bench_cpp_g13 map JSON format, sorted by image id
    std::sort(all_dets.begin(), all_dets.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
    const std::string jp = a.s("dets_json");
    if (!jp.empty()) {
      FILE* f = fopen(jp.c_str(), "w");
      if (!f) die("cannot write " + jp);
      long nrows = 0;
      fputc('[', f);
      const char* sep = "";
      for (auto& d : all_dets)
        for (auto& b : d.second) {
          double x1 = b.x1, y1 = b.y1, x2 = b.x2, y2 = b.y2;
          fprintf(f, "%s{\"image_id\": %lld, \"category_id\": %d, \"bbox\": [%.3f, %.3f, %.3f, %.3f], \"score\": %.5f}", sep, d.first,
                  COCO80_TO_91[b.cls], x1, y1, x2 - x1, y2 - y1, (double)b.score);
          sep = ", ";
          nrows++;
        }
      fputc(']', f);
      fclose(f);
      printf("DEMO_DETS rows %ld images %zu -> %s\n", nrows, all_dets.size(), jp.c_str());
    }
  }
  printf("ENGINE_END runs %ld STATUS 0x%x ERR 0x%x\n", eng.runs, eng.rd(R_STATUS), eng.rd(R_ERR));
  stage("DEMO_DONE");
  printf("DEMO_DONE\n");
  fflush(stdout);
  _exit(0);
}
