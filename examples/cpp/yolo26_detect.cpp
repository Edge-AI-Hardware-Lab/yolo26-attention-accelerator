// yolo26_detect.cpp -- Object detection on the KV260 with YOLO26 / YOLO11 for images, video files, USB and IP cameras (C++ version of examples 1 to 5).
// yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
#define main l3_bench_main_unused
#include "bench_cpp_l3.cpp"
#undef main

#include <csignal>
#include <opencv2/highgui.hpp>
#include <opencv2/videoio.hpp>

static std::atomic<bool> G_STOP{false};
static void on_signal(int) { G_STOP.store(true); }

static const char* HELP =
    "usage: sudo bash cpp/detect.sh --source <input> [options]\n"
    "  --source S        image file, folder of images, video file, /dev/videoN (USB camera), or rtsp:// http:// URL\n"
    "  --model M         model name from common/models.txt (default yolo26s); --list_models prints them\n"
    "  --conf C          keep boxes with score >= C (default 0.25)\n"
    "  --classes LIST    only these classes, names or ids, comma separated (default all), e.g. person,car\n"
    "  --threads N       worker threads, each runs whole frames (default 4; 4 to 6 is fastest)\n"
    "  --output DIR      where images / video / detections.json go (default yolo26_out)\n"
    "  --show 0|1        live window on the monitor (default 1 for camera and stream, 0 for images and video)\n"
    "  --save_images 0|1 annotated images (images input, default 1)     --json 0|1  detections.json (default 1)\n"
    "  --save_video 0|1  video input: write the annotated MP4 (default 1)\n"
    "  --record 0|1      camera / stream: also write an MP4 (default 0)  --seconds N  stop after N seconds\n"
    "  --max_frames N    stop after N frames                            --hud 0|1   FPS text on the frames\n"
    "  --cam_w/--cam_h/--cam_fps  USB camera mode (default 640 480 30)   --rtsp_tcp 0|1 RTSP over TCP (default 1)\n"
    "  --reconnect N     stream: reopen up to N times after a read error (default 5)\n"
    "  --coco_json FILE  images input: detections in COCO results format (for scoring with pycocotools)\n";

// ------------------------------------------------------------------------------------------------ small helpers
static std::string trim(std::string s) {
  while (!s.empty() && isspace((unsigned char)s.back())) s.pop_back();
  size_t i = 0;
  while (i < s.size() && isspace((unsigned char)s[i])) i++;
  return s.substr(i);
}
static bool is_dir(const std::string& p) {
  struct stat st;
  return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}
static std::string base_name(const std::string& p) {
  size_t k = p.find_last_of('/');
  return k == std::string::npos ? p : p.substr(k + 1);
}
static std::string dir_name(const std::string& p) {
  size_t k = p.find_last_of('/');
  return k == std::string::npos ? "." : p.substr(0, k);
}
static std::string stem(const std::string& p) {
  std::string b = base_name(p);
  size_t k = b.find_last_of('.');
  return k == std::string::npos ? b : b.substr(0, k);
}
static std::string lower_ext(const std::string& p) {
  std::string b = base_name(p);
  size_t k = b.find_last_of('.');
  std::string e = k == std::string::npos ? "" : b.substr(k);
  for (auto& c : e) c = (char)tolower((unsigned char)c);
  return e;
}
static bool is_image_ext(const std::string& e) { return e == ".jpg" || e == ".jpeg" || e == ".png" || e == ".bmp"; }
static std::string json_esc(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    if ((unsigned char)c < 0x20) continue;
    o += c;
  }
  return o;
}

// ------------------------------------------------------------------------------------------------ model table
struct ModelSpec {
  std::string name, family, names_file;
  std::vector<std::string> graphs;
};

static std::vector<ModelSpec> read_models(const std::string& path) {
  std::ifstream f(path);
  if (!f) die("cannot read the model list " + path);
  std::vector<ModelSpec> v;
  std::string line;
  while (std::getline(f, line)) {
    size_t h = line.find('#');
    if (h != std::string::npos) line = line.substr(0, h);
    std::stringstream ss(line);
    ModelSpec m;
    if (!(ss >> m.name)) continue;
    if (!(ss >> m.family >> m.names_file)) die("models file: incomplete line for " + m.name);
    std::string g;
    while (ss >> g) m.graphs.push_back(g);
    const size_t want = m.family == "y26" ? 3 : m.family == "y26l" ? 4 : m.family == "y11" ? 2 : 0;
    if (!want) die("models file: unknown family '" + m.family + "' for " + m.name + " (y26, y26l or y11)");
    if (m.graphs.size() != want) die("models file: " + m.name + " needs " + std::to_string(want) + " graphs");
    v.push_back(m);
  }
  return v;
}

static std::vector<std::string> read_names(const std::string& path) {
  std::ifstream f(path);
  if (!f) die("cannot read the class-name file " + path);
  std::vector<std::string> v;
  std::string line;
  while (std::getline(f, line)) {
    line = trim(line);
    if (!line.empty()) v.push_back(line);
  }
  if (v.empty()) die("no class names in " + path);
  return v;
}

static std::vector<int> parse_classes(const std::string& s, const std::vector<std::string>& names) {
  std::vector<int> v;
  if (s.empty()) return v;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    tok = trim(tok);
    if (tok.empty()) continue;
    int id = -1;
    if (std::all_of(tok.begin(), tok.end(), ::isdigit)) {
      id = atoi(tok.c_str());
    } else {
      for (size_t c = 0; c < names.size(); c++)
        if (tok == names[c]) id = (int)c;
    }
    if (id < 0 || id >= (int)names.size()) die("--classes: unknown class '" + tok + "' (a name from the class-name file or an id)");
    v.push_back(id);
  }
  return v;
}

// ------------------------------------------------------------------------------------------------ drawing
static cv::Scalar class_color(int c) {                               // fixed BGR palette, 20 colours cycled
  static const int P[20][3] = {{56, 56, 255},  {151, 157, 255}, {31, 112, 255}, {29, 178, 255}, {49, 210, 207},
                               {10, 249, 72},  {23, 204, 146},  {134, 219, 61}, {52, 147, 26},  {187, 212, 0},
                               {168, 153, 44}, {255, 194, 0},   {147, 69, 52},  {255, 115, 100}, {236, 24, 0},
                               {255, 56, 132}, {133, 0, 82},    {255, 56, 203}, {200, 149, 255}, {199, 55, 255}};
  const int* p = P[((c % 20) + 20) % 20];
  return cv::Scalar(p[0], p[1], p[2]);
}

static void draw_dets(cv::Mat& img, const std::vector<Det>& d, const std::vector<std::string>& names) {
  const int th = std::max(1, (int)std::lround(img.cols / 320.0));
  const double fs = std::max(0.35, 0.45 * img.cols / 640.0);
  for (const Det& b : d) {
    const cv::Scalar col = class_color(b.cls);
    cv::Point p1((int)std::lround(b.x1), (int)std::lround(b.y1)), p2((int)std::lround(b.x2), (int)std::lround(b.y2));
    cv::rectangle(img, p1, p2, col, th, cv::LINE_AA);
    char lab[96];
    snprintf(lab, sizeof lab, "%s %.2f", (b.cls >= 0 && b.cls < (int)names.size()) ? names[b.cls].c_str() : "?", (double)b.score);
    int base = 0;
    cv::Size ts = cv::getTextSize(lab, cv::FONT_HERSHEY_SIMPLEX, fs, 1, &base);
    int ty = p1.y - 3 >= ts.height + 2 ? p1.y - 3 : p1.y + ts.height + 3;
    int tx = std::max(0, std::min(p1.x, img.cols - ts.width - 2));
    cv::rectangle(img, cv::Point(tx, ty - ts.height - 3), cv::Point(tx + ts.width + 2, ty + 2), col, cv::FILLED);
    cv::putText(img, lab, cv::Point(tx + 1, ty - 1), cv::FONT_HERSHEY_SIMPLEX, fs, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
  }
}

static void draw_hud(cv::Mat& img, double fps, int ndet, const std::string& caption) {
  const double s = std::max(0.6, img.cols / 640.0);
  char t[96];
  snprintf(t, sizeof t, "FPS %.1f  |  %d objects", fps, ndet);
  int base = 0;
  cv::Size ts = cv::getTextSize(t, cv::FONT_HERSHEY_SIMPLEX, 0.7 * s, 2, &base);
  cv::rectangle(img, cv::Point(0, 0), cv::Point(ts.width + (int)(14 * s), ts.height + (int)(16 * s)), cv::Scalar(0, 0, 0), cv::FILLED);
  cv::putText(img, t, cv::Point((int)(7 * s), ts.height + (int)(8 * s)), cv::FONT_HERSHEY_SIMPLEX, 0.7 * s, cv::Scalar(0, 255, 0), 2,
              cv::LINE_AA);
  const int bh = (int)(20 * s);
  if (img.rows > 3 * bh) {
    cv::Mat bar = img(cv::Rect(0, img.rows - bh, img.cols, bh));
    bar *= 0.35;                                                     // darkened strip under the caption
    cv::putText(img, caption, cv::Point((int)(6 * s), img.rows - (int)(6 * s)), cv::FONT_HERSHEY_SIMPLEX, 0.43 * s,
                cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
  }
}

// ------------------------------------------------------------------------------------------------ video writer
// Annotated frames go to ffmpeg (H.264) as raw BGR on a pipe.
//   realtime 0 (video file input): every frame is written once, at the input's frame rate, so the output has the
//              same frames and the same duration as the input.
//   realtime 1 (camera / stream): constant frame rate on the wall clock; each slot holds the frame that was on the
//              screen at that time (frames repeated or skipped, never re-timed), so the clip plays in real time.
struct VideoOut {
  FILE* ff = nullptr;
  std::thread th;
  std::mutex mu;
  std::condition_variable cv;
  std::deque<std::pair<cv::Mat, double>> q;
  bool closing = false, realtime = false;
  double fps = 30;
  long written = 0, got = 0, skipped = 0;
  bool open(const std::string& path, int w, int h, double rate, bool rt) {
    fps = rate;
    realtime = rt;
    char cmd[1200];
    snprintf(cmd, sizeof cmd,
             "/usr/bin/ffmpeg -hide_banner -loglevel error -y -f rawvideo -pix_fmt bgr24 -s %dx%d -r %g -i - -an -c:v libx264 "
             "-preset superfast -crf 26 -threads 2 -pix_fmt yuv420p -movflags +faststart '%s'",
             w, h, rate, path.c_str());
    ff = popen(cmd, "w");
    if (!ff) return false;
    th = std::thread([this] { loop(); });
    return true;
  }
  void push(const cv::Mat& m, double t) {                           // returns at once; the encoder runs in its thread
    std::unique_lock<std::mutex> lk(mu);
    got++;
    if (realtime && q.size() > 60) {                                 // encoder 2 s behind: skip (the slot repeats a frame)
      skipped++;
      return;
    }
    if (!realtime) cv.wait(lk, [&] { return q.size() < 30; });       // file input: never drop, wait for the encoder
    q.emplace_back(m.clone(), t);
    cv.notify_all();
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
        cv.notify_all();
      }
      if (!realtime) {
        put(it.first);
        continue;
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
    if (realtime && !prev.empty())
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
      cv.notify_all();
    }
    if (th.joinable()) th.join();
    int rc = pclose(ff);
    ff = nullptr;
    return rc;
  }
};

// ------------------------------------------------------------------------------------------------ pipeline setup
// The y26 / y11 / y26l branch of bench_cpp_l3's main(), attention on the engine only (attn_kind 0), arithmetic unchanged.
static void setup_split(const Args& a, const ModelSpec& ms, const std::vector<std::string>& g, int nc, Y26Shared& ys, Engine& eng,
                        XrtMem& mem, std::vector<Worker>& workers, const cv::Mat& img0, double conf, int max_det, double& eng_mhz) {
  const std::string& family = ms.family;
  const double fclk0 = a.f("fclk0_read", NAN);
  const bool y11 = family == "y11";
  const bool l3 = family == "y26l";
  ys.y11 = y11;
  ys.l3 = l3;
  ys.nblk = y11 ? 1 : (l3 ? 3 : 2);
  ys.cpu_attn = false;
  ys.attn_kind = 0;
  ys.attn_threads = 1;
  G_Y11 = y11;
  // graph files: y26 A B C | y26l A B1 B2 C | y11 A B
  ys.A.load(g[0]);
  ys.B.load(l3 ? g[2] : g[1]);                                       // y26l: B = SegB2
  if (!y11) ys.C.load(l3 ? g[3] : g[2]);
  if (l3) ys.B1.load(g[1]);
  {
    auto r1 = ys.A.runner();
    auto r2 = ys.B.runner();
    ys.A.bind(r1.get());
    ys.B.bind(r2.get());
    if (l3) {
      auto r4 = ys.B1.runner();
      ys.B1.bind(r4.get());
    }
    if (!y11) {
      auto r3 = ys.C.runner();
      ys.C.bind(r3.get());
    }
  }
  ys.A.bind_roles();
  ys.B.bind_roles();
  if (!y11) ys.C.bind_roles();
  if (l3) ys.B1.bind_roles();
  ys.A.describe("SegA");
  if (l3) ys.B1.describe("SegB1");
  ys.B.describe(l3 ? "SegB2" : "SegB");
  if (!y11) ys.C.describe("SegC");
  Graph &A = ys.A, &B = ys.B, &C = ys.C;
  const int n_skip = (int)A.taps.size() - 1;
  if (y11) {
    if ((int)B.in_pos.size() != 4 + n_skip || !B.taps.empty() || A.qkv.size() != 1 || !B.qkv.empty() || B.head.size() != 6)
      die("unexpected y11 split-graph layout");
  } else if ((int)B.in_pos.size() != 4 + n_skip || C.in_pos.size() != 5 || B.taps.size() != 2 || A.qkv.size() != 1 ||
             B.qkv.size() != 1) {
    die("unexpected split-graph layout (is the family in models.txt right?)");
  }
  if (l3 && (ys.B1.in_pos.size() != 3 || ys.B1.taps.size() != 1 || ys.B1.qkv.size() != 1 || !ys.B1.head.empty()))
    die("unexpected SegB1 layout (expected inputs o, v, x and outputs x1 tap + qkv)");
  Model& m = ys.model;
  m.family = family;
  m.size = A.in[0].shape[1];
  m.nc = nc;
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
  printf("INPUT (1, %d, %d, 3) fix_point %d, classes %d\n", m.size, m.size, m.in_fp, m.nc);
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
  add(ys.glueA, A, ta, 0, ca, B, B.in_pos[2]);                      // a
  if (l3) {                                                          // b -> SegB1 input 2; x1 (SegB1 tap) -> SegB2 input 3
    Graph& B1 = ys.B1;
    add(ys.glueA1, A, ta, ca, ca, B1, B1.in_pos[2]);
    add(ys.glueB1, B1, B1.taps[0], 0, B1.out[B1.taps[0]].shape[3], B, B.in_pos[3]);
  } else {
    add(ys.glueA, A, ta, ca, ca, B, B.in_pos[3]);                   // b
  }
  for (int k = 0; k < n_skip; k++) add(ys.glueA, A, A.taps[k], 0, A.out[A.taps[k]].shape[3], B, B.in_pos[4 + k]);
  if (!y11) {
    const int tb = B.taps[0], cb = B.out[tb].shape[3] / 2;
    add(ys.glueB, B, B.taps[1], 0, B.out[B.taps[1]].shape[3], C, C.in_pos[2]);
    add(ys.glueB, B, tb, 0, cb, C, C.in_pos[3]);
    add(ys.glueB, B, tb, cb, cb, C, C.in_pos[4]);
  }
  for (auto* ops : {&ys.glueA, &ys.glueB, &ys.glueA1, &ys.glueB1})
    for (auto& op : *ops) op.aliased = op.d == 0 && op.cn == op.src_c;   // whole tensor, same fix_point: no copy
  for (int p : B.head) ys.head_info.push_back(B.out[p]);
  if (!y11)
    for (int p : C.head) ys.head_info.push_back(C.out[p]);
  stage("engine_open");
  eng_mhz = a.f("eng_mhz", 150.0) * (std::isnan(fclk0) ? 100.0 : fclk0) / 100.0;
  eng.open_regs(eng_mhz, true);
  eng.overshoot_s = 60e-6;
  mem.open_dev((unsigned)a.i("xrt_memidx", 0));
  ys.eng = &eng;
  ys.mem = &mem;
  ys.overlap = true;
  for (int k = 0; k < ys.nblk; k++) {
    Graph& P = prod_g(ys, k);
    Graph& Q = cons_g(ys, k);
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
  for (size_t i = 0; i < workers.size(); i++) y26_setup_worker(ys, workers[i]);
  for (int k = 0; k < ys.nblk; k++) eng.configure_checked(workers[0].blk[k].job);
  // first frame: every engine block against the integer reference model (and the check must be able to fail)
  Worker& W = workers[0];
  W.reset();
  std::vector<Det> out;
  y26_frame(ys, W, img0, conf, out);
  for (int k = 0; k < ys.nblk; k++) {
    long nb, od, vd;
    bool ok;
    golden_check(ys, W, k, nb, od, vd, ok);
    double cyc = W.t[T_CYCK[k]];
    printf("ENGINE_CHECK block%d %.4f ms at %.1f MHz, output equal to the reference model: %s\n", k + 1, cyc / (eng_mhz * 1e3), eng_mhz,
           (od || vd || !ok) ? "NO" : "yes");
    if (od || vd || !ok) die("first engine run differs from the reference model");
    golden_check(ys, W, k, nb, od, vd, ok, true);
    if (od != 1 || ok) die("engine check did not report a perturbed byte");
  }
  W.reset();
}

// ------------------------------------------------------------------------------------------------ frames
struct FrameJob {
  long seq = 0;
  long long id = 0;                                                  // images: COCO-style image id
  std::string name;                                                  // images: file name
  cv::Mat img;
  double t_cap = 0, t_video = 0;
};

struct FrameDone {
  long seq = 0;
  long long id = 0;
  std::string name;
  cv::Mat img;
  int w = 0, h = 0;
  std::vector<Det> dets;
  double t_cap = 0, t_inf = 0, t_video = 0;
};

enum SrcKind { SRC_IMAGES, SRC_VIDEO, SRC_CAMERA, SRC_STREAM };

// ------------------------------------------------------------------------------------------------ main
int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  signal(SIGINT, on_signal);
  signal(SIGTERM, on_signal);
  signal(SIGPIPE, SIG_IGN);
  Args a;
  a.parse(argc, argv);
  if (a.kv.count("help") || a.kv.count("h")) {
    fputs(HELP, stdout);
    _exit(0);
  }
  // ---- model
  const std::string models_file = a.s("models_file", "common/models.txt");
  const std::string models_dir = a.s("models_dir", "/home/ubuntu/yolo26_amd/xm");
  const std::vector<ModelSpec> table = read_models(models_file);
  if (a.kv.count("list_models")) {
    for (auto& m : table) printf("%-12s family %-4s classes %-10s graphs %zu\n", m.name.c_str(), m.family.c_str(), m.names_file.c_str(), m.graphs.size());
    _exit(0);
  }
  const std::string model_name = a.s("model", "yolo26s");
  const ModelSpec* ms = nullptr;
  for (auto& m : table)
    if (m.name == model_name) ms = &m;
  if (!ms) {
    std::string all;
    for (auto& m : table) all += " " + m.name;
    die("unknown --model " + model_name + "; models in " + models_file + ":" + all);
  }
  std::vector<std::string> gpaths;
  for (auto& g : ms->graphs) {
    std::string p = g[0] == '/' ? g : models_dir + "/" + g;
    if (!file_exists(p)) die("model file not found: " + p);
    gpaths.push_back(p);
  }
  const std::string names_path = ms->names_file[0] == '/' ? ms->names_file : dir_name(models_file) + "/" + ms->names_file;
  const std::vector<std::string> names = read_names(names_path);
  const int nc = (int)names.size();

  // ---- options
  const double conf = a.f("conf", 0.25);
  const int max_det = a.i("max_det", 300);
  const int nthreads = std::max(1, a.i("threads", 4));
  const std::vector<int> cls = parse_classes(a.s("classes"), names);
  std::vector<bool> keep_cls(nc, cls.empty());
  for (int c : cls) keep_cls[c] = true;
  G_EXACT_UNLB = a.i("exact_unletterbox", 0) != 0;
  G_TURBO = true;
  cv::setNumThreads(1);                                              // as the benchmark: the worker threads do the work
  const std::string source = a.s("source");
  if (source.empty()) {
    fputs(HELP, stdout);
    die("--source is missing");
  }
  SrcKind kind;
  if (source.rfind("rtsp://", 0) == 0 || source.rfind("rtsps://", 0) == 0 || source.rfind("http://", 0) == 0 ||
      source.rfind("https://", 0) == 0 || source.rfind("rtmp://", 0) == 0 || source.rfind("udp://", 0) == 0 ||
      source.rfind("tcp://", 0) == 0)
    kind = SRC_STREAM;
  else if (source.rfind("/dev/video", 0) == 0 || (!source.empty() && std::all_of(source.begin(), source.end(), ::isdigit)))
    kind = SRC_CAMERA;
  else if (is_dir(source) || is_image_ext(lower_ext(source)))
    kind = SRC_IMAGES;
  else if (file_exists(source))
    kind = SRC_VIDEO;
  else
    die("--source " + source + ": no such file, folder, camera or URL");
  const bool live = kind == SRC_CAMERA || kind == SRC_STREAM;
  const bool show = a.i("show", live ? 1 : 0) != 0;
  const bool hud = a.i("hud", kind == SRC_IMAGES ? 0 : 1) != 0;
  const bool want_json = a.i("json", live ? 0 : 1) != 0;
  const bool save_images = kind == SRC_IMAGES && a.i("save_images", 1) != 0;
  const bool record = (kind == SRC_VIDEO) ? a.i("save_video", 1) != 0 : (live && a.i("record", 0) != 0);
  const double seconds = a.f("seconds", 0);
  const long max_frames = a.i("max_frames", 0);
  const std::string out_dir = a.s("output", "yolo26_out");
  const std::string coco_json = a.s("coco_json");
  if (want_json || save_images || record)
    if (system(("mkdir -p '" + out_dir + "'").c_str()) != 0) die("cannot create " + out_dir);
  std::string caption = ms->name + " on Kria KV260, attention on the FPGA engine";
  printf("YOLO26_DETECT model=%s family=%s classes=%d source=%s threads=%d conf=%g output=%s\n", ms->name.c_str(), ms->family.c_str(), nc,
         source.c_str(), nthreads, conf, out_dir.c_str());

  // ---- input
  struct InFile {
    long long id;
    std::string path;
  };
  std::vector<InFile> files;
  cv::VideoCapture cap;
  cv::Mat first;
  double src_fps = 30;
  auto open_stream = [&]() -> bool {
    if (source.rfind("rtsp", 0) == 0 && a.i("rtsp_tcp", 1)) setenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp", 0);   // a value you set yourself wins
    if (cap.open(source, cv::CAP_FFMPEG)) return true;
    return cap.open(source, cv::CAP_ANY);
  };
  if (kind == SRC_IMAGES) {
    std::vector<std::string> paths;
    if (is_dir(source)) {
      DIR* d = opendir(source.c_str());
      if (!d) die("cannot open folder " + source);
      while (dirent* e = readdir(d)) {
        std::string n = e->d_name;
        if (is_image_ext(lower_ext(n))) paths.push_back(n);
      }
      closedir(d);
      std::sort(paths.begin(), paths.end());
      for (auto& n : paths) n = source + "/" + n;
    } else {
      paths.push_back(source);
    }
    if (paths.empty()) die("no .jpg / .png / .bmp images in " + source);
    bool numeric = true;                                             // COCO names are their image ids
    for (auto& p : paths) {
      std::string s = stem(p);
      if (s.empty() || !std::all_of(s.begin(), s.end(), ::isdigit)) numeric = false;
    }
    for (size_t i = 0; i < paths.size(); i++) files.push_back(InFile{numeric ? atoll(stem(paths[i]).c_str()) : (long long)i + 1, paths[i]});
    if (max_frames > 0 && (size_t)max_frames < files.size()) files.resize(max_frames);
    std::vector<uint8_t> b = read_file(files[0].path);
    decode_jpeg(b.data(), b.size(), first);
    if (first.empty()) die("cannot decode " + files[0].path);
    printf("INPUT %zu image(s) from %s\n", files.size(), source.c_str());
  } else if (kind == SRC_VIDEO) {
    if (!cap.open(source, cv::CAP_FFMPEG) && !cap.open(source, cv::CAP_ANY)) die("cannot open video " + source);
    if (!cap.read(first) || first.empty()) die("video gives no frames: " + source);
    src_fps = cap.get(cv::CAP_PROP_FPS);
    if (!(src_fps > 1 && src_fps < 240)) src_fps = 30;
    printf("INPUT video %s %dx%d %.2f fps, %.0f frames (backend %s)\n", source.c_str(), first.cols, first.rows, src_fps,
           cap.get(cv::CAP_PROP_FRAME_COUNT), cap.getBackendName().c_str());
  } else if (kind == SRC_CAMERA) {
    const std::string dev = std::all_of(source.begin(), source.end(), ::isdigit) ? "/dev/video" + source : source;
    if (!cap.open(dev, cv::CAP_V4L2)) die("cannot open camera " + dev + " (is it plugged in? try: v4l2-ctl --list-devices)");
    const std::string fcc = a.s("cam_fourcc", "YUYV");
    if (fcc.size() == 4) cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc(fcc[0], fcc[1], fcc[2], fcc[3]));
    cap.set(cv::CAP_PROP_FRAME_WIDTH, a.i("cam_w", 640));
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, a.i("cam_h", 480));
    cap.set(cv::CAP_PROP_FPS, a.f("cam_fps", 30));
    for (int k = 0; k < 15; k++) cap.read(first);                    // auto exposure settles
    if (first.empty()) die("camera gives no frames: " + dev);
    src_fps = cap.get(cv::CAP_PROP_FPS) > 1 ? cap.get(cv::CAP_PROP_FPS) : 30;
    printf("INPUT camera %s %dx%d %.0f fps\n", dev.c_str(), first.cols, first.rows, src_fps);
  } else {
    if (!open_stream()) die("cannot open stream " + source + " (check the URL, user/password and network)");
    for (int k = 0; k < 50 && first.empty(); k++) cap.read(first);
    if (first.empty()) die("stream gives no frames: " + source);
    src_fps = cap.get(cv::CAP_PROP_FPS);
    if (!(src_fps > 1 && src_fps < 240)) src_fps = 30;
    printf("INPUT stream %s %dx%d (backend %s)\n", source.c_str(), first.cols, first.rows, cap.getBackendName().c_str());
  }

  // ---- DPU graphs + engine, checked on the first frame
  Y26Shared ys;
  Engine eng;
  XrtMem mem;
  std::vector<Worker> workers(nthreads);
  double eng_mhz = NAN;
  setup_split(a, *ms, gpaths, nc, ys, eng, mem, workers, first, conf, max_det, eng_mhz);
  {
    std::vector<Det> out;
    for (auto& W : workers) {
      for (int k = 0; k < 2; k++) y26_frame(ys, W, first, conf, out);
      W.reset();
    }
  }
  printf("READY model %s, %d worker threads, engine %.1f MHz\n", ms->name.c_str(), nthreads, eng_mhz);

  // ---- display and video output
  const std::string win = ms->name + " on Kria KV260 (q to quit)";
  if (show) {
    const bool fs = a.i("fullscreen", 0) != 0;
    cv::namedWindow(win, fs ? cv::WINDOW_NORMAL : cv::WINDOW_AUTOSIZE);
    if (fs) cv::setWindowProperty(win, cv::WND_PROP_FULLSCREEN, cv::WINDOW_FULLSCREEN);
    cv::imshow(win, first);
    cv::waitKey(1);
  }
  VideoOut vout;
  std::string video_path;
  if (record) {
    video_path = out_dir + "/" + (kind == SRC_VIDEO ? stem(source) : std::string(kind == SRC_CAMERA ? "camera" : "stream")) + "_" +
                 ms->name + ".mp4";
    if (!vout.open(video_path, first.cols, first.rows, kind == SRC_VIDEO ? src_fps : 30.0, kind != SRC_VIDEO))
      die("cannot start ffmpeg for " + video_path);
  }

  // ---- threaded pipeline: source -> N workers (each frame whole on one worker) -> frames in input order
  std::mutex qmu, dmu, emu;
  std::condition_variable qcv, dcv;
  std::deque<FrameJob> jobs;
  std::map<long, FrameDone> done;
  std::atomic<long> accepted{0}, shown{0}, captured{0}, dropped{0};
  std::atomic<bool> feed_done{false}, failed{false};
  std::string werr;
  const long max_inflight = std::max(2, 2 * nthreads);
  const bool annotate = save_images || record || show;

  auto worker = [&](int ti) {
    Worker& W = workers[ti];
    prctl(PR_SET_TIMERSLACK, 1000UL, 0, 0, 0);
    try {
      std::vector<Det> out;
      for (;;) {
        FrameJob j;
        {
          std::unique_lock<std::mutex> lk(qmu);
          qcv.wait(lk, [&] { return !jobs.empty() || feed_done.load(); });
          if (jobs.empty()) break;
          j = std::move(jobs.front());
          jobs.pop_front();
        }
        const double t0 = now();
        y26_frame(ys, W, j.img, conf, out);
        FrameDone r;
        r.t_inf = now() - t0;
        r.seq = j.seq;
        r.id = j.id;
        r.name = j.name;
        r.t_cap = j.t_cap;
        r.t_video = j.t_video;
        r.w = j.img.cols;
        r.h = j.img.rows;
        for (auto& b : out)
          if (b.cls >= 0 && b.cls < nc && keep_cls[b.cls]) r.dets.push_back(b);
        if (annotate) draw_dets(j.img, r.dets, names);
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

  auto push_job = [&](FrameJob&& j) {
    {
      std::lock_guard<std::mutex> lk(qmu);
      jobs.push_back(std::move(j));
    }
    qcv.notify_one();
  };
  auto wait_room = [&] {                                             // files and video: never drop, wait for a free slot
    while (accepted.load() - shown.load() >= max_inflight && !G_STOP.load()) std::this_thread::sleep_for(std::chrono::microseconds(200));
  };

  auto source_loop = [&] {
    try {
      if (kind == SRC_IMAGES) {
        for (size_t i = 0; i < files.size() && !G_STOP.load(); i++) {
          wait_room();
          FrameJob j;
          std::vector<uint8_t> b = read_file(files[i].path);
          decode_jpeg(b.data(), b.size(), j.img);                    // the benchmark's decode path (libjpeg-turbo, else OpenCV)
          if (j.img.empty()) throw std::runtime_error("cannot decode " + files[i].path);
          j.id = files[i].id;
          j.name = base_name(files[i].path);
          j.t_cap = now();
          j.seq = accepted.load();
          captured++;
          accepted++;
          push_job(std::move(j));
        }
      } else if (kind == SRC_VIDEO) {
        long k = 0;
        cv::Mat f;
        while (!G_STOP.load() && (max_frames <= 0 || k < max_frames)) {
          if (k > 0 && (!cap.read(f) || f.empty())) break;           // end of the file
          wait_room();
          FrameJob j;
          j.img = k == 0 ? first.clone() : f.clone();
          j.t_cap = now();
          j.t_video = k / src_fps;
          j.id = k;
          j.seq = accepted.load();
          captured++;
          accepted++;
          push_job(std::move(j));
          k++;
        }
      } else {
        int reconnect = a.i("reconnect", 5);
        while (!G_STOP.load()) {
          cv::Mat f;
          if (!cap.read(f) || f.empty()) {
            if (kind == SRC_STREAM && reconnect-- > 0) {
              printf("STREAM read failed, reconnecting (%d tries left)\n", reconnect);
              cap.release();
              std::this_thread::sleep_for(std::chrono::seconds(1));
              open_stream();
              continue;
            }
            throw std::runtime_error(kind == SRC_STREAM ? "stream ended or failed" : "camera read failed");
          }
          const double t = now();
          captured++;
          if (accepted.load() - shown.load() >= max_inflight) {     // live input: the pipeline is full, this frame is skipped
            dropped++;
            continue;
          }
          FrameJob j;
          j.img = f;
          j.t_cap = t;
          j.id = captured.load();
          j.seq = accepted.load();
          accepted++;
          push_job(std::move(j));
          if (max_frames > 0 && accepted.load() >= max_frames) break;
        }
      }
    } catch (const std::exception& e) {
      std::lock_guard<std::mutex> lk(emu);
      werr += std::string("input: ") + e.what() + "; ";
      if (!live || accepted.load() == 0) failed.store(true);         // a live source that stops after frames: normal end
    }
    {
      std::lock_guard<std::mutex> lk(qmu);
      feed_done.store(true);
    }
    qcv.notify_all();
    dcv.notify_all();
  };

  stage("stream_begin");
  const double t_start = now();
  std::vector<std::thread> ths;
  for (int i = 0; i < nthreads; i++) ths.emplace_back(worker, i);
  std::thread src(source_loop);

  std::vector<std::pair<long long, std::vector<Det>>> coco_rows;    // images: for --coco_json
  std::string json_body;                                             // detections.json entries
  long json_n = 0, total_dets = 0;
  std::vector<double> lat_ms, inf_ms, t_disp;
  std::deque<double> win1;
  long next = 0;
  double fps_now = 0;
  bool quit_key = false;
  for (;;) {
    FrameDone r;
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
    total_dets += (long)r.dets.size();
    if (hud && annotate) draw_hud(r.img, fps_now, (int)r.dets.size(), caption);
    if (save_images) {
      std::string e = lower_ext(r.name);
      std::string op = out_dir + "/" + (e == ".png" || e == ".jpg" || e == ".jpeg" ? r.name : stem(r.name) + ".jpg");
      if (!cv::imwrite(op, r.img)) printf("WARNING cannot write %s\n", op.c_str());
    }
    if (kind == SRC_IMAGES && !coco_json.empty()) coco_rows.emplace_back(r.id, r.dets);
    if (want_json) {
      char head[512];
      if (kind == SRC_IMAGES)
        snprintf(head, sizeof head, "{\"image\": \"%s\", \"width\": %d, \"height\": %d, \"detections\": [", json_esc(r.name).c_str(), r.w, r.h);
      else if (kind == SRC_VIDEO)
        snprintf(head, sizeof head, "{\"frame\": %lld, \"time_s\": %.3f, \"width\": %d, \"height\": %d, \"detections\": [", r.id, r.t_video, r.w,
                 r.h);
      else
        snprintf(head, sizeof head, "{\"frame\": %ld, \"time_s\": %.3f, \"width\": %d, \"height\": %d, \"detections\": [", next - 1,
                 td - t_start, r.w, r.h);
      json_body += std::string(json_n ? ",\n " : "") + head;
      for (size_t k = 0; k < r.dets.size(); k++) {
        const Det& b = r.dets[k];
        char row[256];
        snprintf(row, sizeof row, "%s{\"class_id\": %d, \"class\": \"%s\", \"score\": %.5f, \"box_xyxy\": [%.2f, %.2f, %.2f, %.2f]}",
                 k ? ", " : "", b.cls, json_esc(names[b.cls]).c_str(), (double)b.score, (double)b.x1, (double)b.y1, (double)b.x2, (double)b.y2);
        json_body += row;
      }
      json_body += "]}";
      json_n++;
    }
    if (show) {
      cv::imshow(win, r.img);
      int key = cv::waitKey(1) & 0xFF;
      if (key == 'q' || key == 'Q' || key == 27) {
        quit_key = true;
        G_STOP.store(true);
      }
    }
    if (record) vout.push(r.img, td);
    shown++;
    if (seconds > 0 && td - t_start >= seconds) G_STOP.store(true);
    if ((live || kind == SRC_VIDEO) && next % 30 == 0)
      printf("PROGRESS %.1f s: %ld frames, %.1f FPS, %zu objects in the last frame%s\n", td - t_start, next, fps_now, r.dets.size(),
             live ? (", skipped " + std::to_string(dropped.load())).c_str() : "");
  }
  G_STOP.store(true);
  src.join();
  for (auto& t : ths) t.join();
  const double wall = now() - t_start;
  if (failed.load()) die("stopped: " + werr);
  const int vrc = vout.close();
  if (show) cv::destroyAllWindows();
  if (cap.isOpened()) cap.release();

  // ---- outputs
  if (want_json) {
    const std::string jp = out_dir + "/detections.json";
    FILE* f = fopen(jp.c_str(), "w");
    if (!f) die("cannot write " + jp);
    fprintf(f, "{\"model\": \"%s\", \"source\": \"%s\", \"conf\": %g, \"classes\": [", ms->name.c_str(), json_esc(source).c_str(), conf);
    for (int c = 0; c < nc; c++) fprintf(f, "%s\"%s\"", c ? ", " : "", json_esc(names[c]).c_str());
    fprintf(f, "],\n \"%s\": [\n %s\n]}\n", kind == SRC_IMAGES ? "images" : "frames", json_body.c_str());
    fclose(f);
    printf("JSON %s (%ld %s, %ld objects)\n", jp.c_str(), json_n, kind == SRC_IMAGES ? "images" : "frames", total_dets);
  }
  if (!coco_json.empty()) {                                          // the benchmark's map JSON format, sorted by image id
    std::sort(coco_rows.begin(), coco_rows.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
    FILE* f = fopen(coco_json.c_str(), "w");
    if (!f) die("cannot write " + coco_json);
    long nrows = 0;
    fputc('[', f);
    const char* sep = "";
    for (auto& d : coco_rows)
      for (auto& b : d.second) {
        double x1 = b.x1, y1 = b.y1, x2 = b.x2, y2 = b.y2;
        fprintf(f, "%s{\"image_id\": %lld, \"category_id\": %d, \"bbox\": [%.3f, %.3f, %.3f, %.3f], \"score\": %.5f}", sep, d.first,
                nc == 80 ? COCO80_TO_91[b.cls] : b.cls + 1, x1, y1, x2 - x1, y2 - y1, (double)b.score);
        sep = ", ";
        nrows++;
      }
    fputc(']', f);
    fclose(f);
    printf("COCO_JSON %ld rows, %zu images -> %s\n", nrows, coco_rows.size(), coco_json.c_str());
  }
  if (record) printf("VIDEO %s (%ld frames written, ffmpeg rc %d)\n", video_path.c_str(), vout.written, vrc);
  if (save_images) printf("IMAGES %ld annotated image(s) in %s\n", shown.load(), out_dir.c_str());
  printf("SUMMARY frames %ld in %.2f s = %.2f FPS (%d threads) | inference per frame median %.1f ms | input-to-output median %.1f ms%s%s\n",
         shown.load(), wall, shown.load() / wall, nthreads, percentile(inf_ms, 50), percentile(lat_ms, 50),
         live ? (" | skipped while busy " + std::to_string(dropped.load())).c_str() : "", quit_key ? " | stopped by key" : "");
  printf("ENGINE_END runs %ld STATUS 0x%x ERR 0x%x\n", eng.runs, eng.rd(R_STATUS), eng.rd(R_ERR));
  printf("DONE\n");
  fflush(stdout);
  _exit(eng.rd(R_ERR) == 0 ? 0 : 3);
}
