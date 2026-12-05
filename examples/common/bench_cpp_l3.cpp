// bench_cpp_l3.cpp -- The bench_cpp_g13.cpp pipeline extended with the YOLO26l split model (four DPU graphs and three attention-engine blocks per frame).
// yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
#include <algorithm>
#include <atomic>
#include <csetjmp>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <deque>
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sched.h>
#include <sys/stat.h>
#include <unistd.h>

#include <arm_neon.h>
#include <jpeglib.h>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <vart/runner.hpp>
#include <vart/tensor_buffer.hpp>
#include <xir/graph/graph.hpp>
#include <xir/tensor/tensor.hpp>

#include <xclhal2.h>

#include "exp_lut.h"

// ------------------------------------------------------------------------------------------------ util
static inline double now() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

static std::string date_str() {
  char b[64];
  time_t t = time(nullptr);
  strftime(b, sizeof b, "%Y-%m-%d %H:%M:%S", localtime(&t));
  return b;
}

static std::string MARKER;
static void stage(const std::string& s) {
  if (!MARKER.empty()) {
    int fd = open(MARKER.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd >= 0) {
      std::string l = date_str() + " " + s + "\n";
      if (write(fd, l.data(), l.size()) < 0) {}
      fsync(fd);
      close(fd);
    }
  }
  printf("STAGE %s\n", s.c_str());
  fflush(stdout);
}

[[noreturn]] static void die(const std::string& m) {
  printf("FATAL %s\n", m.c_str());
  stage("FAIL " + m);
  fflush(stdout);
  exit(1);
}

static std::string md5_file(const std::string& p) {
  std::string cmd = "md5sum '" + p + "' 2>/dev/null";
  FILE* f = popen(cmd.c_str(), "r");
  char b[64] = {0};
  if (f) {
    if (fscanf(f, "%32s", b) != 1) b[0] = 0;
    pclose(f);
  }
  return b;
}

static std::vector<uint8_t> read_file(const std::string& p) {
  std::vector<uint8_t> v;
  FILE* f = fopen(p.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot open " + p);
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  v.resize(n);
  if (n > 0 && fread(v.data(), 1, n, f) != (size_t)n) {
    fclose(f);
    throw std::runtime_error("short read " + p);
  }
  fclose(f);
  return v;
}

static void write_file(const std::string& p, const void* d, size_t n) {
  FILE* f = fopen(p.c_str(), "wb");
  if (!f) throw std::runtime_error("cannot write " + p);
  if (n && fwrite(d, 1, n, f) != n) {
    fclose(f);
    throw std::runtime_error("short write " + p);
  }
  fclose(f);
}

static bool file_exists(const std::string& p) {
  struct stat st;
  return stat(p.c_str(), &st) == 0;
}

struct Args {
  std::map<std::string, std::string> kv;
  void parse(int argc, char** argv) {
    for (int i = 1; i < argc; i++) {
      std::string a = argv[i];
      if (a.rfind("--", 0) != 0) die("unexpected argument " + a);
      a = a.substr(2);
      if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) kv[a] = argv[++i];
      else kv[a] = "1";
    }
  }
  std::string s(const std::string& k, const std::string& d = "") const {
    auto it = kv.find(k);
    return it == kv.end() ? d : it->second;
  }
  double f(const std::string& k, double d) const {
    auto it = kv.find(k);
    return it == kv.end() ? d : atof(it->second.c_str());
  }
  int i(const std::string& k, int d) const {
    auto it = kv.find(k);
    return it == kv.end() ? d : atoi(it->second.c_str());
  }
};

static double percentile(std::vector<double> v, double q) {          // NumPy "linear"
  if (v.empty()) return NAN;
  std::sort(v.begin(), v.end());
  double pos = q / 100.0 * (v.size() - 1);
  size_t lo = (size_t)std::floor(pos);
  size_t hi = std::min(lo + 1, v.size() - 1);
  return v[lo] + (v[hi] - v[lo]) * (pos - lo);
}

// ------------------------------------------------------------------------------------------------ JPEG
// cv::imdecode(IMREAD_COLOR) of OpenCV 4.5.4 decodes with libjpeg to RGB, swaps to BGR in a second pass and
// applies the EXIF orientation. decode_jpeg() calls the same libjpeg-turbo with the output order BGR
// (JCS_EXT_BGR: same colour conversion, no second pass) for files WITHOUT an EXIF segment and with 1 or 3
// components; every other file goes through cv::imdecode. `--mode jpegcheck` compares the two paths byte for
// byte on every image of the folder.
struct JpegErr {
  jpeg_error_mgr pub;
  jmp_buf jb;
};
static void jpeg_err_exit(j_common_ptr c) { longjmp(((JpegErr*)c->err)->jb, 1); }
static void jpeg_no_message(j_common_ptr) {}

static bool jpeg_has_exif(const uint8_t* d, size_t n) {
  size_t i = 2;
  while (i + 4 <= n) {
    if (d[i] != 0xFF) return true;                                   // not a clean marker chain: leave it to OpenCV
    uint8_t mk = d[i + 1];
    if (mk == 0xFF) {                                                // fill byte
      i++;
      continue;
    }
    if (mk == 0xDA || mk == 0xD9) return false;                      // start of scan / end of image
    size_t len = ((size_t)d[i + 2] << 8) | d[i + 3];
    if (mk == 0xE1 && len >= 8 && i + 10 <= n && memcmp(d + i + 4, "Exif", 4) == 0) return true;
    i += 2 + len;
  }
  return true;
}

static bool decode_turbo(const uint8_t* data, size_t n, cv::Mat& out) {
  if (n < 4 || data[0] != 0xFF || data[1] != 0xD8 || jpeg_has_exif(data, n)) return false;
  jpeg_decompress_struct c;
  JpegErr e;
  c.err = jpeg_std_error(&e.pub);
  e.pub.error_exit = jpeg_err_exit;
  e.pub.output_message = jpeg_no_message;
  if (setjmp(e.jb)) {
    jpeg_destroy_decompress(&c);
    return false;
  }
  jpeg_create_decompress(&c);
  jpeg_mem_src(&c, (unsigned char*)data, (unsigned long)n);
  if (jpeg_read_header(&c, TRUE) != JPEG_HEADER_OK || (c.num_components != 1 && c.num_components != 3)) {
    jpeg_destroy_decompress(&c);
    return false;
  }
  c.out_color_space = JCS_EXT_BGR;
  jpeg_start_decompress(&c);
  out.create((int)c.output_height, (int)c.output_width, CV_8UC3);
  while (c.output_scanline < c.output_height) {
    JSAMPROW row = out.ptr<uint8_t>((int)c.output_scanline);
    jpeg_read_scanlines(&c, &row, 1);
  }
  jpeg_finish_decompress(&c);
  jpeg_destroy_decompress(&c);
  return true;
}

static bool G_TURBO = true;
static std::atomic<long> G_TURBO_N{0}, G_OPENCV_N{0};
static void decode_jpeg(const uint8_t* data, size_t n, cv::Mat& img) {
  if (G_TURBO && decode_turbo(data, n, img)) {
    G_TURBO_N++;
    return;
  }
  img = cv::imdecode(cv::Mat(1, (int)n, CV_8UC1, (void*)data), cv::IMREAD_COLOR);
  G_OPENCV_N++;
}

// ------------------------------------------------------------------------------------------------ power
static void find_power_node(std::string& node, std::string& name) {  // bench_board.find_power_node
  for (int n : {2, 1, 0, 3}) {
    std::string d = "/sys/class/hwmon/hwmon" + std::to_string(n);
    if (file_exists(d + "/power1_input")) {
      node = d + "/power1_input";
      std::ifstream f(d + "/name");
      name = "?";
      if (f) std::getline(f, name);
      return;
    }
  }
  node.clear();
  name.clear();
}

struct PowerSampler {
  std::string node;
  std::atomic<bool> halt{false};
  std::vector<double> vals;
  std::thread th;
  explicit PowerSampler(const std::string& n) : node(n) {}
  void start() {
    th = std::thread([this] {
      while (!halt.load()) {
        FILE* f = fopen(node.c_str(), "r");
        if (f) {
          long long uw;
          if (fscanf(f, "%lld", &uw) == 1) vals.push_back(uw / 1e6);
          fclose(f);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
    });
  }
  void stop(double& mean, double& peak, int& n) {
    halt.store(true);
    if (th.joinable()) th.join();
    n = (int)vals.size();
    mean = peak = NAN;
    if (n) {
      mean = std::accumulate(vals.begin(), vals.end(), 0.0) / n;
      peak = *std::max_element(vals.begin(), vals.end());
    }
  }
};

static double idle_power(const std::string& node, double secs = 2.0) {
  if (node.empty()) return NAN;
  PowerSampler s(node);
  s.start();
  std::this_thread::sleep_for(std::chrono::duration<double>(secs));
  double m, p;
  int n;
  s.stop(m, p, n);
  return m;
}

// ------------------------------------------------------------------------------------------------ DPU graphs
struct TInfo {
  std::string name;
  std::vector<int> shape;
  int fp = 0;
  size_t bytes = 0;
};

class FlatTB : public vart::TensorBuffer {                            // user memory given to the DPU runner
 public:
  FlatTB(void* p, const xir::Tensor* t) : vart::TensorBuffer{t}, p_{p} {
    elem_ = (size_t)std::ceil(t->get_data_type().bit_width / 8.f);
    bytes_ = (size_t)t->get_element_num() * elem_;
  }
  std::pair<std::uint64_t, std::size_t> data(const std::vector<std::int32_t> idx = {}) override {
    if (idx.empty()) return {reinterpret_cast<uint64_t>(p_), bytes_};
    auto dims = tensor_->get_shape();
    size_t off = 0;
    for (size_t k = 0; k < dims.size(); k++) {
      off *= dims[k];
      if (k < idx.size()) off += idx[k];
    }
    return {reinterpret_cast<uint64_t>(p_) + off * elem_, bytes_ - off * elem_};
  }

 private:
  void* p_;
  size_t elem_, bytes_;
};

struct Graph {
  std::string path, md5, fp = "none";
  std::unique_ptr<xir::Graph> g;
  const xir::Subgraph* sg = nullptr;
  std::vector<TInfo> in, out;
  // roles (split model)
  std::map<int, int> in_pos;           // forward argument k -> position in the runner's list
  std::vector<int> qkv, head, taps;

  void load(const std::string& p) {
    path = p;
    md5 = md5_file(p);
    g = xir::Graph::deserialize(p);
    std::vector<const xir::Subgraph*> dpu;
    for (auto c : g->get_root_subgraph()->children_topological_sort()) {
      if (c->has_attr("device")) {
        std::string d = c->get_attr<std::string>("device");
        std::transform(d.begin(), d.end(), d.begin(), ::toupper);
        if (d == "DPU") dpu.push_back(c);
      }
    }
    if (dpu.size() != 1) die(p + " has " + std::to_string(dpu.size()) + " DPU subgraphs, expected 1");
    sg = dpu[0];
    if (sg->has_attr("dpu_fingerprint")) {
      char b[40];
      snprintf(b, sizeof b, "0x%llx", (unsigned long long)sg->get_attr<std::uint64_t>("dpu_fingerprint"));
      fp = b;
    }
  }
  std::unique_ptr<vart::Runner> runner() const { return vart::Runner::create_runner(sg, "run"); }
  static TInfo info(const xir::Tensor* t) {
    TInfo i;
    i.name = t->get_name();
    i.shape = t->get_shape();
    i.fp = t->has_attr("fix_point") ? t->get_attr<int>("fix_point") : 0;
    i.bytes = (size_t)t->get_element_num() * (size_t)std::ceil(t->get_data_type().bit_width / 8.f);
    if (t->get_data_type().bit_width != 8) die("tensor " + i.name + " is not 8 bit");
    if (i.shape.size() != 4 || i.shape[0] != 1) die("tensor " + i.name + " is not [1,H,W,C]");
    return i;
  }
  void bind(vart::Runner* r) {
    in.clear();
    out.clear();
    for (auto t : r->get_input_tensors()) in.push_back(info(t));
    for (auto t : r->get_output_tensors()) out.push_back(info(t));
  }
  void bind_roles() {                                                // bench_split.Seg.bind
    std::regex re_in("input_(\\d+)"), re_tap("Tap_taps__ModuleList_(\\d+)");
    std::smatch m;
    // PTQ exports name a segment input "input_<k>"; QAT exports (nndct QatProcessor) name it after its QuantStub:
    // "QuantStub_qin__ModuleList_<k>__<n>" when the segment has several inputs (qin[k] takes forward argument k,
    // train_qat.py), or "QuantStub_qin__<n>" when it has one (argument 0).
    std::regex re_qat_list("QuantStub_qin__ModuleList_(\\d+)__"), re_qat_one("QuantStub_qin__\\d+");
    for (size_t p = 0; p < in.size(); p++) {
      int k;
      if (std::regex_search(in[p].name, m, re_in)) k = atoi(m[1].str().c_str());
      else if (std::regex_search(in[p].name, m, re_qat_list)) k = atoi(m[1].str().c_str());
      else if (in.size() == 1 && std::regex_search(in[p].name, m, re_qat_one)) k = 0;
      else die("cannot read the argument index from input tensor name " + in[p].name);
      in_pos[k] = (int)p;
    }
    for (size_t k = 0; k < in.size(); k++)
      if (!in_pos.count((int)k)) die("input indices of " + path + " are not 0..n-1");
    std::map<int, int> tp;
    for (size_t p = 0; p < out.size(); p++) {
      const std::string& n = out[p].name;
      if (n.find("Conv_qkv") != std::string::npos) qkv.push_back((int)p);
      if (n.find("QHead") != std::string::npos) head.push_back((int)p);
      if (std::regex_search(n, m, re_tap)) tp[atoi(m[1].str().c_str())] = (int)p;
    }
    for (auto& kv : tp) taps.push_back(kv.second);
    if (qkv.size() + head.size() + taps.size() != out.size()) die("unclassified outputs in " + path);
  }
  void describe(const char* nm) const {
    printf("SEG %s md5=%s fingerprint=%s\n", nm, md5.c_str(), fp.c_str());
    for (auto& kv : in_pos) {
      const TInfo& t = in[kv.second];
      printf("  IN%d  (%d, %d, %d, %d) fix_point %d\n", kv.first, t.shape[0], t.shape[1], t.shape[2], t.shape[3], t.fp);
    }
    for (size_t p = 0; p < out.size(); p++) {
      const TInfo& t = out[p];
      std::string role = "?";
      if (std::count(qkv.begin(), qkv.end(), (int)p)) role = "qkv";
      else if (std::count(head.begin(), head.end(), (int)p)) role = "head";
      else
        for (size_t k = 0; k < taps.size(); k++)
          if (taps[k] == (int)p) role = "tap" + std::to_string(k);
      std::string tail = t.name.size() > 70 ? t.name.substr(t.name.size() - 70) : t.name;
      printf("  OUT  (%d, %d, %d, %d) fix_point %d %-5s %s\n", t.shape[0], t.shape[1], t.shape[2], t.shape[3], t.fp,
             role.c_str(), tail.c_str());
    }
    fflush(stdout);
  }
};

static int8_t* alloc_buf(size_t n) {
  void* p = nullptr;
  if (posix_memalign(&p, 64, (n + 63) / 64 * 64) != 0) die("out of memory");
  memset(p, 0, n);
  return (int8_t*)p;
}

struct RunnerIO {                                                     // one runner of one thread + its buffers
  std::unique_ptr<vart::Runner> r;
  std::vector<int8_t*> in, out;
  std::vector<std::unique_ptr<FlatTB>> store;
  std::vector<vart::TensorBuffer*> tin, tout;
  void alloc(const Graph& g) {
    for (auto& t : g.in) in.push_back(alloc_buf(t.bytes));
    for (auto& t : g.out) out.push_back(alloc_buf(t.bytes));
  }
  void finalize() {                                                  // after the buffer pointers are final
    auto it = r->get_input_tensors();
    auto ot = r->get_output_tensors();
    for (size_t k = 0; k < it.size(); k++) {
      store.emplace_back(new FlatTB(in[k], it[k]));
      tin.push_back(store.back().get());
    }
    for (size_t k = 0; k < ot.size(); k++) {
      store.emplace_back(new FlatTB(out[k], ot[k]));
      tout.push_back(store.back().get());
    }
  }
  void run() {
    auto job = r->execute_async(tin, tout);
    if (job.second != 0) throw std::runtime_error("execute_async status " + std::to_string(job.second));
    int st = r->wait((int)job.first, -1);
    if (st != 0) throw std::runtime_error("runner wait status " + std::to_string(st));
  }
};

// ------------------------------------------------------------------------------------------------ preprocessing
struct Proto {                                                        // bench_board.parse_prototxt
  std::vector<double> mean, scale, biases, conf, nms, num_classes, anchor_cnt, stride;
  std::vector<std::string> layer_name, model_type;
};

static std::vector<double> proto_nums(const std::string& txt, const std::string& key) {
  std::vector<double> v;
  std::regex re("\\b" + key + "\\s*:\\s*([-+0-9.eE]+)");
  for (auto it = std::sregex_iterator(txt.begin(), txt.end(), re); it != std::sregex_iterator(); ++it)
    v.push_back(strtod((*it)[1].str().c_str(), nullptr));
  return v;
}

static Proto parse_prototxt(const std::string& path) {
  auto raw = read_file(path);
  std::string txt(raw.begin(), raw.end());
  Proto p;
  p.mean = proto_nums(txt, "mean");
  p.scale = proto_nums(txt, "scale");
  p.biases = proto_nums(txt, "biases");
  p.conf = proto_nums(txt, "conf_threshold");
  p.nms = proto_nums(txt, "nms_threshold");
  p.num_classes = proto_nums(txt, "num_classes");
  p.anchor_cnt = proto_nums(txt, "anchorCnt");
  p.stride = proto_nums(txt, "stride");
  std::regex rl("layer_name\\s*:\\s*\"([^\"]+)\""), rm("model_type\\s*:\\s*(\\w+)");
  for (auto it = std::sregex_iterator(txt.begin(), txt.end(), rl); it != std::sregex_iterator(); ++it)
    p.layer_name.push_back((*it)[1].str());
  for (auto it = std::sregex_iterator(txt.begin(), txt.end(), rm); it != std::sregex_iterator(); ++it)
    p.model_type.push_back((*it)[1].str());
  return p;
}

struct Lut256 {                                                       // one 256-entry byte table as 4 NEON 64-entry tables
  uint8x16x4_t t[4];
  void load(const int8_t* tab) {
    for (int k = 0; k < 4; k++)
      for (int j = 0; j < 4; j++) t[k].val[j] = vld1q_u8((const uint8_t*)tab + 64 * k + 16 * j);
  }
  inline uint8x16_t look(uint8x16_t idx) const {
    uint8x16_t r = vqtbl4q_u8(t[0], idx);                             // an index outside 0..63 leaves the lane as it is
    r = vqtbx4q_u8(r, t[1], vsubq_u8(idx, vdupq_n_u8(64)));
    r = vqtbx4q_u8(r, t[2], vsubq_u8(idx, vdupq_n_u8(128)));
    r = vqtbx4q_u8(r, t[3], vsubq_u8(idx, vdupq_n_u8(192)));
    return r;
  }
};

struct Model {                                                        // bench_board.Model (pre/post parameters)
  std::string family;
  int size = 0, in_fp = 0, nc = 80, pad = 114, max_det = 300;
  bool rgb = true, center = true;
  double conf = 0.25, iou = 0.65;
  int8_t lut[3][256];                                                // lut[c]: channel c of the tensor fed to the DPU
  Lut256 nlut[3];
  bool arith = false;
  int8_t pad_px[3];
  std::vector<std::vector<float>> anchors;                           // largest map first
  std::string anchor_note;
  double mean[3] = {0, 0, 0}, scale[3] = {1 / 255.0, 1 / 255.0, 1 / 255.0};   // BGR order, as in the prototxt

  void make_lut() {                                                  // y26_common.make_input_lut, half_up
    for (int c = 0; c < 3; c++) {
      int fc = rgb ? 2 - c : c;                                      // file (BGR) index of tensor channel c
      for (int x = 0; x < 256; x++) {
        double v = ((double)x - mean[fc]) * scale[fc] * std::pow(2.0, in_fp);
        double q = std::floor(v + 0.5);
        q = std::min(127.0, std::max(-128.0, q));
        lut[c][x] = (int8_t)q;
      }
      pad_px[c] = lut[c][pad];
      nlut[c].load(lut[c]);
    }
    arith = in_fp >= 1 && in_fp <= 7;
    for (int c = 0; c < 3 && arith; c++)
      for (int x = 0; x < 256; x++)
        if ((int)(uint8_t)lut[c][x] != ((x * 257 + (1 << (15 - in_fp))) >> (16 - in_fp))) arith = false;
  }
  // n BGR pixels -> n INT8 pixels in the tensor's channel order, through the table of each channel (scalar form)
  void row_scalar(const uint8_t* p, int8_t* d, int n) const {
    for (int x = 0; x < n; x++) {
      d[3 * x] = lut[0][p[3 * x + (rgb ? 2 : 0)]];
      d[3 * x + 1] = lut[1][p[3 * x + 1]];
      d[3 * x + 2] = lut[2][p[3 * x + (rgb ? 0 : 2)]];
    }
  }
  // the same lookup with NEON. arith: every table equals round_half_up(x * 2^fp / 255) = (x * 257 + 2^(15-fp)) >> (16-fp)
  // for all 256 inputs (checked in make_lut), so the value is computed (URSHL on x * 257, exact) on 5 pixels per
  // step, the BGR -> RGB swap being a byte permutation. Otherwise: 256-entry table lookups, 16 pixels per step.
  void row(const uint8_t* p, int8_t* d, int n) const {
    if (arith) {
      static const uint8_t SW[16] = {2, 1, 0, 5, 4, 3, 8, 7, 6, 11, 10, 9, 14, 13, 12, 15};
      static const uint8_t ID[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
      const uint8x16_t perm = vld1q_u8(rgb ? SW : ID);
      const int16x8_t sh = vdupq_n_s16((int16_t)-(16 - in_fp));
      const int nb = 3 * n;
      int b = 0;
      for (; b + 16 <= nb; b += 15) {                                // 16 bytes in, 15 valid out; the 16th is rewritten next
        uint8x16_t v = vqtbl1q_u8(vld1q_u8(p + b), perm);
        uint16x8_t lo = vrshlq_u16(vreinterpretq_u16_u8(vzip1q_u8(v, v)), sh);
        uint16x8_t hi = vrshlq_u16(vreinterpretq_u16_u8(vzip2q_u8(v, v)), sh);
        vst1q_u8((uint8_t*)d + b, vuzp1q_u8(vreinterpretq_u8_u16(lo), vreinterpretq_u8_u16(hi)));
      }
      if (b < nb) row_scalar(p + b, d + b, (nb - b) / 3);
      return;
    }
    int x = 0;
    for (; x + 16 <= n; x += 16) {
      uint8x16x3_t v = vld3q_u8(p + 3 * x), o;
      o.val[0] = nlut[0].look(v.val[rgb ? 2 : 0]);
      o.val[1] = nlut[1].look(v.val[1]);
      o.val[2] = nlut[2].look(v.val[rgb ? 0 : 2]);
      vst3q_u8((uint8_t*)d + 3 * x, o);
    }
    if (x < n) row_scalar(p + 3 * x, d + 3 * x, n - x);
  }
  int row_selfcheck() const {                                        // NEON row against the scalar table, every byte value
    std::vector<uint8_t> src(3 * 1000);
    uint32_t seed = 99;
    for (size_t i = 0; i < src.size(); i++) {
      seed = seed * 1664525u + 1013904223u;
      src[i] = i < 768 ? (uint8_t)(i / 3) : (uint8_t)(seed >> 24);
    }
    std::vector<int8_t> a(src.size()), b(src.size());
    int bad = 0;
    for (int n : {1000, 37, 16, 5}) {
      row(src.data(), a.data(), n);
      row_scalar(src.data(), b.data(), n);
      for (int i = 0; i < 3 * n; i++) bad += a[i] != b[i];
    }
    printf("INPUT_TABLE path=%s selfcheck_differences=%d\n", arith ? "NEON arithmetic (x*257 rounding shift, equal to the table for all 256 inputs)" : "NEON tbl", bad);
    return bad;
  }
};

struct PreScratch {
  cv::Mat resized;
  std::vector<int8_t> pad_row;
  double t_resize = 0, t_table = 0;                                  // split of the "pre" stage (s)
};

// y26_common.letterbox + bench_board.Model.pre: long side -> size (INTER_LINEAR), centred pad, colour order,
// INT8 table. dst = size*size*3 int8 (NHWC). The padded canvas is never built: pad pixels are written to the
// tensor directly (their table value), image pixels go from the (resized) image through the table.
static void preprocess(const Model& m, const cv::Mat& img, int8_t* dst, PreScratch& s, double& gain, int& left, int& top) {
  const int size = m.size;
  const int h0 = img.rows, w0 = img.cols;
  double r = (double)size / std::max(h0, w0);
  int nw = w0, nh = h0;
  if (r != 1) {
    nw = std::min((int)std::ceil(w0 * r), size);
    nh = std::min((int)std::ceil(h0 * r), size);
  }
  if (nh > size || nw > size) throw std::runtime_error("image does not fit the canvas");
  if (m.center) {
    double dw = (size - nw) / 2.0, dh = (size - nh) / 2.0;
    top = (int)std::nearbyint(dh - 0.1);                             // never an exact .5: same as Python round()
    left = (int)std::nearbyint(dw - 0.1);
  } else {
    top = left = 0;
  }
  if (s.pad_row.empty()) {
    s.pad_row.resize((size_t)size * 3);
    for (int x = 0; x < size; x++)
      for (int c = 0; c < 3; c++) s.pad_row[3 * x + c] = m.pad_px[c];
  }
  const cv::Mat* src = &img;
  const double tp0 = now();
  if (r != 1) {
    cv::resize(img, s.resized, cv::Size(nw, nh), 0, 0, cv::INTER_LINEAR);
    src = &s.resized;
  }
  const double tp1 = now();
  const size_t rowb = (size_t)size * 3;
  const int right = size - left - nw;
  for (int y = 0; y < size; y++) {
    int8_t* d = dst + (size_t)y * rowb;
    if (y < top || y >= top + nh) {
      memcpy(d, s.pad_row.data(), rowb);
      continue;
    }
    if (left) memcpy(d, s.pad_row.data(), (size_t)left * 3);
    m.row(src->ptr<uint8_t>(y - top), d + (size_t)left * 3, nw);
    if (right) memcpy(d + (size_t)(left + nw) * 3, s.pad_row.data(), (size_t)right * 3);
  }
  s.t_resize += tp1 - tp0;
  s.t_table += now() - tp1;
  gain = (double)nh / (double)h0;
}

// ------------------------------------------------------------------------------------------------ detections
struct Det {
  float x1, y1, x2, y2, score;
  int cls;
};

static const int COCO80_TO_91[80] = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
                                     22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
                                     46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
                                     67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90};

// Datasets other than COCO (VOC / KITTI), all off by default so COCO runs are unchanged:
//   --exact_unletterbox 1 : one gain per axis (y26_common.letterbox_gain_xy); KITTI's 1242 x 375 frames need it
//   --cat_plus1 1         : category_id = class + 1 (the COCO-style annotation files built for VOC / KITTI),
//                           instead of the COCO 80 -> 91 table
//   --nc N                : number of classes of the y26 model (80 for COCO)
//   --id_map FILE         : "file_name image_id" lines, for image names that are not COCO numbers
static bool G_EXACT_UNLB = false;
static bool G_CAT_PLUS1 = false;
static int G_LB_SIZE = 0;                                            // letterbox canvas size of the model

// y26_common.letterbox_gain_xy: (new_w / w0, new_h / h0) of the resize preprocess() does
static void letterbox_gain_xy(int size, int h0, int w0, double& gx, double& gy) {
  double r = (double)size / std::max(h0, w0);
  int nw = w0, nh = h0;
  if (r != 1) {
    nw = std::min((int)std::ceil(w0 * r), size);
    nh = std::min((int)std::ceil(h0 * r), size);
  }
  gx = (double)nw / (double)w0;
  gy = (double)nh / (double)h0;
}

// y26_common.unletterbox: float32 arithmetic, as NumPy does it on the float32 box array
static void unletterbox(std::vector<Det>& d, double gain, int left, int top, int w0, int h0) {
  float gxf = (float)gain, gyf = (float)gain;
  if (G_EXACT_UNLB) {
    double gx, gy;
    letterbox_gain_xy(G_LB_SIZE, h0, w0, gx, gy);
    gxf = (float)gx;
    gyf = (float)gy;
  }
  const float fl = (float)left, ft = (float)top, fw = (float)w0, fh = (float)h0;
  for (auto& b : d) {
    b.x1 = std::min(std::max((b.x1 - fl) / gxf, 0.0f), fw);
    b.x2 = std::min(std::max((b.x2 - fl) / gxf, 0.0f), fw);
    b.y1 = std::min(std::max((b.y1 - ft) / gyf, 0.0f), fh);
    b.y2 = std::min(std::max((b.y2 - ft) / gyf, 0.0f), fh);
  }
}

// indices of the k largest values, descending; ties: lower index first
template <class T>
static void topk_desc(const std::vector<T>& v, int k, std::vector<int>& idx) {
  int n = (int)v.size();
  k = std::min(k, n);
  idx.resize(n);
  std::iota(idx.begin(), idx.end(), 0);
  auto cmp = [&](int a, int b) { return v[a] > v[b] || (v[a] == v[b] && a < b); };
  if (k < n) {
    std::nth_element(idx.begin(), idx.begin() + k, idx.end(), cmp);
    idx.resize(k);
  }
  std::sort(idx.begin(), idx.end(), cmp);
}

struct Level {                                                        // y26_common.split_levels
  int h = 0, w = 0, stride = 0;
  const int8_t* cls = nullptr;
  const int8_t* box = nullptr;
  float cls_scale = 1, box_scale = 1;
  const int8_t* dfl = nullptr;                                       // YOLO11 DFL box logits (4 x 16 = 64 channels)
  float dfl_scale = 1;
};

static bool G_Y11 = false;                                           // --family y11 (64-channel DFL box tensors)
static const int REG_MAX = 16;

static std::vector<Level> split_levels(const std::vector<const int8_t*>& t, const std::vector<TInfo>& info, int imgsz, int nc) {
  std::map<int, Level> by_h;
  for (size_t k = 0; k < t.size(); k++) {
    int h = info[k].shape[1], w = info[k].shape[2], c = info[k].shape[3];
    Level& lv = by_h[h];
    lv.h = h;
    lv.w = w;
    lv.stride = imgsz / h;
    float sc = (float)std::pow(2.0, -info[k].fp);
    if (c == nc) {
      lv.cls = t[k];
      lv.cls_scale = sc;
    } else if (c == 4 && !G_Y11) {
      lv.box = t[k];
      lv.box_scale = sc;
    } else if (c == 4 * REG_MAX && G_Y11) {                          // y11_decode.split_levels_y11
      lv.dfl = t[k];
      lv.dfl_scale = sc;
    } else {
      die("head tensor with " + std::to_string(c) + " channels: only the split head (4 + nc, or 64 + nc for y11) is ported");
    }
  }
  std::vector<Level> lv;
  for (auto it = by_h.rbegin(); it != by_h.rend(); ++it) {
    if (!it->second.cls || (G_Y11 ? !it->second.dfl : !it->second.box)) die("head level without a class or a box tensor");
    lv.push_back(it->second);
  }
  return lv;
}

struct DecodeScratch {
  std::vector<float> m, logits, boxes, flat;
  std::vector<int> sel, j;
};

// y26_common.decode_e2e: NMS-free YOLO26 decode (two-stage top-k), boxes in letterbox pixels
static void decode_e2e(const std::vector<Level>& levels, double conf, int max_det, int nc, DecodeScratch& s, std::vector<Det>& out) {
  out.clear();
  size_t total = 0;
  std::vector<size_t> offs{0};
  for (auto& lv : levels) {
    total += (size_t)lv.h * lv.w;
    offs.push_back(total);
  }
  s.m.resize(total);
  size_t o = 0;
  for (auto& lv : levels) {
    const int8_t* c = lv.cls;
    const size_t n = (size_t)lv.h * lv.w;
    for (size_t a = 0; a < n; a++, c += nc) {
      int8_t mx;
      if (nc == 80) {                                                // 5 x 16 bytes
        int8x16_t v = vmaxq_s8(vmaxq_s8(vld1q_s8(c), vld1q_s8(c + 16)), vmaxq_s8(vld1q_s8(c + 32), vld1q_s8(c + 48)));
        mx = vmaxvq_s8(vmaxq_s8(v, vld1q_s8(c + 64)));
      } else {
        mx = c[0];
        for (int k = 1; k < nc; k++) mx = std::max(mx, c[k]);
      }
      s.m[o++] = (float)mx * lv.cls_scale;
    }
  }
  topk_desc(s.m, max_det, s.sel);
  const size_t ns = s.sel.size();
  s.logits.resize(ns * nc);
  s.boxes.resize(ns * 4);
  for (size_t p = 0; p < ns; p++) {
    size_t g = (size_t)s.sel[p];
    size_t li = 0;
    while (g >= offs[li + 1]) li++;
    const Level& lv = levels[li];
    size_t loc = g - offs[li];
    const int8_t* c = lv.cls + loc * nc;
    for (int k = 0; k < nc; k++) s.logits[p * nc + k] = (float)c[k] * lv.cls_scale;
    const int8_t* b = lv.box + loc * 4;
    float d[4];
    for (int k = 0; k < 4; k++) d[k] = (float)b[k] * lv.box_scale;
    double gy = (double)(loc / lv.w), gx = (double)(loc % lv.w);
    double cx = gx + 0.5, cy = gy + 0.5, st = (double)lv.stride;
    s.boxes[p * 4 + 0] = (float)((cx - (double)d[0]) * st);
    s.boxes[p * 4 + 1] = (float)((cy - (double)d[1]) * st);
    s.boxes[p * 4 + 2] = (float)((cx + (double)d[2]) * st);
    s.boxes[p * 4 + 3] = (float)((cy + (double)d[3]) * st);
  }
  topk_desc(s.logits, max_det, s.j);
  const float fconf = (float)conf;
  for (int j : s.j) {
    float x = std::min(50.0f, std::max(-50.0f, s.logits[j]));
    float e = std::exp(-x);
    float score = 1.0f / (1.0f + e);
    if (score > fconf) {
      const float* b = &s.boxes[(size_t)(j / nc) * 4];
      out.push_back(Det{b[0], b[1], b[2], b[3], score, j % nc});
    }
  }
}

// ---- class-wise NMS: y26_common.nms_classwise (growing score prefixes, per class; classes with more than 8
// candidates through OpenCV's NMSBoxes rule, re-implemented here: Rect2d, float overlap = 1 - jaccardDistance,
// kept if overlap <= float(thr); the others through the float64 IoU form with the 1e-9 term)
struct RectD {
  double x, y, w, h;
};

static inline double rect_inter_area(const RectD& a, const RectD& b) {   // OpenCV 4.6+ Rect_::operator&=, area
  if (a.w <= 0 || a.h <= 0 || b.w <= 0 || b.h <= 0) return 0.0;
  const RectD& xmin = (a.x < b.x) ? a : b;
  const RectD& xmax = (a.x < b.x) ? b : a;
  const RectD& ymin = (a.y < b.y) ? a : b;
  const RectD& ymax = (a.y < b.y) ? b : a;
  if ((xmin.x < 0 && xmin.x + xmin.w < xmax.x) || (ymin.y < 0 && ymin.y + ymin.h < ymax.y)) return 0.0;
  double w = std::min(xmin.w - (xmax.x - xmin.x), xmax.w);
  double h = std::min(ymin.h - (ymax.y - ymin.y), ymax.h);
  if (w <= 0 || h <= 0) return 0.0;
  return w * h;
}

static inline float rect_overlap(const RectD& a, const RectD& b) {
  double Aa = a.w * a.h, Ab = b.w * b.h;
  double jd;
  if ((Aa + Ab) <= std::numeric_limits<double>::epsilon()) jd = 0.0;
  else {
    double Aab = rect_inter_area(a, b);
    jd = 1.0 - Aab / (Aa + Ab - Aab);
  }
  return 1.f - static_cast<float>(jd);
}

struct NmsScratch {
  std::vector<int> order_all, by_cls, pos, kept_local;
  std::vector<double> b, area;
  std::vector<int> c;
  std::vector<RectD> rects;
};

static void nms_prefix(const std::vector<double>& B, const std::vector<float>& S, const std::vector<int>& C, const int* order,
                       int m, double iou_thr, int max_det, NmsScratch& s, std::vector<int>& pos) {
  s.b.resize((size_t)m * 4);
  s.area.resize(m);
  s.c.resize(m);
  double smin = INFINITY;
  for (int i = 0; i < m; i++) {
    const double* bb = &B[(size_t)order[i] * 4];
    double* d = &s.b[(size_t)i * 4];
    d[0] = bb[0];
    d[1] = bb[1];
    d[2] = bb[2];
    d[3] = bb[3];
    s.area[i] = (d[2] - d[0]) * (d[3] - d[1]);
    s.c[i] = C[order[i]];
    smin = std::min(smin, (double)S[order[i]]);
  }
  const bool fast = smin > 0.0;
  s.by_cls.resize(m);
  std::iota(s.by_cls.begin(), s.by_cls.end(), 0);
  std::stable_sort(s.by_cls.begin(), s.by_cls.end(), [&](int a, int b) { return s.c[a] < s.c[b]; });
  pos.clear();
  const float fthr = (float)iou_thr;
  int g0 = 0;
  while (g0 < m) {
    int g1 = g0 + 1;
    while (g1 < m && s.c[s.by_cls[g1]] == s.c[s.by_cls[g0]]) g1++;
    const int n = g1 - g0;
    const int* g = &s.by_cls[g0];
    if (n == 1) {
      pos.push_back(g[0]);
    } else if (fast && n > 8) {
      s.rects.resize(n);
      for (int i = 0; i < n; i++) {
        const double* d = &s.b[(size_t)g[i] * 4];
        s.rects[i] = RectD{d[0], d[1], d[2] - d[0], d[3] - d[1]};
      }
      s.kept_local.clear();
      for (int i = 0; i < n; i++) {
        bool keep = true;
        for (size_t k = 0; k < s.kept_local.size() && keep; k++) {
          float ov = rect_overlap(s.rects[i], s.rects[s.kept_local[k]]);
          keep = ov <= fthr;
        }
        if (keep) s.kept_local.push_back(i);
      }
      for (int i : s.kept_local) pos.push_back(g[i]);
    } else {
      s.kept_local.clear();
      std::vector<char> alive(n, 1);
      for (int i = 0; i < n; i++) {
        if (!alive[i]) continue;
        s.kept_local.push_back(i);
        if ((int)s.kept_local.size() >= max_det) break;
        const double* bi = &s.b[(size_t)g[i] * 4];
        const double ai = s.area[g[i]];
        for (int j = i + 1; j < n; j++) {
          if (!alive[j]) continue;
          const double* bj = &s.b[(size_t)g[j] * 4];
          double iw = std::min(bi[2], bj[2]) - std::max(bi[0], bj[0]);
          double ih = std::min(bi[3], bj[3]) - std::max(bi[1], bj[1]);
          double inter = std::max(iw, 0.0) * std::max(ih, 0.0);
          double iou = inter / (ai + s.area[g[j]] - inter + 1e-9);
          if (!(iou <= iou_thr)) alive[j] = 0;
        }
      }
      for (int i : s.kept_local) pos.push_back(g[i]);
    }
    g0 = g1;
  }
  std::sort(pos.begin(), pos.end());
}

static void nms_classwise(const std::vector<double>& B, const std::vector<float>& S, const std::vector<int>& C, double iou_thr,
                          int max_det, NmsScratch& s, std::vector<int>& keep, int max_nms = 30000) {
  keep.clear();
  const int n = (int)S.size();
  if (n == 0) return;
  s.order_all.resize(n);
  std::iota(s.order_all.begin(), s.order_all.end(), 0);
  std::stable_sort(s.order_all.begin(), s.order_all.end(), [&](int a, int b) { return S[a] > S[b]; });
  if (n > max_nms) s.order_all.resize(max_nms);
  const int na = (int)s.order_all.size();
  int k = std::min(na, std::max(4 * max_det, 1024));
  for (;;) {
    nms_prefix(B, S, C, s.order_all.data(), k, iou_thr, max_det, s, s.pos);
    if ((int)s.pos.size() >= max_det || k >= na) {
      int cnt = std::min((int)s.pos.size(), max_det);
      for (int i = 0; i < cnt; i++) keep.push_back(s.order_all[s.pos[i]]);
      return;
    }
    k = std::min(na, 4 * k);
  }
}

struct V5Scratch {
  std::vector<double> B;
  std::vector<float> S;
  std::vector<int> C, keep;
  std::vector<int> cl, ci, cj, sel;                                  // yolov6 candidates (level, cell, class) + kept rows
  std::vector<float> cv;                                             // yolov6 candidate logits
  std::vector<float> negv;                                           // -logits for the NumPy argpartition port
  std::vector<int64_t> pidx;
  NmsScratch nms;
};

// y26_common.decode_yolov5 (multi_label): raw logits, objectness gate, xy = (2 sig - 0.5 + grid) * stride,
// wh = (2 sig)^2 * anchor, score = obj * cls, class-wise NMS. Tensors sorted largest map first.
static void decode_yolov5(const Model& m, const std::vector<const int8_t*>& t, const std::vector<TInfo>& info, double conf,
                          V5Scratch& s, std::vector<Det>& out) {
  out.clear();
  s.B.clear();
  s.S.clear();
  s.C.clear();
  std::vector<int> ord(t.size());
  std::iota(ord.begin(), ord.end(), 0);
  std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return info[a].shape[1] > info[b].shape[1]; });
  const int nc = m.nc, rec = 5 + nc;
  const float fconf = (float)conf;
  for (size_t li = 0; li < ord.size(); li++) {
    const TInfo& ti = info[ord[li]];
    const int8_t* p = t[ord[li]];
    const int h = ti.shape[1], w = ti.shape[2], ch = ti.shape[3];
    const int na = ch / rec;
    if (na * rec != ch) die("yolov5 head: channel count is not na*(5+nc)");
    const double sd = std::pow(2.0, -ti.fp);
    const float sf = (float)sd;
    const int st = m.size / h;
    const std::vector<float>& a = m.anchors[li];
    const double thr = std::log(conf / (1.0 - conf)) / sd;
    float sig[256];                                                   // sigmoid(float32(v) * s), index = byte as uint8
    for (int v = -128; v < 128; v++) {
      float x = (float)v * sf;
      x = std::min(50.0f, std::max(-50.0f, x));
      sig[(uint8_t)(int8_t)v] = 1.0f / (1.0f + std::exp(-x));
    }
    for (int cell = 0; cell < h * w; cell++) {
      const int gy = cell / w, gx = cell % w;
      for (int ai = 0; ai < na; ai++) {
        const int8_t* q = p + ((size_t)cell * na + ai) * rec;
        if (!((double)q[4] > thr)) continue;
        float q0 = sig[(uint8_t)q[0]], q1 = sig[(uint8_t)q[1]], q2 = sig[(uint8_t)q[2]], q3 = sig[(uint8_t)q[3]];
        float qo = sig[(uint8_t)q[4]];
        double x = ((double)(q0 * 2.0f - 0.5f) + (double)gx) * (double)st;
        double y = ((double)(q1 * 2.0f - 0.5f) + (double)gy) * (double)st;
        float tw = q2 * 2.0f, th = q3 * 2.0f;
        float bw = (tw * tw) * a[2 * ai], bh = (th * th) * a[2 * ai + 1];
        float hw = bw / 2.0f, hh = bh / 2.0f;
        double bx1 = x - (double)hw, by1 = y - (double)hh, bx2 = x + (double)hw, by2 = y + (double)hh;
        for (int c = 0; c < nc; c++) {
          float sc = sig[(uint8_t)q[5 + c]] * qo;
          if (sc > fconf) {
            s.B.push_back(bx1);
            s.B.push_back(by1);
            s.B.push_back(bx2);
            s.B.push_back(by2);
            s.S.push_back(sc);
            s.C.push_back(c);
          }
        }
      }
    }
  }
  if (s.S.empty()) return;
  nms_classwise(s.B, s.S, s.C, m.iou, m.max_det, s.nms, s.keep);
  for (int k : s.keep) {
    const double* b = &s.B[(size_t)k * 4];
    out.push_back(Det{(float)b[0], (float)b[1], (float)b[2], (float)b[3], s.S[k], s.C[k]});
  }
}

// ---- y26_common.decode_yolox (multi_label=True), NumPy types followed: q = float32(raw) * float32(s); xy = (q + int64
// grid) * st in float64; wh = exp(clip(q, -20, 20)) * st in float32; box = xy -/+ wh / 2 in float64; score =
// sig(cls) * sig(obj) in float32; candidates in level (largest map first), cell, class order; class-wise NMS.
static void decode_yolox(const Model& m, const std::vector<const int8_t*>& t, const std::vector<TInfo>& info, double conf,
                         V5Scratch& s, std::vector<Det>& out) {
  out.clear();
  s.B.clear();
  s.S.clear();
  s.C.clear();
  std::vector<int> ord(t.size());
  std::iota(ord.begin(), ord.end(), 0);
  std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return info[a].shape[1] > info[b].shape[1]; });
  const int nc = m.nc, rec = 5 + nc;
  const float fconf = (float)conf;
  for (size_t li = 0; li < ord.size(); li++) {
    const TInfo& ti = info[ord[li]];
    const int8_t* p = t[ord[li]];
    const int h = ti.shape[1], w = ti.shape[2], ch = ti.shape[3];
    if (ch != rec) die("yolox head: channel count is not 5 + nc");
    const double sd = std::pow(2.0, -ti.fp);
    const float sf = (float)sd;
    const int st = m.size / h;
    const double thr = std::log(conf / (1.0 - conf)) / sd;
    float sig[256];
    for (int v = -128; v < 128; v++) {
      float x = (float)v * sf;
      x = std::min(50.0f, std::max(-50.0f, x));
      sig[(uint8_t)(int8_t)v] = 1.0f / (1.0f + std::exp(-x));
    }
    for (int cell = 0; cell < h * w; cell++) {
      const int8_t* q = p + (size_t)cell * rec;
      if (!((double)q[4] > thr)) continue;
      const int gy = cell / w, gx = cell % w;
      const float qx = (float)q[0] * sf, qy = (float)q[1] * sf, qw = (float)q[2] * sf, qh = (float)q[3] * sf;
      const double x = ((double)qx + (double)gx) * (double)st;
      const double y = ((double)qy + (double)gy) * (double)st;
      const float ew = std::exp(std::min(20.0f, std::max(-20.0f, qw))) * (float)st;
      const float eh = std::exp(std::min(20.0f, std::max(-20.0f, qh))) * (float)st;
      const float hw = ew / 2.0f, hh = eh / 2.0f;
      const double bx1 = x - (double)hw, by1 = y - (double)hh, bx2 = x + (double)hw, by2 = y + (double)hh;
      const float so = sig[(uint8_t)q[4]];
      for (int c = 0; c < nc; c++) {
        float sc = sig[(uint8_t)q[5 + c]] * so;
        if (sc > fconf) {
          s.B.push_back(bx1);
          s.B.push_back(by1);
          s.B.push_back(bx2);
          s.B.push_back(by2);
          s.S.push_back(sc);
          s.C.push_back(c);
        }
      }
    }
  }
  if (s.S.empty()) return;
  nms_classwise(s.B, s.S, s.C, m.iou, m.max_det, s.nms, s.keep);
  for (int k : s.keep) {
    const double* b = &s.B[(size_t)k * 4];
    out.push_back(Det{(float)b[0], (float)b[1], (float)b[2], (float)b[3], s.S[k], s.C[k]});
  }
}

// ---- NumPy 1.26 np.argpartition(a, kth) for float32 on aarch64 (no SIMD dispatch there): a port of
// numpy/_core/src/npysort/selection.cpp introselect_<float_tag, arg=true> (median-of-3 quickselect, median-of-medians-5
// fallback, dumb_select for small kth, pivot stack of 50), so the candidate order after the max_nms cut is NumPy's.
namespace npsel {
static const int64_t MAX_PIVOT_STACK = 50;
static inline bool lt(float a, float b) { return a < b || (b != b && a == a); }
static inline void store_pivot(int64_t pivot, int64_t kth, int64_t* pivots, int64_t* npiv) {
  if (pivots == nullptr) return;
  if (pivot == kth && *npiv == MAX_PIVOT_STACK) pivots[*npiv - 1] = pivot;
  else if (pivot >= kth && *npiv < MAX_PIVOT_STACK) {
    pivots[*npiv] = pivot;
    (*npiv) += 1;
  }
}
static inline void median3_swap(const float* v, int64_t* t, int64_t low, int64_t mid, int64_t high) {
  if (lt(v[t[high]], v[t[mid]])) std::swap(t[high], t[mid]);
  if (lt(v[t[high]], v[t[low]])) std::swap(t[high], t[low]);
  if (lt(v[t[low]], v[t[mid]])) std::swap(t[low], t[mid]);
  std::swap(t[mid], t[low + 1]);
}
static int64_t median5(const float* v, int64_t* t) {
  if (lt(v[t[1]], v[t[0]])) std::swap(t[1], t[0]);
  if (lt(v[t[4]], v[t[3]])) std::swap(t[4], t[3]);
  if (lt(v[t[3]], v[t[0]])) std::swap(t[3], t[0]);
  if (lt(v[t[4]], v[t[1]])) std::swap(t[4], t[1]);
  if (lt(v[t[2]], v[t[1]])) std::swap(t[2], t[1]);
  if (lt(v[t[3]], v[t[2]])) return lt(v[t[3]], v[t[1]]) ? 1 : 3;
  return 2;
}
static inline void unguarded_partition(const float* v, int64_t* t, float pivot, int64_t* ll, int64_t* hh) {
  for (;;) {
    do (*ll)++;
    while (lt(v[t[*ll]], pivot));
    do (*hh)--;
    while (lt(pivot, v[t[*hh]]));
    if (*hh < *ll) break;
    std::swap(t[*ll], t[*hh]);
  }
}
static int introselect(const float* v, int64_t* t, int64_t num, int64_t kth, int64_t* pivots, int64_t* npiv);
static int64_t median_of_median5(const float* v, int64_t* t, int64_t num, int64_t* pivots, int64_t* npiv) {
  int64_t right = num - 1, nmed = (right + 1) / 5, i, subleft;
  for (i = 0, subleft = 0; i < nmed; i++, subleft += 5) {
    int64_t m = median5(v, t + subleft);
    std::swap(t[subleft + m], t[i]);
  }
  if (nmed > 2) introselect(v, t, nmed, nmed / 2, pivots, npiv);
  return nmed / 2;
}
static int dumb_select(const float* v, int64_t* t, int64_t num, int64_t kth) {
  for (int64_t i = 0; i <= kth; i++) {
    int64_t minidx = i;
    float minval = v[t[i]];
    for (int64_t k = i + 1; k < num; k++)
      if (lt(v[t[k]], minval)) {
        minidx = k;
        minval = v[t[k]];
      }
    std::swap(t[i], t[minidx]);
  }
  return 0;
}
static inline int msb(uint64_t u) {
  int d = 0;
  while (u >>= 1) d++;
  return d;
}
static int introselect(const float* v, int64_t* t, int64_t num, int64_t kth, int64_t* pivots, int64_t* npiv) {
  int64_t low = 0, high = num - 1;
  if (npiv == nullptr) pivots = nullptr;
  while (pivots != nullptr && *npiv > 0) {
    if (pivots[*npiv - 1] > kth) {
      high = pivots[*npiv - 1] - 1;
      break;
    } else if (pivots[*npiv - 1] == kth) {
      return 0;
    }
    low = pivots[*npiv - 1] + 1;
    *npiv -= 1;
  }
  if (kth - low < 3) {
    dumb_select(v, t + low, high - low + 1, kth - low);
    store_pivot(kth, kth, pivots, npiv);
    return 0;
  } else if (kth == num - 1) {                                       // float_tag is NaN-aware
    int64_t maxidx = low;
    float maxval = v[t[low]];
    for (int64_t k = low + 1; k < num; k++)
      if (!lt(v[t[k]], maxval)) {
        maxidx = k;
        maxval = v[t[k]];
      }
    std::swap(t[kth], t[maxidx]);
    return 0;
  }
  int depth_limit = msb((uint64_t)num) * 2;
  for (; low + 1 < high;) {
    int64_t ll = low + 1, hh = high;
    if (depth_limit > 0 || hh - ll < 5) {
      const int64_t mid = low + (high - low) / 2;
      median3_swap(v, t, low, mid, high);
    } else {
      int64_t mid = ll + median_of_median5(v, t + ll, hh - ll, nullptr, nullptr);
      std::swap(t[mid], t[low]);
      ll--;
      hh++;
    }
    depth_limit--;
    unguarded_partition(v, t, v[t[low]], &ll, &hh);
    std::swap(t[low], t[hh]);
    if (hh != kth) store_pivot(hh, kth, pivots, npiv);
    if (hh >= kth) high = hh - 1;
    if (hh <= kth) low = ll;
  }
  if (high == low + 1)
    if (lt(v[t[high]], v[t[low]])) std::swap(t[high], t[low]);
  store_pivot(kth, kth, pivots, npiv);
  return 0;
}
// np.argpartition(a, kth) (one kth): the index permutation
static void argpartition(const float* a, int64_t n, int64_t kth, std::vector<int64_t>& idx) {
  idx.resize(n);
  std::iota(idx.begin(), idx.end(), (int64_t)0);
  int64_t pivots[MAX_PIVOT_STACK];
  int64_t npiv = 0;
  introselect(a, idx.data(), n, kth, pivots, &npiv);
}
}  // namespace npsel
static bool G_V6_NPSEL = true;                                       // --v6_numpy_select 0: ties at the cut to the lower index

// ---- y26_common.decode_yolov6 (multi_label=True): per level (largest map first) every (cell, class) whose int8
// logit is above logit(conf) / cls_scale (the fix2float + sigmoid CPU subgraphs of the xmodel are this decode), value
// float32(raw) * cls_scale; more than max_nms 30000 candidates: the 30000 largest logits are kept (NumPy: argpartition,
// order undefined; here ties at the cut go to the lower index and the kept rows stay in level, cell, class order);
// box x1 = (gx + 0.5 - d_l) * stride in float64 from d = float32(raw) * box_scale; score = sigmoid(logit) float32.
static void decode_yolov6(const Model& m, const std::vector<Level>& levels, double conf, V5Scratch& s, std::vector<Det>& out) {
  out.clear();
  s.B.clear();
  s.S.clear();
  s.C.clear();
  s.cl.clear();
  s.ci.clear();
  s.cj.clear();
  s.cv.clear();
  const int nc = m.nc;
  for (size_t li = 0; li < levels.size(); li++) {
    const Level& lv = levels[li];
    const double thr = std::log(conf / (1.0 - conf)) / (double)lv.cls_scale;
    const int na = lv.h * lv.w;
    for (int i = 0; i < na; i++) {
      const int8_t* c2 = lv.cls + (size_t)i * nc;
      for (int j = 0; j < nc; j++)
        if ((double)c2[j] > thr) {
          s.cl.push_back((int)li);
          s.ci.push_back(i);
          s.cj.push_back(j);
          s.cv.push_back((float)c2[j] * lv.cls_scale);
        }
    }
  }
  const int nall = (int)s.cv.size();
  if (nall == 0) return;
  const int max_nms = 30000;
  s.sel.clear();
  if (nall > max_nms && G_V6_NPSEL) {                              // NumPy: top = argpartition(-V, max_nms - 1)[:max_nms]
    s.negv.resize(nall);
    for (int k = 0; k < nall; k++) s.negv[k] = -s.cv[k];
    npsel::argpartition(s.negv.data(), nall, max_nms - 1, s.pidx);
    s.sel.assign(s.pidx.begin(), s.pidx.begin() + max_nms);
  } else if (nall > max_nms) {
    topk_desc(s.cv, max_nms, s.sel);
    std::sort(s.sel.begin(), s.sel.end());
  } else {
    s.sel.resize(nall);
    std::iota(s.sel.begin(), s.sel.end(), 0);
  }
  for (size_t li = 0; li < levels.size(); li++) {
    const Level& lv = levels[li];
    const double st = (double)lv.stride;
    for (int k : s.sel) {
      if (s.cl[k] != (int)li) continue;
      const int i = s.ci[k];
      float x = std::min(50.0f, std::max(-50.0f, s.cv[k]));
      const float sc = 1.0f / (1.0f + std::exp(-x));
      const int8_t* d = lv.box + (size_t)i * 4;
      const float d0 = (float)d[0] * lv.box_scale, d1 = (float)d[1] * lv.box_scale, d2 = (float)d[2] * lv.box_scale,
                  d3 = (float)d[3] * lv.box_scale;
      const int gy = i / lv.w, gx = i % lv.w;
      const double cx = (double)gx + 0.5, cy = (double)gy + 0.5;
      s.B.push_back((cx - (double)d0) * st);
      s.B.push_back((cy - (double)d1) * st);
      s.B.push_back((cx + (double)d2) * st);
      s.B.push_back((cy + (double)d3) * st);
      s.S.push_back(sc);
      s.C.push_back(s.cj[k]);
    }
  }
  nms_classwise(s.B, s.S, s.C, m.iou, m.max_det, s.nms, s.keep);
  for (int k : s.keep) {
    const double* b = &s.B[(size_t)k * 4];
    out.push_back(Det{(float)b[0], (float)b[1], (float)b[2], (float)b[3], s.S[k], s.C[k]});
  }
}

// ---- YOLO11 decode, a port of harness/y11_decode.decode_y11 (NumPy, float32 where NumPy uses float32):
//   candidates  every (anchor, class) whose float32 logit (raw * 2^-fp) is above float32(log(conf / (1 - conf)))
//               (NumPy compares the float32 array with the Python float in float32), in level, anchor, class order
//               (np.nonzero is row-major); more than max_nms (30000): the max_nms largest are kept. NumPy takes
//               them with argpartition (order undefined); here the largest by value, ties to the lower index, kept
//               in the original order -> only rows whose scores tie at the cut can differ.
//   DFL         per anchor and side: x = raw * 2^-fp (float32), e = exp(x - max x) (glibc expf, = NumPy's float32 exp
//               on the board), d = sum(e * k) / sum(e) with NumPy's pairwise float32 sum of 16 terms
//               (8 accumulators: r[j] = a[j] + a[j + 8], then ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))).
//   box         float32((gx + 0.5 - d_l) * stride ) in float64, as NumPy computes it before astype(float32).
//   score       1 / (1 + exp(-clip(logit, -50, 50))) in float32.
//   NMS         nms_classwise(IoU 0.7, max_det): the same port y26_common.nms_classwise has (OFA gate).
struct Y11Scratch {
  std::vector<int> L, I, J, top;
  std::vector<float> V;
  std::vector<double> B;
  std::vector<float> S;
  std::vector<int> C, keep;
  NmsScratch nms;
};

static inline float pw_sum16(const float* a) {                       // NumPy FLOAT_pairwise_sum, n = 16
  float r[8];
  for (int j = 0; j < 8; j++) r[j] = a[j];
  for (int j = 0; j < 8; j++) r[j] += a[8 + j];
  float res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
  return 0.0f + res;                                                 // add.reduce starts from the identity 0
}

static inline void dfl4(const int8_t* b, float sc, float* d) {      // y11_decode._dfl of one anchor
  static const float KF[REG_MAX] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
  for (int side = 0; side < 4; side++) {
    float x[REG_MAX], e[REG_MAX], ek[REG_MAX];
    float mx = -INFINITY;
    for (int k = 0; k < REG_MAX; k++) {
      x[k] = (float)b[side * REG_MAX + k] * sc;
      mx = std::max(mx, x[k]);
    }
    for (int k = 0; k < REG_MAX; k++) {
      e[k] = std::exp(x[k] - mx);
      ek[k] = e[k] * KF[k];
    }
    d[side] = pw_sum16(ek) / pw_sum16(e);
  }
}

static void decode_y11(const std::vector<Level>& levels, double conf, int max_det, int nc, double iou_thr, Y11Scratch& s,
                       std::vector<Det>& out, int max_nms = 30000) {
  out.clear();
  s.L.clear();
  s.I.clear();
  s.J.clear();
  s.V.clear();
  const float thr = (float)std::log(conf / (1.0 - conf));
  for (size_t li = 0; li < levels.size(); li++) {
    const Level& lv = levels[li];
    int qmin = 128;                                                  // smallest raw value whose float32 logit is above thr
    for (int q = -128; q < 128; q++)
      if ((float)q * lv.cls_scale > thr) {
        qmin = q;
        break;
      }
    if (qmin > 127) continue;
    const size_t na = (size_t)lv.h * lv.w;
    const int8_t* c = lv.cls;
    for (size_t i = 0; i < na; i++, c += nc) {
      int8_t mx;
      if (nc == 80) {
        int8x16_t v = vmaxq_s8(vmaxq_s8(vld1q_s8(c), vld1q_s8(c + 16)), vmaxq_s8(vld1q_s8(c + 32), vld1q_s8(c + 48)));
        mx = vmaxvq_s8(vmaxq_s8(v, vld1q_s8(c + 64)));
      } else {
        mx = c[0];
        for (int k = 1; k < nc; k++) mx = std::max(mx, c[k]);
      }
      if ((int)mx < qmin) continue;
      for (int j = 0; j < nc; j++)
        if ((int)c[j] >= qmin) {
          s.L.push_back((int)li);
          s.I.push_back((int)i);
          s.J.push_back(j);
          s.V.push_back((float)c[j] * lv.cls_scale);
        }
    }
  }
  if (s.V.empty()) return;
  size_t nv = s.V.size();
  if (nv > (size_t)max_nms) {                                        // keep the max_nms largest, original order
    topk_desc(s.V, max_nms, s.top);
    std::sort(s.top.begin(), s.top.end());
    std::vector<int> L2, I2, J2;
    std::vector<float> V2;
    for (int t : s.top) {
      L2.push_back(s.L[t]);
      I2.push_back(s.I[t]);
      J2.push_back(s.J[t]);
      V2.push_back(s.V[t]);
    }
    s.L.swap(L2);
    s.I.swap(I2);
    s.J.swap(J2);
    s.V.swap(V2);
    nv = s.V.size();
  }
  s.B.resize(nv * 4);
  s.S.resize(nv);
  s.C.resize(nv);
  size_t o = 0;
  for (size_t li = 0; li < levels.size(); li++) {                    // level by level, as decode_y11 concatenates them
    const Level& lv = levels[li];
    const double st = (double)lv.stride;
    int last = -1;
    float d[4] = {0, 0, 0, 0};
    for (size_t p = 0; p < nv; p++) {
      if (s.L[p] != (int)li) continue;
      const int i = s.I[p];
      if (i != last) {
        dfl4(lv.dfl + (size_t)i * 4 * REG_MAX, lv.dfl_scale, d);
        last = i;
      }
      const double cx = (double)(i % lv.w) + 0.5, cy = (double)(i / lv.w) + 0.5;
      s.B[o * 4 + 0] = (double)(float)((cx - (double)d[0]) * st);
      s.B[o * 4 + 1] = (double)(float)((cy - (double)d[1]) * st);
      s.B[o * 4 + 2] = (double)(float)((cx + (double)d[2]) * st);
      s.B[o * 4 + 3] = (double)(float)((cy + (double)d[3]) * st);
      float x = std::min(50.0f, std::max(-50.0f, s.V[p]));
      s.S[o] = 1.0f / (1.0f + std::exp(-x));
      s.C[o] = s.J[p];
      o++;
    }
  }
  nms_classwise(s.B, s.S, s.C, iou_thr, max_det, s.nms, s.keep);
  for (int k : s.keep) {
    const double* b = &s.B[(size_t)k * 4];
    out.push_back(Det{(float)b[0], (float)b[1], (float)b[2], (float)b[3], s.S[k], s.C[k]});
  }
}

// bench_board.anchors_for_tensors
static void anchors_for_tensors(const Proto& p, const std::vector<TInfo>& out, Model& m) {
  static const float def[3][6] = {{10, 13, 16, 30, 33, 23}, {30, 61, 62, 45, 59, 119}, {116, 90, 156, 198, 373, 326}};
  const int n = (int)out.size();
  if (p.biases.empty()) {
    for (int i = 0; i < 3; i++) m.anchors.push_back(std::vector<float>(def[i], def[i] + 6));
    m.anchor_note = "no biases in the prototxt: built-in yolov5 anchors";
    return;
  }
  int na = p.anchor_cnt.empty() ? 3 : (int)p.anchor_cnt[0];
  std::vector<std::vector<float>> groups;
  for (size_t i = 0; i + 2 * na <= p.biases.size(); i += 2 * na)
    groups.push_back(std::vector<float>(p.biases.begin() + i, p.biases.begin() + i + 2 * na));
  if ((int)groups.size() != n) die("prototxt anchor groups != xmodel outputs");
  std::vector<int> order_h(n);
  std::iota(order_h.begin(), order_h.end(), 0);
  std::stable_sort(order_h.begin(), order_h.end(), [&](int a, int b) { return out[a].shape[1] > out[b].shape[1]; });
  std::vector<int> hit;
  for (auto& ln : p.layer_name) {
    int f = -1;
    for (int i = 0; i < n; i++)
      if (out[i].name.find(ln) != std::string::npos) {
        f = i;
        break;
      }
    hit.push_back(f);
  }
  std::set<int> uniq(hit.begin(), hit.end());
  if ((int)p.layer_name.size() != n || uniq.count(-1) || (int)uniq.size() != n) {
    m.anchors = groups;
    m.anchor_note = "layer_name not matched: biases in file order, largest map first";
    return;
  }
  std::map<int, std::vector<float>> by_tensor;
  for (int j = 0; j < n; j++) by_tensor[hit[n - 1 - j]] = groups[j];
  for (int ti : order_h) m.anchors.push_back(by_tensor[ti]);
  m.anchor_note = m.anchors == groups ? "anchors by layer_name" : "anchors by layer_name (DIFFERENT from file order)";
}

// ------------------------------------------------------------------------------------------------ engine
static const uint32_t R_CTRL = 0x00, R_STATUS = 0x04, R_ID = 0x08, R_VERSION = 0x0C, R_SCRATCH = 0x10, R_CYCLES = 0x38,
                      R_ERR = 0x3C, R_BUILD = 0x40, R_CHK = 0x44, R_BUILD2 = 0x48, R_DBG = 0x50;
static const uint32_t CFG_OFF[9] = {0x14, 0x18, 0x1C, 0x20, 0x24, 0x28, 0x2C, 0x30, 0x34};
static const char* CFG_NAME[9] = {"IN_ADDR", "OUT_O", "OUT_V", "N_TOK", "N_HEADS", "KMUL", "KSH", "OSH", "VSH"};
static const uint32_t ENG_BASE = 0xB0000000u, ID_VAL = 0x59323641u;
static const uint64_t DDR_LOW_END = 0x80000000ull;
static const int KD = 32, HD = 64, REC = 128;

struct EngJob {
  uint32_t v[9];
  int n, nh;
};

struct Engine {
  volatile uint32_t* reg = nullptr;
  double mhz = 150.0, overshoot_s = 60e-6, timeout_s = 3.0;
  bool wait_sleep = true;
  std::timed_mutex mu;
  uint32_t shadow[9];
  bool shadow_ok[9] = {false, false, false, false, false, false, false, false, false};
  std::map<std::pair<int, int>, double> hw_s;
  std::pair<int, int> key;
  double t_start = 0;
  std::string abort_msg;
  long runs = 0;
  int eb = 10, q_par = 0, n_max = 0;

  uint32_t rd(uint32_t off) { return reg[off / 4]; }
  void wr(uint32_t off, uint32_t v) { reg[off / 4] = v; }

  void open_regs(double eng_mhz, bool sleep_wait) {
    mhz = eng_mhz;
    wait_sleep = sleep_wait;
    int fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (fd < 0) die("cannot open /dev/mem (run as root)");
    void* p = mmap(nullptr, 0x1000, PROT_READ | PROT_WRITE, MAP_SHARED, fd, ENG_BASE);
    if (p == MAP_FAILED) die("mmap of the engine registers failed");
    reg = (volatile uint32_t*)p;
    uint32_t idv = rd(R_ID), st = rd(R_STATUS), err = rd(R_ERR), build = rd(R_BUILD), build2 = rd(R_BUILD2), ver = rd(R_VERSION);
    eb = (build >> 24) & 0xFF;
    q_par = (build >> 16) & 0xFF;
    n_max = build & 0xFFFF;
    printf("ENGINE_REGS ID 0x%08x VERSION 0x%08x BUILD 0x%08x (EB %d Q_PAR %d N_MAX %d) BUILD2 0x%08x STATUS 0x%x ERR 0x%x "
           "clock %.3f MHz\n", idv, ver, build, eb, q_par, n_max, build2, st, err, mhz);
    fflush(stdout);
    if (idv != ID_VAL) die("engine ID is not 0x59323641");
    if (st & 0x09) die("engine not idle after the overlay load");
    for (uint32_t v : {0xA5A55A5Au, 0x12345678u}) {
      wr(R_SCRATCH, v);
      if (rd(R_SCRATCH) != v) die("engine SCRATCH read-back differs");
    }
  }

  void configure_checked(const EngJob& j) {
    std::lock_guard<std::timed_mutex> lk(mu);
    for (int k = 0; k < 9; k++) {
      wr(CFG_OFF[k], j.v[k]);
      uint32_t g = rd(CFG_OFF[k]);
      if (g != j.v[k]) die(std::string("engine register ") + CFG_NAME[k] + " read-back differs");
      shadow[k] = j.v[k];
      shadow_ok[k] = true;
    }
  }

  // takes the engine, writes the registers that differ from the last run, START. Returns the lock wait (s).
  double start(const EngJob& j) {
    double t0 = now();
    if (!mu.try_lock_for(std::chrono::seconds(20))) throw std::runtime_error("engine lock not free after 20 s");
    double t1 = now();
    if (!abort_msg.empty()) {
      mu.unlock();
      throw std::runtime_error("engine stopped earlier: " + abort_msg);
    }
    for (int k = 0; k < 9; k++)
      if (!shadow_ok[k] || shadow[k] != j.v[k]) {
        wr(CFG_OFF[k], j.v[k]);
        shadow[k] = j.v[k];
        shadow_ok[k] = true;
      }
    key = {j.n, j.nh};
    wr(R_CTRL, 1);
    t_start = now();
    return t1 - t0;
  }

  // waits for DONE, reads CYCLES and CHK, gives the engine back. Never resets the engine.
  void finish(double& wall, uint32_t& cyc, uint32_t& chk) {
    const double ts = t_start;
    if (wait_sleep) {
      auto it = hw_s.find(key);
      double rem = (it == hw_s.end() ? 0.0 : it->second) - overshoot_s - (now() - ts);
      if (rem > 20e-6) std::this_thread::sleep_for(std::chrono::duration<double>(rem));
    }
    uint32_t st;
    double t;
    for (;;) {
      st = rd(R_STATUS);
      t = now();
      if (st & 0x2) break;
      if (t - ts > timeout_s) {
        char b[200];
        snprintf(b, sizeof b, "run did not finish in %.1f s: STATUS 0x%x DBG 0x%x ERR 0x%x (no reset issued)", timeout_s, st,
                 rd(R_DBG), rd(R_ERR));
        abort_msg = b;
        stage(std::string("ENGINE_TIMEOUT ") + b);
        mu.unlock();
        throw std::runtime_error(abort_msg);
      }
    }
    cyc = rd(R_CYCLES);
    if (st & 0x4) {
      char b[120];
      snprintf(b, sizeof b, "ERR 0x%x STATUS 0x%x after a run", rd(R_ERR), st);
      abort_msg = b;
      stage(std::string("ENGINE_ERR ") + b);
      mu.unlock();
      throw std::runtime_error(abort_msg);
    }
    chk = rd(R_CHK);
    hw_s[key] = cyc / (mhz * 1e6);
    runs++;
    wall = t - ts;
    mu.unlock();
  }
};

struct Bo {                                                           // pynq.allocate(cacheable=1) equivalent
  xclBufferHandle h = 0;
  int8_t* p = nullptr;
  uint64_t pa = 0;
  size_t sz = 0;
};

struct XrtMem {
  xclDeviceHandle dev = nullptr;
  unsigned memidx = 0;
  void open_dev(unsigned idx) {
    memidx = idx;
    dev = xclOpen(0, nullptr, XCL_QUIET);
    if (!dev) die("xclOpen(0) failed");
  }
  Bo alloc(size_t bytes) {
    Bo b;
    b.sz = (bytes + 4095) / 4096 * 4096;
    b.h = xclAllocBO(dev, b.sz, 0, memidx | XCL_BO_FLAGS_CACHEABLE);
    if ((unsigned)b.h >= 0x80000000u) die("xclAllocBO failed");
    b.p = (int8_t*)xclMapBO(dev, b.h, true);
    if (!b.p || (void*)b.p == MAP_FAILED) die("xclMapBO failed");
    xclBOProperties prop;
    if (xclGetBOProperties(dev, b.h, &prop)) die("xclGetBOProperties failed");
    b.pa = prop.paddr;
    if (b.pa % 4096 || b.pa + b.sz > DDR_LOW_END) die("engine buffer is not page-aligned below 2 GB");
    memset(b.p, 0, b.sz);
    flush(b);                                                        // the last CPU write to o and v, flushed
    return b;
  }
  void flush(const Bo& b) {
    if (xclSyncBO(dev, b.h, XCL_BO_SYNC_BO_TO_DEVICE, b.sz, 0)) throw std::runtime_error("xclSyncBO to device failed");
  }
  void invalidate(const Bo& b) {
    if (xclSyncBO(dev, b.h, XCL_BO_SYNC_BO_FROM_DEVICE, b.sz, 0)) throw std::runtime_error("xclSyncBO from device failed");
  }
};

// attn_golden.kmul_ksh
static void kmul_ksh(double scale, int fq, int& kmul, int& ksh) {
  double beta = scale * std::pow(2.0, -2 * fq) * std::log2(M_E) * 256.0;
  ksh = 15 - (int)std::floor(std::log2(beta));
  ksh = std::max(0, std::min(31, ksh));
  kmul = (int)std::nearbyint(beta * std::pow(2.0, ksh));
  if (kmul >= 65536 && ksh > 0) {
    ksh -= 1;
    kmul = (int)std::nearbyint(beta * std::pow(2.0, ksh));
  }
  if (!(kmul > 0 && kmul < 65536)) die("KMUL out of range");
}

// attn_golden.attn_engine: the integer definition of one block (SPEC section 2). x [N, nh*128] -> o, w [N, nh*64]
static void golden_block(const int8_t* x, int n, int nh, int kmul, int ksh, int osh, int vsh, int eb, int8_t* o, int8_t* w) {
  std::vector<int32_t> S((size_t)n);
  std::vector<int64_t> E((size_t)n);
  for (int h = 0; h < nh; h++) {
    for (int i = 0; i < n; i++) {
      const int8_t* q = x + ((size_t)i * nh + h) * REC;
      int32_t mx = INT32_MIN;
      for (int j = 0; j < n; j++) {
        const int8_t* k = x + ((size_t)j * nh + h) * REC + KD;
        int32_t acc = 0;
        for (int d = 0; d < KD; d++) acc += (int32_t)q[d] * (int32_t)k[d];
        S[j] = acc;
        mx = std::max(mx, acc);
      }
      int64_t z = 0;
      int64_t A[HD];
      for (int c = 0; c < HD; c++) A[c] = 0;
      for (int j = 0; j < n; j++) {
        int64_t t = (int64_t)mx - S[j];
        int64_t u = std::min<int64_t>((t * (int64_t)kmul) >> ksh, 8191);
        int64_t f = u & 255, g = u >> 8;
        int64_t she = 16 - eb + g;
        int64_t e = (g > eb + 1) ? 0 : ((Y26_EXP_LUT[f] + ((int64_t)1 << (she - 1))) >> she);
        E[j] = e;
        z += e;
        if (e) {
          const int8_t* v = x + ((size_t)j * nh + h) * REC + 2 * KD;
          for (int c = 0; c < HD; c++) A[c] += e * (int64_t)v[c];
        }
      }
      int bl = 0;
      while (bl < 40 && z >= ((int64_t)1 << bl)) bl++;
      int64_t r = std::min<int64_t>((((int64_t)1) << (16 + bl)) / z, 131071);
      int64_t sho = std::min<int64_t>(16 + bl - osh, eb + 34);
      int8_t* oo = o + ((size_t)i * nh + h) * HD;
      for (int c = 0; c < HD; c++) {
        int64_t val = (A[c] * r + ((int64_t)1 << (sho - 1))) >> sho;
        oo[c] = (int8_t)std::min<int64_t>(127, std::max<int64_t>(-128, val));
      }
      const int8_t* v = x + ((size_t)i * nh + h) * REC + 2 * KD;
      int8_t* ww = w + ((size_t)i * nh + h) * HD;
      for (int c = 0; c < HD; c++) {
        int32_t val = vsh >= 0 ? ((int32_t)v[c] << vsh) : (((int32_t)v[c] + (1 << (-vsh - 1))) >> (-vsh));
        ww[c] = (int8_t)std::min(127, std::max(-128, val));
      }
    }
  }
}

// attn_golden.checksum: every W beat in bus order (per head: v of all tokens, then o of all tokens)
static uint32_t golden_checksum(const int8_t* o, const int8_t* w, int n, int nh) {
  uint32_t chk = 0;
  for (int h = 0; h < nh; h++)
    for (const int8_t* arr : {w, o})
      for (int tok = 0; tok < n; tok++) {
        const uint8_t* rec = (const uint8_t*)arr + ((size_t)tok * nh + h) * HD;
        for (int b = 0; b < HD / 16; b++) {
          uint32_t fold = 0;
          for (int wd = 0; wd < 4; wd++) {
            const uint8_t* q = rec + 16 * b + 4 * wd;
            fold ^= (uint32_t)q[0] | ((uint32_t)q[1] << 8) | ((uint32_t)q[2] << 16) | ((uint32_t)q[3] << 24);
          }
          chk = ((chk << 1) | (chk >> 31)) ^ fold;
        }
      }
  return chk;
}

// ------------------------------------------------------------------------------------------------ CPU attention
// Thread pool for the attention work units. run(total, fn) hands units 0..total-1 to the caller and the helpers; it
// returns when every unit is done and no helper still holds the job (users counter, changed under the lock).
struct AttnPool {
  struct Job {
    const std::function<void(int)>* fn;
    int total;
    std::atomic<int> next{0}, done{0};
    int users = 0;
  };
  std::vector<std::thread> th;
  std::mutex mu;
  std::condition_variable cv, cvd;
  std::deque<Job*> q;
  bool quit = false;
  explicit AttnPool(int helpers) {
    for (int i = 0; i < helpers; i++) th.emplace_back([this] { loop(); });
  }
  ~AttnPool() {
    {
      std::lock_guard<std::mutex> lk(mu);
      quit = true;
    }
    cv.notify_all();
    for (auto& t : th) t.join();
  }
  void loop() {
    for (;;) {
      Job* j;
      {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return quit || !q.empty(); });
        if (quit) return;
        j = q.front();
        j->users++;
      }
      for (;;) {
        int k = j->next.fetch_add(1);
        if (k >= j->total) break;
        (*j->fn)(k);
        j->done.fetch_add(1);
      }
      {
        std::lock_guard<std::mutex> lk(mu);
        if (!q.empty() && q.front() == j) q.pop_front();
        j->users--;
      }
      cvd.notify_all();
    }
  }
  void run(int total, const std::function<void(int)>& fn) {
    if (th.empty() || total <= 1) {
      for (int k = 0; k < total; k++) fn(k);
      return;
    }
    Job j;
    j.fn = &fn;
    j.total = total;
    {
      std::lock_guard<std::mutex> lk(mu);
      q.push_back(&j);
    }
    cv.notify_all();
    for (;;) {
      int k = j.next.fetch_add(1);
      if (k >= total) break;
      fn(k);
      j.done.fetch_add(1);
    }
    std::unique_lock<std::mutex> lk(mu);
    auto it = std::find(q.begin(), q.end(), &j);
    if (it != q.end()) q.erase(it);
    cvd.wait(lk, [&] { return j.done.load() == total && j.users == 0; });
  }
};
static std::map<int, std::unique_ptr<AttnPool>> G_POOLS;               // threads -> pool (threads - 1 helpers)
static std::mutex G_POOLS_MU;
static AttnPool* attn_pool(int threads) {
  std::lock_guard<std::mutex> lk(G_POOLS_MU);
  auto& p = G_POOLS[threads];
  if (!p) p.reset(new AttnPool(std::max(threads - 1, 0)));
  return p.get();
}

// u -> e of the engine (attn_golden): e = 0 if g > eb + 1, else (LUT[f] + 2^(she-1)) >> she, f = u & 255, g = u >> 8,
// she = 16 - eb + g; u = min((t * kmul) >> ksh, 8191) is already clipped, so 8192 entries cover every u.
static uint16_t G_ETAB[8192];
static int G_ETAB_EB = -1, G_ETAB_MAX = 0;
static std::mutex G_ETAB_MU;
static void make_etab(int eb) {
  std::lock_guard<std::mutex> lk(G_ETAB_MU);
  if (G_ETAB_EB == eb) return;
  int mx = 0;
  for (int u = 0; u < 8192; u++) {
    int64_t f = u & 255, g = u >> 8;
    int64_t she = 16 - eb + g;
    int64_t e = (g > eb + 1) ? 0 : ((Y26_EXP_LUT[f] + ((int64_t)1 << (she - 1))) >> she);
    if (e < 0 || e > 65535) die("exponent table value outside 16 bits");
    G_ETAB[u] = (uint16_t)e;
    mx = std::max(mx, (int)e);
  }
  G_ETAB_MAX = mx;
  G_ETAB_EB = eb;
}

// The output stage of golden_block for one (query, head): A (int32 here, int64 in golden_block: equal, the range is
// checked by neon_ok) -> o; v -> w. Copied from golden_block, same int64 arithmetic.
static inline void attn_out_row(const int8_t* x, int n, int nh, int i, int h, const int32_t* A, int64_t z, int osh, int vsh, int eb,
                                int8_t* o, int8_t* w) {
  (void)n;
  int bl = 0;
  while (bl < 40 && z >= ((int64_t)1 << bl)) bl++;
  int64_t r = std::min<int64_t>((((int64_t)1) << (16 + bl)) / z, 131071);
  int64_t sho = std::min<int64_t>(16 + bl - osh, eb + 34);
  int8_t* oo = o + ((size_t)i * nh + h) * HD;
  for (int c = 0; c < HD; c++) {
    int64_t val = ((int64_t)A[c] * r + ((int64_t)1 << (sho - 1))) >> sho;
    oo[c] = (int8_t)std::min<int64_t>(127, std::max<int64_t>(-128, val));
  }
  const int8_t* v = x + ((size_t)i * nh + h) * REC + 2 * KD;
  int8_t* ww = w + ((size_t)i * nh + h) * HD;
  for (int c = 0; c < HD; c++) {
    int32_t val = vsh >= 0 ? ((int32_t)v[c] << vsh) : (((int32_t)v[c] + (1 << (-vsh - 1))) >> (-vsh));
    ww[c] = (int8_t)std::min(127, std::max(-128, val));
  }
}

// NEON is exact only while e fits int16 for vmlal_n_s16 and sum_j e * v fits int32
static bool neon_ok(int n, int eb) {
  make_etab(eb);
  return G_ETAB_MAX <= 32767 && (int64_t)n * G_ETAB_MAX * 128 < ((int64_t)1 << 31);
}

// NEON INT8 attention, query rows [i0, i1) of head h. nnz (optional): number of e != 0.
static void neon_unit(const int8_t* x, int n, int nh, int h, int i0, int i1, int kmul, int ksh, int osh, int vsh, int eb,
                      int8_t* o, int8_t* w, long* nnz) {
  thread_local std::vector<int32_t> Sb, Ub;
  if ((int)Sb.size() < n + 4) {
    Sb.resize(n + 4);
    Ub.resize(n + 4);
  }
  int32_t* S = Sb.data();
  int32_t* U = Ub.data();
  const int32x4_t kmv = vdupq_n_s32(kmul);
  const int64x2_t shv = vdupq_n_s64(-(int64_t)ksh);
  const int32x4_t cap = vdupq_n_s32(8191);
  long nz = 0;
  for (int i = i0; i < i1; i++) {
    const int8_t* q = x + ((size_t)i * nh + h) * REC;
    const int8x16_t q0 = vld1q_s8(q), q1 = vld1q_s8(q + 16);
    const int8x8_t q0l = vget_low_s8(q0), q1l = vget_low_s8(q1);
    int32x4_t vmx = vdupq_n_s32(INT32_MIN);
    int j = 0;
    for (; j + 4 <= n; j += 4) {                                      // S[j..j+3] = q . k_j, exact (int16 products, int32 sums)
      int32x4_t a[4];
      for (int u = 0; u < 4; u++) {
        const int8_t* k = x + ((size_t)(j + u) * nh + h) * REC + KD;
        const int8x16_t k0 = vld1q_s8(k), k1 = vld1q_s8(k + 16);
        int32x4_t s = vpaddlq_s16(vmull_s8(q0l, vget_low_s8(k0)));
        s = vpadalq_s16(s, vmull_high_s8(q0, k0));
        s = vpadalq_s16(s, vmull_s8(q1l, vget_low_s8(k1)));
        s = vpadalq_s16(s, vmull_high_s8(q1, k1));
        a[u] = s;
      }
      const int32x4_t r = vpaddq_s32(vpaddq_s32(a[0], a[1]), vpaddq_s32(a[2], a[3]));
      vst1q_s32(S + j, r);
      vmx = vmaxq_s32(vmx, r);
    }
    int32_t mx = vmaxvq_s32(vmx);
    for (; j < n; j++) {
      const int8_t* k = x + ((size_t)j * nh + h) * REC + KD;
      int32_t acc = 0;
      for (int d = 0; d < KD; d++) acc += (int32_t)q[d] * (int32_t)k[d];
      S[j] = acc;
      mx = std::max(mx, acc);
    }
    const int32x4_t mxv = vdupq_n_s32(mx);
    j = 0;
    for (; j + 4 <= n; j += 4) {                                      // u = min((t * kmul) >> ksh, 8191), t = mx - S >= 0
      const int32x4_t t = vsubq_s32(mxv, vld1q_s32(S + j));
      int64x2_t p0 = vmull_s32(vget_low_s32(t), vget_low_s32(kmv));
      int64x2_t p1 = vmull_high_s32(t, kmv);
      p0 = vshlq_s64(p0, shv);
      p1 = vshlq_s64(p1, shv);
      vst1q_s32(U + j, vminq_s32(vcombine_s32(vqmovn_s64(p0), vqmovn_s64(p1)), cap));
    }
    for (; j < n; j++) {
      int64_t t = (int64_t)mx - S[j];
      U[j] = (int32_t)std::min<int64_t>((t * (int64_t)kmul) >> ksh, 8191);
    }
    int32x4_t acc[16];
    for (int c = 0; c < 16; c++) acc[c] = vdupq_n_s32(0);
    int64_t z = 0;
    for (j = 0; j < n; j++) {
      const int e = G_ETAB[U[j]];
      if (!e) continue;
      z += e;
      nz++;
      const int16_t ee = (int16_t)e;
      const int8_t* v = x + ((size_t)j * nh + h) * REC + 2 * KD;
      for (int b = 0; b < 4; b++) {
        const int8x16_t vv = vld1q_s8(v + 16 * b);
        const int16x8_t lo = vmovl_s8(vget_low_s8(vv)), hi = vmovl_high_s8(vv);
        acc[4 * b] = vmlal_n_s16(acc[4 * b], vget_low_s16(lo), ee);
        acc[4 * b + 1] = vmlal_high_n_s16(acc[4 * b + 1], lo, ee);
        acc[4 * b + 2] = vmlal_n_s16(acc[4 * b + 2], vget_low_s16(hi), ee);
        acc[4 * b + 3] = vmlal_high_n_s16(acc[4 * b + 3], hi, ee);
      }
    }
    int32_t A[HD];
    for (int c = 0; c < 16; c++) vst1q_s32(A + 4 * c, acc[c]);
    attn_out_row(x, n, nh, i, h, A, z, osh, vsh, eb, o, w);
  }
  if (nnz) *nnz += nz;
}

// NEON v2 (same integer definition, faster): k and v of the head packed contiguously once per unit (8 KB + 16 KB at
// 256 tokens: L1-resident; in x they sit 512 bytes apart, every query streamed them from L2); q.k with two products per int16 lane
// (vmull_s8 + vmlal_high_s8, then vpaddlq / vpadalq to int32): a lane overflows only when q[l] = q[l+8] = -128 AND
// k[l] = k[l+8] = -128, so a query with q[l] = q[l+8] = -128 for some l takes the four-product-safe v1 form; the
// nonzero e are compacted first (no data-dependent branch in the e * v loop).
static std::atomic<long> G_NEON_SAFEQ{0};
static bool G_NEON_V16 = true;                                     // --neon_v16 0: widen v in the e*v loop instead of once per unit
static bool G_PHASE_PROF = false;                                   // --phase_prof 1: time the phases of neon_unit_v2 (attnbench, 1 thread)
static double G_PH[5] = {0, 0, 0, 0, 0};                             // pack, q.k, u, compaction, e*v + output (s)
static void neon_unit_v2(const int8_t* x, int n, int nh, int h, int i0, int i1, int kmul, int ksh, int osh, int vsh, int eb,
                         int8_t* o, int8_t* w, long* nnz) {
  thread_local std::vector<int32_t> Sb, Ub, Jb;
  double tp0 = G_PHASE_PROF ? now() : 0, tp = 0, tq = 0;
  thread_local std::vector<int16_t> Eb, V16b;
  thread_local std::vector<int8_t> K8b, V8b;
  if ((int)Sb.size() < n + 4) {
    Sb.resize(n + 4);
    Ub.resize(n + 4);
    Jb.resize(n + 4);
    Eb.resize(n + 4);
  }
  K8b.resize((size_t)n * KD + 64);
  V8b.resize((size_t)n * HD + 64);
  if (G_NEON_V16) V16b.resize((size_t)n * HD + 64);
  int16_t* V16 = V16b.data();
  int32_t* S = Sb.data();
  int32_t* U = Ub.data();
  int32_t* J = Jb.data();
  int16_t* E = Eb.data();
  int8_t* K8 = K8b.data();
  int8_t* V8 = V8b.data();
  for (int j = 0; j < n; j++) {
    const int8_t* r = x + ((size_t)j * nh + h) * REC;
    memcpy(K8 + (size_t)j * KD, r + KD, KD);
    memcpy(V8 + (size_t)j * HD, r + 2 * KD, HD);
    if (G_NEON_V16)
      for (int b = 0; b < 4; b++) {
        const int8x16_t vv = vld1q_s8(r + 2 * KD + 16 * b);
        vst1q_s16(V16 + (size_t)j * HD + 16 * b, vmovl_s8(vget_low_s8(vv)));
        vst1q_s16(V16 + (size_t)j * HD + 16 * b + 8, vmovl_high_s8(vv));
      }
  }
  // int32 form of u: e = 0 for every u >= zu = (eb + 2) * 256, i.e. for every t >= tz; with t clipped to tz the product
  // t * kmul stays below 2^31 when tz * kmul does, and (t * kmul) >> ksh is then the same value as in int64
  const int64_t zu = (int64_t)(eb + 2) * 256;
  const int64_t tz = ((zu << ksh) + kmul - 1) / kmul;
  const bool u32 = tz * (int64_t)kmul < ((int64_t)1 << 31) && zu <= 8191;
  const int32x4_t tzv = vdupq_n_s32((int32_t)std::min<int64_t>(tz, INT32_MAX));
  const int32x4_t nshv = vdupq_n_s32(-ksh);
  if (G_PHASE_PROF) { tq = now(); G_PH[0] += tq - tp0; tp = tq; }
  const int32x4_t kmv = vdupq_n_s32(kmul);
  const int64x2_t shv = vdupq_n_s64(-(int64_t)ksh);
  const int32x4_t cap = vdupq_n_s32(8191);
  long nz = 0;
  for (int i = i0; i < i1; i++) {
    const int8_t* q = x + ((size_t)i * nh + h) * REC;
    bool safe = true;
    for (int l = 0; l < 8 && safe; l++)
      if ((q[l] == -128 && q[l + 8] == -128) || (q[16 + l] == -128 && q[24 + l] == -128)) safe = false;
    const int8x16_t q0 = vld1q_s8(q), q1 = vld1q_s8(q + 16);
    const int8x8_t q0l = vget_low_s8(q0), q1l = vget_low_s8(q1);
    int32x4_t vmx = vdupq_n_s32(INT32_MIN);
    int j = 0;
    if (safe) {
      for (; j + 4 <= n; j += 4) {
        int32x4_t a[4];
        for (int u = 0; u < 4; u++) {
          const int8_t* k = K8 + (size_t)(j + u) * KD;
          const int8x16_t k0 = vld1q_s8(k), k1 = vld1q_s8(k + 16);
          int16x8_t p0 = vmull_s8(q0l, vget_low_s8(k0));
          int16x8_t p1 = vmull_s8(q1l, vget_low_s8(k1));
          p0 = vmlal_high_s8(p0, q0, k0);
          p1 = vmlal_high_s8(p1, q1, k1);
          a[u] = vpadalq_s16(vpaddlq_s16(p0), p1);
        }
        const int32x4_t r = vpaddq_s32(vpaddq_s32(a[0], a[1]), vpaddq_s32(a[2], a[3]));
        vst1q_s32(S + j, r);
        vmx = vmaxq_s32(vmx, r);
      }
    } else {
      G_NEON_SAFEQ++;
      for (; j + 4 <= n; j += 4) {
        int32x4_t a[4];
        for (int u = 0; u < 4; u++) {
          const int8_t* k = K8 + (size_t)(j + u) * KD;
          const int8x16_t k0 = vld1q_s8(k), k1 = vld1q_s8(k + 16);
          int32x4_t s = vpaddlq_s16(vmull_s8(q0l, vget_low_s8(k0)));
          s = vpadalq_s16(s, vmull_high_s8(q0, k0));
          s = vpadalq_s16(s, vmull_s8(q1l, vget_low_s8(k1)));
          s = vpadalq_s16(s, vmull_high_s8(q1, k1));
          a[u] = s;
        }
        const int32x4_t r = vpaddq_s32(vpaddq_s32(a[0], a[1]), vpaddq_s32(a[2], a[3]));
        vst1q_s32(S + j, r);
        vmx = vmaxq_s32(vmx, r);
      }
    }
    int32_t mx = vmaxvq_s32(vmx);
    for (; j < n; j++) {
      const int8_t* k = K8 + (size_t)j * KD;
      int32_t acc = 0;
      for (int d = 0; d < KD; d++) acc += (int32_t)q[d] * (int32_t)k[d];
      S[j] = acc;
      mx = std::max(mx, acc);
    }
    if (G_PHASE_PROF) { tq = now(); G_PH[1] += tq - tp; tp = tq; }
    const int32x4_t mxv = vdupq_n_s32(mx);
    j = 0;
    if (u32)
      for (; j + 4 <= n; j += 4) {
        const int32x4_t t = vminq_s32(vsubq_s32(mxv, vld1q_s32(S + j)), tzv);
        vst1q_s32(U + j, vminq_s32(vshlq_s32(vmulq_s32(t, kmv), nshv), cap));
      }
    else
      for (; j + 4 <= n; j += 4) {
        const int32x4_t t = vsubq_s32(mxv, vld1q_s32(S + j));
        int64x2_t p0 = vmull_s32(vget_low_s32(t), vget_low_s32(kmv));
        int64x2_t p1 = vmull_high_s32(t, kmv);
        p0 = vshlq_s64(p0, shv);
        p1 = vshlq_s64(p1, shv);
        vst1q_s32(U + j, vminq_s32(vcombine_s32(vqmovn_s64(p0), vqmovn_s64(p1)), cap));
      }
    for (; j < n; j++) {
      int64_t t = (int64_t)mx - S[j];
      U[j] = (int32_t)std::min<int64_t>((t * (int64_t)kmul) >> ksh, 8191);
    }
    if (G_PHASE_PROF) { tq = now(); G_PH[2] += tq - tp; tp = tq; }
    int cnt = 0;
    int64_t z = 0;
    for (j = 0; j + 4 <= n; j += 4) {                               // compaction, no branch; four lookups first
      const int e0 = G_ETAB[U[j]], e1 = G_ETAB[U[j + 1]], e2 = G_ETAB[U[j + 2]], e3 = G_ETAB[U[j + 3]];
      z += e0 + e1 + e2 + e3;
      J[cnt] = j;
      E[cnt] = (int16_t)e0;
      cnt += e0 != 0;
      J[cnt] = j + 1;
      E[cnt] = (int16_t)e1;
      cnt += e1 != 0;
      J[cnt] = j + 2;
      E[cnt] = (int16_t)e2;
      cnt += e2 != 0;
      J[cnt] = j + 3;
      E[cnt] = (int16_t)e3;
      cnt += e3 != 0;
    }
    for (; j < n; j++) {
      const int e = G_ETAB[U[j]];
      J[cnt] = j;
      E[cnt] = (int16_t)e;
      cnt += e != 0;
      z += e;
    }
    nz += cnt;
    if (G_PHASE_PROF) { tq = now(); G_PH[3] += tq - tp; tp = tq; }
    int32x4_t acc[16];
    for (int c = 0; c < 16; c++) acc[c] = vdupq_n_s32(0);
    if (G_NEON_V16)
      for (int t = 0; t < cnt; t++) {
        const int16_t ee = E[t];
        const int16_t* v = V16 + (size_t)J[t] * HD;
        for (int b = 0; b < 8; b++) {
          const int16x8_t vv = vld1q_s16(v + 8 * b);
          acc[2 * b] = vmlal_n_s16(acc[2 * b], vget_low_s16(vv), ee);
          acc[2 * b + 1] = vmlal_high_n_s16(acc[2 * b + 1], vv, ee);
        }
      }
    else
    for (int t = 0; t < cnt; t++) {
      const int16_t ee = E[t];
      const int8_t* v = V8 + (size_t)J[t] * HD;
      for (int b = 0; b < 4; b++) {
        const int8x16_t vv = vld1q_s8(v + 16 * b);
        const int16x8_t lo = vmovl_s8(vget_low_s8(vv)), hi = vmovl_high_s8(vv);
        acc[4 * b] = vmlal_n_s16(acc[4 * b], vget_low_s16(lo), ee);
        acc[4 * b + 1] = vmlal_high_n_s16(acc[4 * b + 1], lo, ee);
        acc[4 * b + 2] = vmlal_n_s16(acc[4 * b + 2], vget_low_s16(hi), ee);
        acc[4 * b + 3] = vmlal_high_n_s16(acc[4 * b + 3], hi, ee);
      }
    }
    int32_t A[HD];
    for (int c = 0; c < 16; c++) vst1q_s32(A + 4 * c, acc[c]);
    attn_out_row(x, n, nh, i, h, A, z, osh, vsh, eb, o, w);
    if (G_PHASE_PROF) { tq = now(); G_PH[4] += tq - tp; tp = tq; }
  }
  if (nnz) *nnz += nz;
}

// ---- float32 path: OpenBLAS sgemm (NumPy's library on the board) + float softmax
typedef void (*cblas_sgemm64_t)(int order, int ta, int tb, int64_t m, int64_t n, int64_t k, float alpha, const float* a, int64_t lda,
                                const float* b, int64_t ldb, float beta, float* c, int64_t ldc);
static cblas_sgemm64_t G_SGEMM = nullptr;
static std::string G_BLAS_INFO;
static void blas_open(const std::string& path) {
  if (G_SGEMM) return;
  {                                                                  // its own libgfortran sits beside it (numpy.libs), found by
    const std::string dir = path.substr(0, path.rfind('/'));         // NumPy through RPATH: preload it the same way
    if (DIR* d = opendir(dir.c_str())) {
      while (dirent* e = readdir(d)) {
        std::string nm = e->d_name;
        if (nm.rfind("libgfortran", 0) == 0 || nm.rfind("libquadmath", 0) == 0) {
          if (!dlopen((dir + "/" + nm).c_str(), RTLD_NOW | RTLD_GLOBAL)) die(std::string("dlopen ") + nm + " failed: " + dlerror());
          printf("BLAS_PRELOAD %s/%s\n", dir.c_str(), nm.c_str());
        }
      }
      closedir(d);
    }
  }
  void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!h) die(std::string("dlopen OpenBLAS failed: ") + dlerror());
  G_SGEMM = (cblas_sgemm64_t)dlsym(h, "cblas_sgemm64_");
  auto setn = (void (*)(int))dlsym(h, "openblas_set_num_threads64_");
  auto cfg = (char* (*)())dlsym(h, "openblas_get_config64_");
  auto getn = (int (*)())dlsym(h, "openblas_get_num_threads64_");
  if (!G_SGEMM || !setn) die("OpenBLAS symbols cblas_sgemm64_ / openblas_set_num_threads64_ not found");
  setn(1);                                                           // one OpenBLAS thread per call; the units run on the pool
  G_BLAS_INFO = path + " md5=" + md5_file(path) + " config=" + (cfg ? cfg() : "?") + " threads=" + std::to_string(getn ? getn() : -1);
  printf("BLAS %s\n", G_BLAS_INFO.c_str());
}

// exp(x) for x <= 0 (softmax), ARM optimized-routines v_expf form: x = n ln2 + r, exp = 2^n (1 + poly(r))
static inline float32x4_t v_expf(float32x4_t x) {
  const float32x4_t inv_ln2 = vdupq_n_f32(0x1.715476p+0f), ln2_hi = vdupq_n_f32(0x1.62e4p-1f), ln2_lo = vdupq_n_f32(0x1.7f7d1cp-20f);
  const float32x4_t c0 = vdupq_n_f32(0x1.0e4020p-7f), c1 = vdupq_n_f32(0x1.573e2ep-5f), c2 = vdupq_n_f32(0x1.555e66p-3f),
                    c3 = vdupq_n_f32(0x1.fffdb6p-2f), c4 = vdupq_n_f32(0x1.ffffecp-1f);
  x = vmaxq_f32(x, vdupq_n_f32(-87.0f));
  const float32x4_t n = vrndnq_f32(vmulq_f32(x, inv_ln2));
  float32x4_t r = vfmsq_f32(x, n, ln2_hi);
  r = vfmsq_f32(r, n, ln2_lo);
  const int32x4_t e = vshlq_n_s32(vcvtq_s32_f32(n), 23);
  const float32x4_t scale = vreinterpretq_f32_s32(vaddq_s32(e, vdupq_n_s32(0x3f800000)));
  const float32x4_t r2 = vmulq_f32(r, r);
  float32x4_t p = vfmaq_f32(c1, c0, r);
  float32x4_t qq = vfmaq_f32(c3, c2, r);
  qq = vfmaq_f32(qq, p, r2);
  p = vmulq_f32(c4, r);
  const float32x4_t poly = vfmaq_f32(p, qq, r2);
  return vfmaq_f32(scale, poly, scale);
}
static double v_expf_selfcheck() {                                   // max relative error against expf on [-87, 0]
  double mx = 0;
  for (int i = 0; i <= 200000; i++) {
    float xs[4];
    for (int k = 0; k < 4; k++) xs[k] = -87.0f * (float)(4 * i + k) / 800003.0f;
    float ys[4];
    vst1q_f32(ys, v_expf(vld1q_f32(xs)));
    for (int k = 0; k < 4; k++) {
      double ref = std::exp((double)xs[k]);
      mx = std::max(mx, std::fabs(ys[k] - ref) / ref);
    }
  }
  return mx;
}

// float attention, rows [i0, i1) of head h: S = alpha Q K^T, E = exp(S - max), O = E V, o = round_half_up(O / sum * 2^osh)
static void blas_unit(const int8_t* x, int n, int nh, int h, int i0, int i1, float alpha, int osh, int vsh, int8_t* o, int8_t* w) {
  const int m = i1 - i0;
  thread_local std::vector<float> Q, K, V, S, O;
  Q.resize((size_t)m * KD);
  K.resize((size_t)n * KD);
  V.resize((size_t)n * HD);
  S.resize((size_t)m * n);
  O.resize((size_t)m * HD);
  for (int j = 0; j < n; j++) {
    const int8_t* r = x + ((size_t)j * nh + h) * REC;
    for (int d = 0; d < KD; d++) K[(size_t)j * KD + d] = (float)r[KD + d];
    for (int c = 0; c < HD; c++) V[(size_t)j * HD + c] = (float)r[2 * KD + c];
  }
  for (int i = 0; i < m; i++) {
    const int8_t* r = x + ((size_t)(i0 + i) * nh + h) * REC;
    for (int d = 0; d < KD; d++) Q[(size_t)i * KD + d] = (float)r[d];
  }
  G_SGEMM(101, 111, 112, m, n, KD, alpha, Q.data(), KD, K.data(), KD, 0.0f, S.data(), n);   // RowMajor, NoTrans, Trans
  std::vector<float> sums(m);
  for (int i = 0; i < m; i++) {
    float* s = S.data() + (size_t)i * n;
    int j = 0;
    float32x4_t vm = vdupq_n_f32(-INFINITY);
    for (; j + 4 <= n; j += 4) vm = vmaxq_f32(vm, vld1q_f32(s + j));
    float mx = vmaxvq_f32(vm);
    for (; j < n; j++) mx = std::max(mx, s[j]);
    const float32x4_t mxv = vdupq_n_f32(mx);
    float32x4_t vs = vdupq_n_f32(0);
    for (j = 0; j + 4 <= n; j += 4) {
      const float32x4_t ev = v_expf(vsubq_f32(vld1q_f32(s + j), mxv));
      vst1q_f32(s + j, ev);
      vs = vaddq_f32(vs, ev);
    }
    float sum = vaddvq_f32(vs);
    for (; j < n; j++) {
      s[j] = std::exp(s[j] - mx);
      sum += s[j];
    }
    sums[i] = sum;
  }
  G_SGEMM(101, 111, 111, m, HD, n, 1.0f, S.data(), n, V.data(), HD, 0.0f, O.data(), HD);    // RowMajor, NoTrans, NoTrans
  const float p2 = std::ldexp(1.0f, osh);
  for (int i = 0; i < m; i++) {
    const float f = p2 / sums[i];
    int8_t* oo = o + ((size_t)(i0 + i) * nh + h) * HD;
    for (int c = 0; c < HD; c++) {
      float val = std::floor(O[(size_t)i * HD + c] * f + 0.5f);
      oo[c] = (int8_t)std::min(127.0f, std::max(-128.0f, val));
    }
    const int8_t* v = x + ((size_t)(i0 + i) * nh + h) * REC + 2 * KD;
    int8_t* ww = w + ((size_t)(i0 + i) * nh + h) * HD;
    for (int c = 0; c < HD; c++) {
      int32_t val = vsh >= 0 ? ((int32_t)v[c] << vsh) : (((int32_t)v[c] + (1 << (-vsh - 1))) >> (-vsh));
      ww[c] = (int8_t)std::min(127, std::max(-128, val));
    }
  }
}

// one attention block on the CPU. kind 2 = NEON INT8 v2 (exact), 4 = NEON INT8 v1 (exact), 3 = float BLAS. Units: heads x row chunks.
static std::atomic<long> G_NEON_FALLBACK{0};
static void cpu_attn_block(int kind, int threads, const int8_t* x, int n, int nh, int kmul, int ksh, int osh, int vsh, int eb, int fq,
                           int8_t* o, int8_t* w, long* nnz = nullptr) {
  if ((kind == 2 || kind == 4) && !neon_ok(n, eb)) {                               // never taken for the deployed shapes; counted if it is
    G_NEON_FALLBACK++;
    golden_block(x, n, nh, kmul, ksh, osh, vsh, eb, o, w);
    return;
  }
  const int chunks = threads <= 1 ? 1 : std::max(1, (2 * threads + nh - 1) / nh);   // about 2 units per thread
  const int rows = (n + chunks - 1) / chunks;
  const int units = nh * chunks;
  const float alpha = (float)(std::pow(2.0, -2 * fq) * std::pow((double)KD, -0.5));
  std::vector<long> nz(units, 0);
  std::function<void(int)> fn = [&](int u) {
    const int h = u % nh, c = u / nh;
    const int i0 = c * rows, i1 = std::min(n, i0 + rows);
    if (i0 >= i1) return;
    if (kind == 2) neon_unit_v2(x, n, nh, h, i0, i1, kmul, ksh, osh, vsh, eb, o, w, nnz ? &nz[u] : nullptr);
    else if (kind == 4) neon_unit(x, n, nh, h, i0, i1, kmul, ksh, osh, vsh, eb, o, w, nnz ? &nz[u] : nullptr);   // v1
    else blas_unit(x, n, nh, h, i0, i1, alpha, osh, vsh, o, w);
  };
  attn_pool(threads)->run(units, fn);
  if (nnz)
    for (long v : nz) *nnz += v;
}

// ------------------------------------------------------------------------------------------------ hand-off glue
// bench_split.requant_ref: int8 at fix_point fo -> fi (d = fi - fo). Right shift rounds half up, left shift
// saturates. One channel slice [c0, c0+cn) of a [npix, src_c] tensor into a dense [npix, cn] tensor.
static void requant_slice(const int8_t* src, int src_c, int c0, int cn, size_t npix, int8_t* dst, int d) {
  if (src_c == cn) {                                                 // whole tensor: one flat run
    cn = (int)(npix * cn);
    npix = 1;
    src_c = cn;
  }
  for (size_t p = 0; p < npix; p++) {
    const int8_t* s = src + p * src_c + c0;
    int8_t* q = dst + p * cn;
    if (d == 0) {
      memcpy(q, s, cn);
    } else if (d > 0) {
      for (int k = 0; k < cn; k++) {
        int v = (int)s[k] << d;
        q[k] = (int8_t)std::min(127, std::max(-128, v));
      }
    } else {
      const int sh = -d, rnd = 1 << (sh - 1);
      for (int k = 0; k < cn; k++) q[k] = (int8_t)(((int)s[k] + rnd) >> sh);
    }
  }
}

static int requant_selfcheck() {                                      // against the 256-entry table definition
  int bad = 0;
  for (int d = -4; d <= 4; d++) {
    int8_t lut[256];
    for (int x = -128; x < 128; x++) {
      int y = d > 0 ? std::min(127, std::max(-128, x << d)) : (d == 0 ? x : ((x + (1 << (-d - 1))) >> (-d)));
      lut[(uint8_t)(int8_t)x] = (int8_t)y;
    }
    std::vector<int8_t> src(400 * 64), a(400 * 64), b(400 * 32);
    uint32_t seed = 12345u + d;
    for (auto& v : src) {
      seed = seed * 1664525u + 1013904223u;
      v = (int8_t)(seed >> 24);
    }
    requant_slice(src.data(), 64, 0, 64, 400, a.data(), d);
    for (size_t i = 0; i < src.size(); i++) bad += a[i] != lut[(uint8_t)src[i]];
    for (int c0 : {0, 32}) {
      requant_slice(src.data(), 64, c0, 32, 400, b.data(), d);
      for (size_t p = 0; p < 400; p++)
        for (int k = 0; k < 32; k++) bad += b[p * 32 + k] != lut[(uint8_t)src[p * 64 + c0 + k]];
    }
  }
  printf("GLUE_REQUANT path=arithmetic selfcheck_differences=%d\n", bad);
  fflush(stdout);
  return bad;
}

// ------------------------------------------------------------------------------------------------ pipelines
// --dpu_prio P (default 0 = off): scheduling of a worker thread while it is between "input tensor ready" and "last
// DPU graph done". P > 0: SCHED_FIFO at priority P; P < 0: nice P. With more worker threads than cores a thread that
// the DPU interrupt wakes otherwise waits for a core behind JPEG decoding, and the DPU idles meanwhile.
static int G_DPU_PRIO = 0;
static std::atomic<long> G_PRIO_FAIL{0};
static inline void dpu_phase(bool enter) {
  if (G_DPU_PRIO == 0) return;
  int rc;
  if (G_DPU_PRIO > 0) {
    sched_param sp;
    sp.sched_priority = enter ? G_DPU_PRIO : 0;
    rc = sched_setscheduler(0, enter ? SCHED_FIFO : SCHED_OTHER, &sp);
  } else {
    rc = setpriority(PRIO_PROCESS, (id_t)syscall(SYS_gettid), enter ? G_DPU_PRIO : 0);
  }
  if (rc != 0) G_PRIO_FAIL++;
}

enum { T_READ, T_JPEG, T_PRE, T_DPUA, T_GLUEA, T_ATTN1, T_DPUB, T_GLUEB, T_ATTN2, T_DPUC, T_POST,
       T_LOCKW1, T_ENGW1, T_CYC1, T_LOCKW2, T_ENGW2, T_CYC2,
       T_DPUB1, T_GLUEB1, T_ATTN3, T_LOCKW3, T_ENGW3, T_CYC3, T_N };     // the third block and SegB1 (y26l only)
static const char* T_NAME[T_N] = {"read", "jpeg", "pre", "dpuA", "glueA", "attn1", "dpuB", "glueB", "attn2", "dpuC", "post",
                                  "lockw1", "engw1", "cyc1", "lockw2", "engw2", "cyc2",
                                  "dpuB1", "glueB1", "attn3", "lockw3", "engw3", "cyc3"};
static const int T_LOCKWK[3] = {T_LOCKW1, T_LOCKW2, T_LOCKW3}, T_ENGWK[3] = {T_ENGW1, T_ENGW2, T_ENGW3},
                 T_CYCK[3] = {T_CYC1, T_CYC2, T_CYC3};
static const int MAXBLK = 3;

struct GlueOp {
  int src, dst, src_c, c0, cn, d;
  size_t npix;
  bool aliased;
};

struct Y26Shared {
  Graph A, B, C;
  Graph B1;                                                          // SegB1 (y26l); B is then SegB2
  bool l3 = false;                                                   // --family y26l (4 graphs, 3 engine blocks)
  Model model;
  int nh[MAXBLK], ntok[MAXBLK];
  EngJob job_tmpl[MAXBLK];
  int fq[MAXBLK], fo[MAXBLK], fv[MAXBLK], kmul[MAXBLK], ksh[MAXBLK], osh[MAXBLK], vsh[MAXBLK];
  std::vector<GlueOp> glueA, glueB;                                  // A outputs -> B inputs, B outputs -> C inputs
  std::vector<GlueOp> glueA1, glueB1;                                // A outputs -> B1 inputs (b), B1 outputs -> B inputs (x1)
  std::vector<TInfo> head_info;
  Engine* eng = nullptr;
  XrtMem* mem = nullptr;
  bool overlap = true;
  int nblk = 2;                                                      // attention blocks (y26: 2, y11: 1 = SegA, SegB only)
  bool y11 = false;                                                  // YOLO11 DFL head + NMS decode
  bool cpu_attn = false;                                             // --attn cpu (also neon / blas)
  int attn_kind = 0;                                                 // 0 engine, 1 scalar golden_block, 2 NEON INT8, 3 float BLAS
  int attn_threads = 1;                                              // threads per CPU attention block (caller included)
};

struct Blk {
  Bo bq, bo, bv;
  EngJob job;
};

struct Worker {
  // yolov5
  RunnerIO r;
  V5Scratch v5;
  // y26
  RunnerIO rA, rB, rC;
  RunnerIO rB1;                                                      // YOLO26l
  Blk blk[MAXBLK];
  uint32_t chk[MAXBLK] = {0, 0, 0};
  std::vector<const int8_t*> head_t;
  std::vector<Level> levels;
  DecodeScratch dec;
  Y11Scratch y11s;
  // common
  PreScratch pre;
  double t[T_N];
  std::vector<double> lat;
  long n = 0, ndet = 0;
  std::string err;
  std::vector<std::pair<long long, std::vector<Det>>> dets;
  long ver[8] = {0, 0, 0, 0, 0, 0, 0, 0};                          // [5] o, [6] v bytes CPU path vs engine, [7] max |diff|
  std::vector<int8_t> cpo, cpv;                                      // CPU attention output kept for the engine comparison
  double gain = 1;
  int left = 0, top = 0;
  std::vector<int8_t> go, gw;
  void reset() {
    for (auto& x : t) x = 0;
    lat.clear();
    n = ndet = 0;
    err.clear();
    dets.clear();
    for (auto& x : ver) x = 0;
    pre.t_resize = pre.t_table = 0;
  }
};

// producer / consumer graph of engine block k. y26: A->B, B->C; y11: A->B; y26l: A->B1, B1->B (SegB2), B->C.
static Graph& prod_g(Y26Shared& S, int k) { return S.l3 ? (k == 0 ? S.A : k == 1 ? S.B1 : S.B) : (k == 0 ? S.A : S.B); }
static Graph& cons_g(Y26Shared& S, int k) { return S.l3 ? (k == 0 ? S.B1 : k == 1 ? S.B : S.C) : (k == 0 ? S.B : S.C); }
static RunnerIO& prod_r(Y26Shared& S, Worker& W, int k) { return S.l3 ? (k == 0 ? W.rA : k == 1 ? W.rB1 : W.rB) : (k == 0 ? W.rA : W.rB); }
static RunnerIO& cons_r(Y26Shared& S, Worker& W, int k) { return S.l3 ? (k == 0 ? W.rB1 : k == 1 ? W.rB : W.rC) : (k == 0 ? W.rB : W.rC); }

static void y26_setup_worker(Y26Shared& S, Worker& W) {
  const bool three = S.nblk >= 2;                                    // y11 has no SegC (y26l has one, nblk 3)
  W.rA.r = S.A.runner();
  W.rB.r = S.B.runner();
  if (three) W.rC.r = S.C.runner();
  if (S.l3) W.rB1.r = S.B1.runner();
  W.rA.alloc(S.A);
  W.rB.alloc(S.B);
  if (three) W.rC.alloc(S.C);
  if (S.l3) W.rB1.alloc(S.B1);
  size_t omax = 0;
  for (int k = 0; k < S.nblk; k++) {
    Graph& P = prod_g(S, k);
    Graph& Q = cons_g(S, k);
    RunnerIO& rp = prod_r(S, W, k);
    RunnerIO& rq = cons_r(S, W, k);
    int qp = P.qkv[0], po = Q.in_pos[0], pv = Q.in_pos[1];
    Blk& b = W.blk[k];
    b.bq = S.mem->alloc(P.out[qp].bytes);
    b.bo = S.mem->alloc(Q.in[po].bytes);
    b.bv = S.mem->alloc(Q.in[pv].bytes);
    b.job = S.job_tmpl[k];
    b.job.v[0] = (uint32_t)b.bq.pa;
    b.job.v[1] = (uint32_t)b.bo.pa;
    b.job.v[2] = (uint32_t)b.bv.pa;
    rp.out[qp] = b.bq.p;                                             // the engine's DDR buffers ARE the VART arrays
    rq.in[po] = b.bo.p;
    rq.in[pv] = b.bv.p;
    omax = std::max(omax, P.out[qp].bytes / 2);
  }
  for (auto& op : S.glueA)
    if (op.aliased) W.rA.out[op.src] = W.rB.in[op.dst];
  for (auto& op : S.glueB)
    if (op.aliased) W.rB.out[op.src] = W.rC.in[op.dst];
  for (auto& op : S.glueA1)                                          // YOLO26l (empty otherwise)
    if (op.aliased) W.rA.out[op.src] = W.rB1.in[op.dst];
  for (auto& op : S.glueB1)
    if (op.aliased) W.rB1.out[op.src] = W.rB.in[op.dst];
  W.rA.finalize();
  W.rB.finalize();
  if (three) W.rC.finalize();
  if (S.l3) W.rB1.finalize();
  W.head_t.clear();
  for (int p : S.B.head) W.head_t.push_back(W.rB.out[p]);
  if (three)
    for (int p : S.C.head) W.head_t.push_back(W.rC.out[p]);
  W.levels = split_levels(W.head_t, S.head_info, S.model.size, S.model.nc);
  W.go.resize(omax);
  W.gw.resize(W.go.size());
}

static inline void eng_start(Y26Shared& S, Worker& W, int k) {
  S.mem->flush(W.blk[k].bq);
  W.t[T_LOCKWK[k]] += S.eng->start(W.blk[k].job);
}

static inline void eng_finish(Y26Shared& S, Worker& W, int k) {
  double wall;
  uint32_t cyc, chk;
  S.eng->finish(wall, cyc, chk);
  S.mem->invalidate(W.blk[k].bo);
  S.mem->invalidate(W.blk[k].bv);
  W.chk[k] = chk;
  W.t[T_ENGWK[k]] += wall;
  W.t[T_CYCK[k]] += cyc;
}

static inline void run_glue(const std::vector<GlueOp>& ops, RunnerIO& src, RunnerIO& dst) {
  for (auto& op : ops)
    if (!op.aliased) requant_slice(src.out[op.src], op.src_c, op.c0, op.cn, op.npix, dst.in[op.dst], op.d);
}

// --attn cpu: block k on the A53 with the integer definition, straight into the consumer graph's input buffers
static inline void cpu_block(Y26Shared& S, Worker& W, int k) {
  Blk& b = W.blk[k];
  if (S.attn_kind >= 2) {
    cpu_attn_block(S.attn_kind, S.attn_threads, b.bq.p, S.ntok[k], S.nh[k], S.kmul[k], S.ksh[k], S.osh[k], S.vsh[k], S.eng->eb, S.fq[k],
                   b.bo.p, b.bv.p);
    return;
  }
  golden_block(b.bq.p, S.ntok[k], S.nh[k], S.kmul[k], S.ksh[k], S.osh[k], S.vsh[k], S.eng->eb, b.bo.p, b.bv.p);
}

static inline void head_decode(Y26Shared& S, Worker& W, double conf, std::vector<Det>& out) {
  if (S.y11) decode_y11(W.levels, conf, S.model.max_det, S.model.nc, 0.7, W.y11s, out);
  else decode_e2e(W.levels, conf, S.model.max_det, S.model.nc, W.dec, out);
}

// one engine block k inside the frame (engine with optional overlap of the glue, or the CPU path); glue = the host
// hand-off work of the same stage, run between START and DONE when overlapping
static inline void l3_block(Y26Shared& S, Worker& W, int k, bool cpu, bool ov, const std::function<void()>& glue) {
  if (ov) eng_start(S, W, k);
  glue();
  if (cpu) {
    cpu_block(S, W, k);
  } else {
    if (!ov) eng_start(S, W, k);
    eng_finish(S, W, k);
  }
}

// --family y26l, SegA -> blk1 -> SegB1 -> blk2 -> SegB2 -> blk3 -> SegC
static void y26l_frame(Y26Shared& S, Worker& W, const cv::Mat& img, double conf, std::vector<Det>& out) {
  const bool cpu = S.cpu_attn;
  const bool ov = S.overlap && !cpu;
  double t0 = now();
  preprocess(S.model, img, W.rA.in[0], W.pre, W.gain, W.left, W.top);
  double t1 = now();
  dpu_phase(true);
  W.rA.run();
  double t2 = now(), tg1 = 0, tg2 = 0, tg3 = 0;
  l3_block(S, W, 0, cpu, ov, [&] {
    double g0 = now();
    run_glue(S.glueA1, W.rA, W.rB1);                                 // b -> SegB1
    run_glue(S.glueA, W.rA, W.rB);                                   // a, skips -> SegB2
    tg1 = now() - g0;
  });
  double t3 = now();
  W.rB1.run();
  double t4 = now();
  l3_block(S, W, 1, cpu, ov, [&] {
    double g0 = now();
    run_glue(S.glueB1, W.rB1, W.rB);                                 // x1 -> SegB2
    tg2 = now() - g0;
  });
  double t5 = now();
  W.rB.run();
  double t6 = now();
  l3_block(S, W, 2, cpu, ov, [&] {
    double g0 = now();
    run_glue(S.glueB, W.rB, W.rC);                                   // bott, c0, c1 -> SegC
    tg3 = now() - g0;
  });
  double t7 = now();
  W.rC.run();
  dpu_phase(false);
  double t8 = now();
  head_decode(S, W, conf, out);
  unletterbox(out, W.gain, W.left, W.top, img.cols, img.rows);
  double t9 = now();
  W.t[T_PRE] += t1 - t0;
  W.t[T_DPUA] += t2 - t1;
  W.t[T_GLUEA] += tg1;
  W.t[T_ATTN1] += t3 - t2 - tg1;                                     // engine stage without its glue (as y26: glue, then engine)
  W.t[T_DPUB1] += t4 - t3;
  W.t[T_GLUEB1] += tg2;
  W.t[T_ATTN2] += t5 - t4 - tg2;
  W.t[T_DPUB] += t6 - t5;
  W.t[T_GLUEB] += tg3;
  W.t[T_ATTN3] += t7 - t6 - tg3;
  W.t[T_DPUC] += t8 - t7;
  W.t[T_POST] += t9 - t8;
}

static void y26_frame(Y26Shared& S, Worker& W, const cv::Mat& img, double conf, std::vector<Det>& out) {
  if (S.l3) {                                                        // YOLO26l
    y26l_frame(S, W, img, conf, out);
    return;
  }
  const bool cpu = S.cpu_attn;
  const bool ov = S.overlap && !cpu;
  double t0 = now();
  preprocess(S.model, img, W.rA.in[0], W.pre, W.gain, W.left, W.top);
  double t1 = now();
  dpu_phase(true);
  W.rA.run();
  double t2 = now();
  if (ov) eng_start(S, W, 0);
  run_glue(S.glueA, W.rA, W.rB);
  double t3 = now();
  if (cpu) {
    cpu_block(S, W, 0);
  } else {
    if (!ov) eng_start(S, W, 0);
    eng_finish(S, W, 0);
  }
  double t4 = now();
  W.rB.run();
  double t5 = now(), t6 = t5, t7 = t5, t8;
  if (S.nblk == 2) {
    if (ov) eng_start(S, W, 1);
    run_glue(S.glueB, W.rB, W.rC);
    t6 = now();
    if (cpu) {
      cpu_block(S, W, 1);
    } else {
      if (!ov) eng_start(S, W, 1);
      eng_finish(S, W, 1);
    }
    t7 = now();
    W.rC.run();
    dpu_phase(false);
    t8 = now();
  } else {
    dpu_phase(false);
    t8 = now();
  }
  head_decode(S, W, conf, out);
  unletterbox(out, W.gain, W.left, W.top, img.cols, img.rows);
  double t9 = now();
  W.t[T_PRE] += t1 - t0;
  W.t[T_DPUA] += t2 - t1;
  W.t[T_GLUEA] += t3 - t2;
  W.t[T_ATTN1] += t4 - t3;
  W.t[T_DPUB] += t5 - t4;
  W.t[T_GLUEB] += t6 - t5;
  W.t[T_ATTN2] += t7 - t6;
  W.t[T_DPUC] += t8 - t7;
  W.t[T_POST] += t9 - t8;
}

// engine buffers and CHK of block k against the integer definition on the same qkv
static void golden_check(Y26Shared& S, Worker& W, int k, long& nbytes, long& od, long& vd, bool& chk_ok, bool perturb = false) {
  const Blk& b = W.blk[k];
  const int n = S.ntok[k], nh = S.nh[k];
  golden_block(b.bq.p, n, nh, S.kmul[k], S.ksh[k], S.osh[k], S.vsh[k], S.eng->eb, W.go.data(), W.gw.data());
  if (perturb) W.go[7] = (int8_t)(W.go[7] ^ 1);                      // self-test of the check: the REFERENCE is moved, never the DDR buffer
  const size_t sz = (size_t)n * nh * HD;
  od = vd = 0;
  for (size_t i = 0; i < sz; i++) {
    od += W.go[i] != b.bo.p[i];
    vd += W.gw[i] != b.bv.p[i];
  }
  nbytes = 2 * (long)sz;
  chk_ok = golden_checksum(W.go.data(), W.gw.data(), n, nh) == W.chk[k];
}

struct V5Shared {
  Graph G;
  Model model;
};

// decode of the one-graph families (y26f, yolov5 / OFA, yolox, yolov6)
static void zoo_decode(V5Shared& S, Worker& W, double conf, std::vector<Det>& out) {
  if (S.model.family == "y26f") {                                    // whole YOLO26 in one graph, NMS-free head
    decode_e2e(W.levels, conf, S.model.max_det, S.model.nc, W.dec, out);
  } else if (S.model.family == "yolov6") {
    decode_yolov6(S.model, W.levels, conf, W.v5, out);
  } else {
    std::vector<const int8_t*> t(W.r.out.begin(), W.r.out.end());
    if (S.model.family == "yolox") decode_yolox(S.model, t, S.G.out, conf, W.v5, out);
    else decode_yolov5(S.model, t, S.G.out, conf, W.v5, out);
  }
}

static void v5_frame(V5Shared& S, Worker& W, const cv::Mat& img, double conf, std::vector<Det>& out) {
  double t0 = now();
  preprocess(S.model, img, W.r.in[0], W.pre, W.gain, W.left, W.top);
  double t1 = now();
  dpu_phase(true);
  W.r.run();
  dpu_phase(false);
  double t2 = now();
  zoo_decode(S, W, conf, out);
  unletterbox(out, W.gain, W.left, W.top, img.cols, img.rows);
  double t3 = now();
  W.t[T_PRE] += t1 - t0;
  W.t[T_DPUA] += t2 - t1;
  W.t[T_POST] += t3 - t2;
}

// ------------------------------------------------------------------------------------------------ run
struct Item {
  long long id;
  std::string path;
};

struct RunCfg {
  bool y26 = false;
  Y26Shared* ys = nullptr;
  V5Shared* vs = nullptr;
  double conf = 0.25, conf2 = -1;
  int warmup = 5, verify_every = 0;
  bool keep = false;
  std::string dump_dir;
  bool dpu_only = false;                                             // --mode dpu: only the DPU graphs, back to back, for dpu_secs
  double dpu_secs = 10.0;
};

struct Result {
  int threads = 0;
  long images = 0, ndet = 0;
  double wall = 0, fps = 0, lat_mean = 0, lat_p50 = 0, lat_p99 = 0, active_W = NAN, peak_W = NAN;
  int power_samples = 0;
  double t[T_N];
  long ver[8];
};

static void frame_any(const RunCfg& rc, Worker& W, const cv::Mat& img, double conf, std::vector<Det>& out) {
  if (rc.y26) y26_frame(*rc.ys, W, img, conf, out);
  else v5_frame(*rc.vs, W, img, conf, out);
}

static void dump_frame(const RunCfg& rc, Worker& W, const Item& it, const cv::Mat& img, const std::vector<Det>& d1) {
  const std::string b = rc.dump_dir + "/" + std::to_string(it.id);
  write_file(b + "_bgr.u8", img.data, (size_t)img.rows * img.cols * 3);
  std::vector<Det> d2;
  if (rc.y26) {
    Y26Shared& S = *rc.ys;
    write_file(b + "_in.i8", W.rA.in[0], S.A.in[0].bytes);
    for (int k = 0; k < S.nblk; k++) {
      const size_t sz = (size_t)S.ntok[k] * S.nh[k];
      write_file(b + "_qkv" + std::to_string(k + 1) + ".i8", W.blk[k].bq.p, sz * REC);
      write_file(b + "_o" + std::to_string(k + 1) + ".i8", W.blk[k].bo.p, sz * HD);
      write_file(b + "_v" + std::to_string(k + 1) + ".i8", W.blk[k].bv.p, sz * HD);
    }
    for (size_t k = 0; k < W.head_t.size(); k++)
      write_file(b + "_head" + std::to_string(k) + ".i8", W.head_t[k], S.head_info[k].bytes);
    if (rc.conf2 > 0) {
      head_decode(S, W, rc.conf2, d2);
      unletterbox(d2, W.gain, W.left, W.top, img.cols, img.rows);
    }
  } else {
    V5Shared& S = *rc.vs;
    write_file(b + "_in.i8", W.r.in[0], S.G.in[0].bytes);
    for (size_t k = 0; k < W.r.out.size(); k++) write_file(b + "_out" + std::to_string(k) + ".i8", W.r.out[k], S.G.out[k].bytes);
    if (rc.conf2 > 0) {
      zoo_decode(S, W, rc.conf2, d2);
      unletterbox(d2, W.gain, W.left, W.top, img.cols, img.rows);
    }
  }
  auto wr = [&](const std::string& p, const std::vector<Det>& d) {
    std::vector<float> f;
    for (auto& x : d) {
      f.push_back(x.x1);
      f.push_back(x.y1);
      f.push_back(x.x2);
      f.push_back(x.y2);
      f.push_back(x.score);
      f.push_back((float)x.cls);
    }
    write_file(p, f.data(), f.size() * sizeof(float));
  };
  wr(b + "_dets.f32", d1);
  if (rc.conf2 > 0) wr(b + "_dets2.f32", d2);
  FILE* f = fopen((b + "_meta.txt").c_str(), "w");
  if (f) {
    fprintf(f, "w %d\nh %d\ngain %.17g\nleft %d\ntop %d\nchk1 %u\nchk2 %u\nndet %zu\nndet2 %zu\nconf %.17g\nconf2 %.17g\n", img.cols,
            img.rows, W.gain, W.left, W.top, W.chk[0], W.chk[1], d1.size(), d2.size(), rc.conf, rc.conf2);
    if (rc.y26 && rc.ys->l3) fprintf(f, "chk3 %u\n", W.chk[2]);       // YOLO26l
    fclose(f);
  }
}

static Result run_config(const RunCfg& rc, std::vector<Worker>& workers, int nthreads, const std::vector<Item>& items,
                         const std::vector<std::vector<uint8_t>>& blobs, bool preload, const std::string& power_node) {
  const size_t n_items = items.size();
  std::atomic<size_t> next{0};
  std::atomic<int> ready{0};
  std::atomic<bool> go{false}, stop{false};
  std::mutex mu;
  std::condition_variable cv_go, cv_ready;
  for (int i = 0; i < nthreads; i++) workers[i].reset();

  auto worker = [&](int ti) {
    Worker& W = workers[ti];
    prctl(PR_SET_TIMERSLACK, 1000UL, 0, 0, 0);
    bool signalled = false;
    auto signal_ready = [&] {
      if (!signalled) {
        signalled = true;
        std::lock_guard<std::mutex> lk(mu);
        ready++;
        cv_ready.notify_all();
      }
    };
    try {
      std::vector<Det> out;
      {
        cv::Mat warm;
        decode_jpeg(blobs[0].data(), blobs[0].size(), warm);
        if (warm.empty()) throw std::runtime_error("cannot decode the warm-up image");
        for (int k = 0; k < std::max(rc.warmup, 1); k++) frame_any(rc, W, warm, rc.conf, out);
        for (auto& x : W.t) x = 0;
        W.pre.t_resize = W.pre.t_table = 0;
      }
      signal_ready();
      {
        std::unique_lock<std::mutex> lk(mu);
        cv_go.wait(lk, [&] { return go.load(); });
      }
      if (rc.dpu_only) {                                              // buffers hold the warm-up frame
        while (!stop.load()) {
          double t0 = now();
          if (rc.y26) {
            W.rA.run();
            if (rc.ys->l3) W.rB1.run();                                // YOLO26l
            W.rB.run();
            if (rc.ys->nblk >= 2) W.rC.run();
          } else {
            W.r.run();
          }
          double t1 = now();
          W.t[T_DPUA] += t1 - t0;
          W.lat.push_back(t1 - t0);
          W.n++;
        }
        return;
      }
      std::vector<uint8_t> fbuf;
      for (;;) {
        size_t i = next.fetch_add(1);
        if (i >= n_items) break;
        double t0 = now();
        const std::vector<uint8_t>* buf = &blobs[i];
        if (!preload && i > 0) {
          fbuf = read_file(items[i].path);
          buf = &fbuf;
        }
        double t1 = now();
        cv::Mat img;
        decode_jpeg(buf->data(), buf->size(), img);
        if (img.empty()) throw std::runtime_error("cannot decode " + items[i].path);
        double t2 = now();
        frame_any(rc, W, img, rc.conf, out);
        double t3 = now();
        W.t[T_READ] += t1 - t0;
        W.t[T_JPEG] += t2 - t1;
        W.lat.push_back(t3 - t0);
        W.n++;
        W.ndet += (long)out.size();
        if (rc.keep) W.dets.emplace_back(items[i].id, out);
        if (!rc.dump_dir.empty()) dump_frame(rc, W, items[i], img, out);
        if (rc.y26 && rc.verify_every > 0 && i % rc.verify_every == 0) {   // off the latency clock, inside the wall time
          for (int k = 0; k < rc.ys->nblk; k++) {
            long nb, od, vd;
            bool ok;
            if (rc.ys->cpu_attn) {                                    // the engine on the same qkv; the frame is done
              const size_t sz = (size_t)rc.ys->ntok[k] * rc.ys->nh[k] * HD;     // keep the CPU output first
              W.cpo.assign(W.blk[k].bo.p, W.blk[k].bo.p + sz);
              W.cpv.assign(W.blk[k].bv.p, W.blk[k].bv.p + sz);
              rc.ys->mem->flush(W.blk[k].bo);                           // clean the lines the CPU path wrote, or a dirty line
              rc.ys->mem->flush(W.blk[k].bv);                           // written back after the engine DMA overwrites its output
              eng_start(*rc.ys, W, k);
              eng_finish(*rc.ys, W, k);
              long co = 0, cv = 0, cmx = 0;
              for (size_t q = 0; q < sz; q++) {
                int d1 = std::abs((int)W.cpo[q] - (int)W.blk[k].bo.p[q]), d2 = std::abs((int)W.cpv[q] - (int)W.blk[k].bv.p[q]);
                co += d1 != 0;
                cv += d2 != 0;
                cmx = std::max<long>(cmx, std::max(d1, d2));
              }
              W.ver[5] += co;
              W.ver[6] += cv;
              W.ver[7] = std::max(W.ver[7], cmx);
              if ((co || cv) && rc.ys->attn_kind != 3) {
                printf("VERIFY_CPU_VS_ENGINE_MISMATCH image %lld block %d o %ld v %ld max %ld\n", items[i].id, k + 1, co, cv, cmx);
                fflush(stdout);
              }
            }
            golden_check(*rc.ys, W, k, nb, od, vd, ok);
            W.ver[0] += 1;
            W.ver[1] += nb;
            W.ver[2] += od;
            W.ver[3] += vd;
            W.ver[4] += ok ? 0 : 1;
            if (od || vd || !ok) {
              printf("VERIFY_MISMATCH image %lld block %d o %ld v %ld chk_ok %d\n", items[i].id, k + 1, od, vd, (int)ok);
              fflush(stdout);
            }
          }
        }
      }
    } catch (const std::exception& e) {
      W.err = e.what();
    }
    signal_ready();
  };

  std::vector<std::thread> ths;
  for (int i = 0; i < nthreads; i++) ths.emplace_back(worker, i);
  {
    std::unique_lock<std::mutex> lk(mu);
    cv_ready.wait(lk, [&] { return ready.load() >= nthreads; });
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  std::unique_ptr<PowerSampler> ps;
  if (!power_node.empty()) {
    ps.reset(new PowerSampler(power_node));
    ps->start();
  }
  double w0 = now();
  {
    std::lock_guard<std::mutex> lk(mu);
    go.store(true);
    cv_go.notify_all();
  }
  if (rc.dpu_only) {
    std::this_thread::sleep_for(std::chrono::duration<double>(rc.dpu_secs));
    stop.store(true);
  }
  for (auto& t : ths) t.join();
  double wall = now() - w0;
  Result res;
  if (ps) ps->stop(res.active_W, res.peak_W, res.power_samples);
  std::string errs;
  for (int i = 0; i < nthreads; i++)
    if (!workers[i].err.empty()) errs += workers[i].err + "; ";
  if (!errs.empty()) die("worker failed: " + errs);
  std::vector<double> lat;
  for (auto& x : res.t) x = 0;
  for (auto& x : res.ver) x = 0;
  for (int i = 0; i < nthreads; i++) {
    Worker& W = workers[i];
    res.images += W.n;
    res.ndet += W.ndet;
    for (double l : W.lat) lat.push_back(l * 1000.0);
    for (int k = 0; k < T_N; k++) res.t[k] += W.t[k];
    for (int k = 0; k < 7; k++) res.ver[k] += W.ver[k];
    res.ver[7] = std::max(res.ver[7], W.ver[7]);
  }
  if (!rc.dpu_only && res.images != (long)n_items) die("processed " + std::to_string(res.images) + " of " + std::to_string(n_items) + " images");
  res.threads = nthreads;
  res.wall = wall;
  res.fps = res.images / wall;
  res.lat_mean = std::accumulate(lat.begin(), lat.end(), 0.0) / lat.size();
  res.lat_p50 = percentile(lat, 50);
  res.lat_p99 = percentile(lat, 99);
  for (int k = 0; k < T_N; k++) {
    bool cyc = (k == T_CYC1 || k == T_CYC2 || k == T_CYC3);
    res.t[k] = res.t[k] / std::max<long>(res.images, 1) * (cyc ? 1.0 : 1000.0);
  }
  return res;
}

// ------------------------------------------------------------------------------------------------ main
int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  Args a;
  a.parse(argc, argv);
  const std::string family = a.s("family", "y26");
  const std::string mode = a.s("mode", "fps");
  const std::string out_dir = a.s("out_dir", "./cpp/out");
  const std::string tag = a.s("tag", "notag");
  if (family != "y26" && family != "yolov5" && family != "y11" && family != "y26f" && family != "yolox" && family != "yolov6" &&
      family != "y26l")                                               // YOLO26l
    die("--family y26|yolov5|y11|y26f|yolox|yolov6|y26l");
  if (mode != "fps" && mode != "map" && mode != "gate" && mode != "jpegcheck" && mode != "dpu" && mode != "eng" && mode != "attnbench")
    die("--mode fps|map|gate|jpegcheck|dpu|eng|attnbench");
  G_TURBO = a.s("jpeg", "turbo") == "turbo";
  G_EXACT_UNLB = a.i("exact_unletterbox", 0) != 0;
  G_CAT_PLUS1 = a.i("cat_plus1", 0) != 0;
  printf("DATASET_OPTS exact_unletterbox=%d cat_plus1=%d nc=%d id_map=%s\n", (int)G_EXACT_UNLB, (int)G_CAT_PLUS1, a.i("nc", 80),
         a.s("id_map", "-").c_str());
  const bool y26 = family == "y26" || family == "y11" || family == "y26l";   // y11 uses the split-graph + engine path (y26l too)
  G_Y11 = family == "y11";
  const std::string attn_mode = a.s("attn", "engine");
  if (attn_mode != "engine" && attn_mode != "cpu" && attn_mode != "neon" && attn_mode != "blas") die("--attn engine|cpu|neon|blas");
  if (attn_mode != "engine" && !y26) die("--attn cpu|neon|blas needs --family y26 or y11");
  if (mode == "attnbench" && !y26) die("--mode attnbench needs --family y26 or y11");
  if (mode == "eng" && !y26) die("--mode eng needs --family y26 or y11");
  double conf = a.f("conf", -1.0);
  if (conf < 0) conf = mode == "map" ? 0.001 : 0.25;
  const int max_det = a.i("max_det", 300);
  if (system(("mkdir -p '" + out_dir + "'").c_str()) != 0) die("cannot create " + out_dir);
  MARKER = out_dir + "/stage.txt";
  const int cv_threads = a.i("cv_threads", 1);
  if (cv_threads >= 0) cv::setNumThreads(cv_threads);
  printf("OPENCV %s threads %d\n", CV_VERSION, cv::getNumThreads());
  char exe[512] = {0};
  if (readlink("/proc/self/exe", exe, sizeof exe - 1) > 0) printf("BINARY %s md5=%s\n", exe, md5_file(exe).c_str());

  // ---- images: sorted file names of the folder (COCO val2017 names sort like their ids, the order of the
  // annotation file sorted by id that the Python harness uses)
  std::vector<Item> items;
  {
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
    const std::string id_map = a.s("id_map");
    if (id_map.empty()) {                                            // COCO: the file name is the image id
      for (auto& n : names) items.push_back(Item{atoll(n.substr(0, n.size() - 4).c_str()), dir + "/" + n});
      if (items.empty()) die("no images under " + dir);
      for (size_t i = 1; i < items.size(); i++)
        if (items[i].id <= items[i - 1].id) die("image ids are not increasing with the file names");
    } else {                                                         // VOC / KITTI: ids from the annotation file
      std::map<std::string, long long> ids;
      std::ifstream f(id_map);
      if (!f) die("cannot read --id_map " + id_map);
      std::string fn;
      long long id;
      while (f >> fn >> id) ids[fn] = id;
      for (auto& n : names) {
        auto it = ids.find(n);
        if (it == ids.end()) die("image " + n + " is not in --id_map");
        items.push_back(Item{it->second, dir + "/" + n});
      }
      if (items.empty()) die("no images under " + dir);
      std::sort(items.begin(), items.end(), [](const Item& x, const Item& y) { return x.id < y.id; });
      printf("ID_MAP %zu images mapped from %s\n", items.size(), id_map.c_str());
    }
  }
  if (mode == "map") {
    int lim = a.i("limit", 0);
    if (lim > 0 && (size_t)lim < items.size()) items.resize(lim);
  } else {
    size_t n = (size_t)a.i("n", mode == "gate" ? 20 : (mode == "jpegcheck" ? 100000000 : ((mode == "dpu" || mode == "eng" || mode == "attnbench") ? 1 : 500)));
    if (n < items.size()) items.resize(n);
  }
  std::vector<int> tlist;
  {
    std::stringstream ss(a.s("threads", "1,2,4"));
    std::string tok;
    while (std::getline(ss, tok, ','))
      if (!tok.empty()) tlist.push_back(atoi(tok.c_str()));
  }
  if (mode == "jpegcheck") {                                          // direct libjpeg-turbo path against cv::imdecode
    const int nt = tlist.empty() ? 4 : tlist[0];
    std::atomic<size_t> next{0};
    std::atomic<long> direct{0}, fallback{0}, differ{0}, bytes{0}, canfail{0};
    std::vector<std::thread> ths;
    for (int t = 0; t < nt; t++)
      ths.emplace_back([&] {
        for (;;) {
          size_t i = next.fetch_add(1);
          if (i >= items.size()) break;
          std::vector<uint8_t> buf = read_file(items[i].path);
          cv::Mat x, y = cv::imdecode(cv::Mat(1, (int)buf.size(), CV_8UC1, (void*)buf.data()), cv::IMREAD_COLOR);
          if (!decode_turbo(buf.data(), buf.size(), x)) {
            fallback++;
            continue;
          }
          direct++;
          const size_t nb = (size_t)y.rows * y.cols * 3;
          const bool same = x.rows == y.rows && x.cols == y.cols && y.isContinuous() && x.isContinuous() &&
                            memcmp(x.data, y.data, nb) == 0;
          if (!same) {
            differ++;
            printf("JPEGCHECK_DIFF image %lld\n", items[i].id);
          } else {
            bytes += (long)nb;
            if (i == 0) {                                            // the comparison must be able to fail
              x.data[5] ^= 1;
              if (memcmp(x.data, y.data, nb) != 0) canfail++;
            }
          }
        }
      });
    for (auto& t : ths) t.join();
    printf("JPEGCHECK images %zu: direct libjpeg-turbo %ld (pixels identical to cv::imdecode in %ld, DIFFERENT in %ld, %ld bytes "
           "compared), left to cv::imdecode (EXIF segment or not 1 / 3 components) %ld; a flipped bit is detected: %s\n",
           items.size(), direct.load(), direct.load() - differ.load(), differ.load(), bytes.load(), fallback.load(),
           canfail.load() ? "yes" : "NO");
    const bool ok = differ.load() == 0 && canfail.load() == 1;
    printf("JPEGCHECK %s\n", ok ? "PASS" : "FAIL");
    stage(std::string("JPEGCHECK ") + (ok ? "PASS" : "FAIL"));
    _exit(ok ? 0 : 1);
  }
  if (mode == "gate" || mode == "eng" || mode == "attnbench") tlist = {1};
  if (mode == "map") tlist.resize(1);
  const int max_t = *std::max_element(tlist.begin(), tlist.end());
  const double fclk0 = a.f("fclk0_read", NAN);
  const std::string bit_md5 = a.s("bit_md5", "unknown");
  stage("start tag=" + tag + " family=" + family + " mode=" + mode + " images=" + std::to_string(items.size()) + " fclk0=" +
        a.s("fclk0_read", "nan"));

  RunCfg rc;
  rc.y26 = y26;
  rc.conf = conf;
  rc.conf2 = a.f("conf2", -1.0);
  rc.warmup = a.i("warmup", 5);
  rc.verify_every = a.i("verify_every", 0);
  rc.keep = mode == "map";
  rc.dpu_only = mode == "dpu";
  rc.dpu_secs = a.f("dpu_secs", 10.0);
  G_DPU_PRIO = a.i("dpu_prio", 0);
  rc.dump_dir = mode == "gate" ? a.s("dump_dir", "") : "";
  if (!rc.dump_dir.empty() && system(("mkdir -p '" + rc.dump_dir + "'").c_str()) != 0) die("cannot create the dump folder");

  Y26Shared ys;
  V5Shared vs;
  Engine eng;
  XrtMem mem;
  std::vector<Worker> workers(max_t);
  std::string fingerprint, md5s, model_path;
  int in_size = 0;
  double eng_mhz = NAN;
  stage("dpu_runners");
  if (y26) {
    const bool y11 = family == "y11";                                // SegA, SegB only, one engine block
    const bool l3 = family == "y26l";                                // SegA, SegB1, SegB2, SegC, three engine blocks
    ys.y11 = y11;
    ys.l3 = l3;
    ys.nblk = y11 ? 1 : (l3 ? 3 : 2);
    ys.cpu_attn = attn_mode != "engine";
    ys.attn_kind = attn_mode == "cpu" ? 1 : attn_mode == "neon" ? 2 : attn_mode == "blas" ? 3 : 0;
    ys.attn_threads = std::max(1, a.i("attn_threads", 1));
    if (ys.attn_kind == 2 && a.i("neon_ver", 2) == 1) ys.attn_kind = 4;     // the first NEON form, for comparison
    G_NEON_V16 = a.i("neon_v16", 1) != 0;
    if (ys.attn_kind == 3 || mode == "attnbench") {
      blas_open(a.s("blas_lib", "/usr/local/share/pynq-venv/lib/python3.10/site-packages/numpy.libs/libopenblas64_p-r0-17488984.3.23.dev.so"));
      printf("V_EXPF max relative error vs exp on [-87, 0]: %.3g\n", v_expf_selfcheck());
    }
    ys.A.load(a.s("segA"));
    ys.B.load(l3 ? a.s("segB2") : a.s("segB"));                     // B = SegB2
    if (!y11) ys.C.load(a.s("segC"));
    if (l3) ys.B1.load(a.s("segB1"));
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
      die("unexpected split-graph layout");
    }
    if (l3 && (ys.B1.in_pos.size() != 3 || ys.B1.taps.size() != 1 || ys.B1.qkv.size() != 1 || !ys.B1.head.empty()))   // YOLO26l
      die("unexpected SegB1 layout (expected inputs o, v, x and outputs x1 tap + qkv)");
    printf("S26 family=%s attn=%s blocks=%d\n", family.c_str(), attn_mode.c_str(), ys.nblk);
    Model& m = ys.model;
    m.family = family;
    m.size = A.in[0].shape[1];
    m.nc = a.i("nc", 80);                                            // 20 for VOC, 8 for KITTI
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
    // glue plan (bench_e2e.Pipe.frame)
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
    add(ys.glueA, A, ta, 0, ca, B, B.in_pos[2]);                    // a
    if (l3) {                                                        // b -> SegB1 input 2; x1 (SegB1 tap) -> SegB2 input 3
      Graph& B1 = ys.B1;
      add(ys.glueA1, A, ta, ca, ca, B1, B1.in_pos[2]);
      add(ys.glueB1, B1, B1.taps[0], 0, B1.out[B1.taps[0]].shape[3], B, B.in_pos[3]);
    } else {
      add(ys.glueA, A, ta, ca, ca, B, B.in_pos[3]);                 // b
    }
    for (int k = 0; k < n_skip; k++) add(ys.glueA, A, A.taps[k], 0, A.out[A.taps[k]].shape[3], B, B.in_pos[4 + k]);
    if (!y11) {
      const int tb = B.taps[0], cb = B.out[tb].shape[3] / 2;
      add(ys.glueB, B, B.taps[1], 0, B.out[B.taps[1]].shape[3], C, C.in_pos[2]);
      add(ys.glueB, B, tb, 0, cb, C, C.in_pos[3]);
      add(ys.glueB, B, tb, cb, cb, C, C.in_pos[4]);
    }
    const bool alias = a.i("alias", 1) != 0;
    for (auto* ops : {&ys.glueA, &ys.glueB, &ys.glueA1, &ys.glueB1})
      for (auto& op : *ops) {
        op.aliased = alias && op.d == 0 && op.cn == op.src_c;       // whole tensor, same fix_point: no copy
        printf("GLUE %s out%d[%d:%d] -> in%d shift %d %s\n",
               ops == &ys.glueA ? (l3 ? "A->B2" : "A->B") : ops == &ys.glueB ? (l3 ? "B2->C" : "B->C") : ops == &ys.glueA1 ? "A->B1" : "B1->B2",
               op.src, op.c0, op.c0 + op.cn, op.dst, op.d, op.aliased ? "ALIASED (no copy)" : "");
      }
    for (int p : B.head) ys.head_info.push_back(B.out[p]);
    if (!y11)
      for (int p : C.head) ys.head_info.push_back(C.out[p]);
    // engine blocks (bench_e2e.Pipe.__init__)
    stage("engine_open");
    eng_mhz = a.f("eng_mhz", 150.0) * (std::isnan(fclk0) ? 100.0 : fclk0) / 100.0;
    eng.open_regs(eng_mhz, a.s("eng_wait", "sleep") == "sleep");
    const bool nok = neon_ok(512, eng.eb);
    printf("G13 attn=%s attn_threads=%d engine_eb=%d neon_exact_range=%d etab_max=%d\n", attn_mode.c_str(), ys.attn_threads, eng.eb,
           (int)nok, G_ETAB_MAX);
    eng.overshoot_s = a.f("eng_overshoot_us", 60.0) * 1e-6;
    mem.open_dev((unsigned)a.i("xrt_memidx", 0));
    ys.eng = &eng;
    ys.mem = &mem;
    ys.overlap = a.i("overlap", 1) != 0;
    for (int k = 0; k < ys.nblk; k++) {
      Graph& P = prod_g(ys, k);                                      // A->B1, B1->B2, B2->C for y26l
      Graph& Q = cons_g(ys, k);
      const TInfo& tq = P.out[P.qkv[0]];
      const TInfo& to = Q.in[Q.in_pos[0]];
      const TInfo& tv = Q.in[Q.in_pos[1]];
      const int cq = tq.shape[3], dim = cq / 2, nh = std::max(dim / 64, 1), hd = dim / nh, kd = hd / 2;   // bench_split.attn_cfg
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
    for (int i = 0; i < max_t; i++) {
      y26_setup_worker(ys, workers[i]);
      for (int k = 0; k < ys.nblk; k++) {
        const Blk& b = workers[i].blk[k];
        printf("ENGINE_BLOCK thread%d block%d N=%d NH=%d fq=%d fo=%d fv=%d KMUL=%d KSH=%d OSH=%d VSH=%d IN 0x%08llx O 0x%08llx "
               "V 0x%08llx zero_copy=1 cacheable=1\n", i, k + 1, ys.ntok[k], ys.nh[k], ys.fq[k], ys.fo[k], ys.fv[k], ys.kmul[k],
               ys.ksh[k], ys.osh[k], ys.vsh[k], (unsigned long long)b.bq.pa, (unsigned long long)b.bo.pa, (unsigned long long)b.bv.pa);
      }
    }
    stage("engine_configure_check");
    for (int k = 0; k < ys.nblk; k++) eng.configure_checked(workers[0].blk[k].job);
    stage("engine_first_runs");
    {
      cv::Mat img0 = cv::imread(items[0].path, cv::IMREAD_COLOR);
      if (img0.empty()) die("cannot read " + items[0].path);
      Worker& W = workers[0];
      W.reset();
      std::vector<Det> out;
      y26_frame(ys, W, img0, conf, out);
      for (int k = 0; k < ys.nblk; k++) {
        long nb, od, vd;
        bool ok;
        if (ys.cpu_attn) {                                           // CPU output of the frame vs the engine on the same qkv
          const size_t sz = (size_t)ys.ntok[k] * ys.nh[k] * HD;
          std::vector<int8_t> co(W.blk[k].bo.p, W.blk[k].bo.p + sz), cvv(W.blk[k].bv.p, W.blk[k].bv.p + sz);
          mem.flush(W.blk[k].bo);                                    // clean the CPU-written lines before the engine DMA
          mem.flush(W.blk[k].bv);
          eng_start(ys, W, k);
          eng_finish(ys, W, k);
          long dcpu = 0;
          for (size_t i = 0; i < sz; i++) dcpu += (co[i] != W.blk[k].bo.p[i]) + (cvv[i] != W.blk[k].bv.p[i]);
          printf("CPU_ATTN_FIRST_RUN block%d CPU output vs engine output: %ld of %zu bytes differ\n", k + 1, dcpu, 2 * sz);
          if (dcpu && ys.attn_kind != 3) die("CPU attention output differs from the engine");
        }
        golden_check(ys, W, k, nb, od, vd, ok);
        double cyc = W.t[T_CYCK[k]];
        printf("ENGINE_FIRST_RUN block%d cycles %.0f = %.4f ms at %.3f MHz | wall %.4f ms | golden (C++): o differ %ld v differ %ld "
               "of %ld bytes, CHK %s (0x%08x)\n", k + 1, cyc, cyc / (eng_mhz * 1e3), eng_mhz, 1e3 * W.t[T_ENGWK[k]],
               od, vd, nb, ok ? "equal" : "DIFFERENT", W.chk[k]);
        if (od || vd || !ok) die("first engine run differs from the golden model");
        // the check itself must be able to fail: one output byte moved by 1 LSB has to be reported
        golden_check(ys, W, k, nb, od, vd, ok, true);
        if (od != 1 || ok) die("golden check did not report a perturbed byte");
      }
      printf("GOLDEN_CHECK_CAN_FAIL yes (a 1-LSB change of one o byte is reported in every block)\n");
    }
    fingerprint = A.fp;
    md5s = A.md5 + (l3 ? "+" + ys.B1.md5 : std::string()) + "+" + B.md5 + (y11 ? std::string() : "+" + C.md5);   // A+B1+B2+C
    model_path = A.path;
    in_size = m.size;
  } else {
    vs.G.load(a.s("xmodel"));
    {
      auto r = vs.G.runner();
      vs.G.bind(r.get());
    }
    Graph& G = vs.G;
    Model& m = vs.model;
    m.family = family;                                               // yolov5 or y26f
    m.size = G.in[0].shape[1];
    G_LB_SIZE = m.size;
    if (G.in[0].shape[1] != G.in[0].shape[2] || G.in[0].shape[3] != 3) die("unexpected input shape");
    m.in_fp = G.in[0].fp;
    m.rgb = a.i("rgb", family == "yolox" ? 0 : 1) != 0;
    m.center = a.i("lb_center", family == "yolox" ? 0 : 1) != 0;      // bench_board.py: top-left for yolox
    m.pad = 114;
    m.max_det = max_det;
    m.conf = conf;
    m.iou = a.f("iou", -1.0);
    const bool zoo = family == "yolov5" || family == "yolox" || family == "yolov6";
    G_V6_NPSEL = a.i("v6_numpy_select", 1) != 0;
    if (family == "yolov6") printf("YOLOV6_CUT %s\n", G_V6_NPSEL ? "NumPy argpartition port (introselect)" : "ties to the lower index");
    if (zoo && a.s("prototxt").empty()) die("--family " + family + " needs --prototxt");
    Proto p;
    if (zoo) p = parse_prototxt(a.s("prototxt"));
    else m.nc = a.i("nc", 80);                                       // y26f: mean 0, scale 1/255, no anchors
    if (p.mean.size() == 3) for (int c = 0; c < 3; c++) m.mean[c] = p.mean[c];
    if (p.scale.size() == 3) for (int c = 0; c < 3; c++) m.scale[c] = p.scale[c];
    if (!p.num_classes.empty()) m.nc = (int)p.num_classes[0];
    if (family == "yolov5") anchors_for_tensors(p, G.out, m);
    if (m.iou < 0 && !p.nms.empty()) m.iou = p.nms[0];
    if (m.iou < 0) m.iou = 0.65;
    m.make_lut();
    if (m.row_selfcheck()) die("NEON input table differs from the scalar table");
    printf("PROTOTXT mean(BGR)=(%g, %g, %g) scale(BGR)=(%.9g, %.9g, %.9g) nc=%d iou=%g anchors=", m.mean[0], m.mean[1], m.mean[2],
           m.scale[0], m.scale[1], m.scale[2], m.nc, m.iou);
    for (auto& g : m.anchors) {
      printf("[");
      for (float v : g) printf("%g ", v);
      printf("] ");
    }
    printf("[%s]\n", m.anchor_note.c_str());
    printf("INPUT_LUT rounding=half_up letterbox_center=%d rgb=%d pad=114\nINPUT (1, %d, %d, 3) fix_point %d\n", (int)m.center, (int)m.rgb, m.size,
           m.size, m.in_fp);
    for (auto& t : G.out) printf("OUT (%d, %d, %d, %d) fix_point %d %s\n", t.shape[0], t.shape[1], t.shape[2], t.shape[3], t.fp, t.name.c_str());
    printf("XMODEL md5=%s fingerprint=%s\n", G.md5.c_str(), G.fp.c_str());
    for (int i = 0; i < max_t; i++) {
      workers[i].r.r = G.runner();
      workers[i].r.alloc(G);
      workers[i].r.finalize();
      if (family == "y26f" || family == "yolov6") {                  // the six head tensors of the one graph (+ yolov6m)
        std::vector<const int8_t*> t(workers[i].r.out.begin(), workers[i].r.out.end());
        workers[i].levels = split_levels(t, G.out, m.size, m.nc);
      }
    }
    fingerprint = G.fp;
    md5s = G.md5;
    model_path = G.path;
    in_size = m.size;
  }
  rc.ys = &ys;
  rc.vs = &vs;

  // ---- JPEGs in RAM
  const bool preload = a.i("no_preload", 0) == 0;
  std::vector<std::vector<uint8_t>> blobs(items.size());
  {
    size_t tot = 0;
    for (size_t i = 0; i < items.size(); i++) {
      if (preload || i == 0) {
        blobs[i] = read_file(items[i].path);
        tot += blobs[i].size();
      }
    }
    printf("PRELOADED %zu JPEGs, %.1f MB\n", preload ? items.size() : (size_t)1, tot / 1e6);
  }
  std::string node, node_name;
  find_power_node(node, node_name);
  double idle = idle_power(node);
  printf("POWER_NODE %s NAME %s IDLE_W %.3f\n", node.empty() ? "none" : node.c_str(), node_name.empty() ? "none" : node_name.c_str(), idle);
  printf("BENCH_CPP tag=%s family=%s mode=%s images=%zu conf=%g max_det=%d overlap=%d eng_wait=%s verify_every=%d cv_threads=%d "
         "dpu_prio=%d bit_md5=%s fclk0=%.3f\n", tag.c_str(), family.c_str(), mode.c_str(), items.size(), conf, max_det, a.i("overlap", 1),
         a.s("eng_wait", "sleep").c_str(), rc.verify_every, cv::getNumThreads(), G_DPU_PRIO, bit_md5.c_str(), fclk0);
  fflush(stdout);

  if (mode == "attnbench") {                                         // time per attention block, every implementation
    Worker& W = workers[0];
    const int reps_s = a.i("reps_scalar", 5), reps = a.i("reps", 50), reps_e = a.i("reps_eng", 200);
    std::vector<int> ths;
    {
      std::stringstream ss(a.s("attn_threads_list", "1,2,4"));
      std::string tok;
      while (std::getline(ss, tok, ','))
        if (!tok.empty()) ths.push_back(atoi(tok.c_str()));
    }
    const std::string cp = out_dir + "/attn_blocks.csv";
    const bool nf = !file_exists(cp);
    FILE* f = fopen(cp.c_str(), "a");
    if (!f) die("cannot write " + cp);
    if (nf) fprintf(f, "date,tag,block,n_tok,n_heads,method,threads,reps,median_ms,min_ms,max_ms,bytes,differ_vs_integer,max_abs_diff,e_nonzero_frac,image\n");
    auto med = [](std::vector<double> v, double& mn, double& mx) {
      std::sort(v.begin(), v.end());
      mn = v.front();
      mx = v.back();
      return v[v.size() / 2];
    };
    bool fail = false;
    for (int k = 0; k < ys.nblk; k++) {
      Blk& b = W.blk[k];
      const int n = ys.ntok[k], nh = ys.nh[k];
      const size_t sz = (size_t)n * nh * HD;
      std::vector<int8_t> go(sz), gw(sz), oo(sz), ow(sz);
      golden_block(b.bq.p, n, nh, ys.kmul[k], ys.ksh[k], ys.osh[k], ys.vsh[k], eng.eb, go.data(), gw.data());
      auto cmp = [&](const int8_t* xo, const int8_t* xw, long& d, long& mx) {
        d = 0;
        mx = 0;
        for (size_t q = 0; q < sz; q++) {
          int d1 = std::abs((int)xo[q] - (int)go[q]), d2 = std::abs((int)xw[q] - (int)gw[q]);
          d += (d1 != 0) + (d2 != 0);
          mx = std::max<long>(mx, std::max(d1, d2));
        }
      };
      if (a.i("phase_prof", 0)) {                                    // phase split of NEON v2, 1 thread, 5 runs
        G_PHASE_PROF = true;
        for (auto& v : G_PH) v = 0;
        for (int r = 0; r < 5; r++)
          cpu_attn_block(2, 1, b.bq.p, n, nh, ys.kmul[k], ys.ksh[k], ys.osh[k], ys.vsh[k], eng.eb, ys.fq[k], oo.data(), ow.data());
        G_PHASE_PROF = false;
        printf("NEON_PHASES block%d per block (ms): pack %.3f q.k %.3f u %.3f compaction %.3f e*v+out %.3f (timer included)\n", k + 1,
               G_PH[0] * 200, G_PH[1] * 200, G_PH[2] * 200, G_PH[3] * 200, G_PH[4] * 200);
      }
      long nnz = 0;
      cpu_attn_block(2, 1, b.bq.p, n, nh, ys.kmul[k], ys.ksh[k], ys.osh[k], ys.vsh[k], eng.eb, ys.fq[k], oo.data(), ow.data(), &nnz);
      const double dens = (double)nnz / ((double)n * n * nh);
      auto report = [&](const char* meth, int T, std::vector<double>& ts, long d, long mx) {
        double mn, mxx;
        double m = med(ts, mn, mxx);
        printf("ATTN_BLOCK block%d N=%d NH=%d method=%-6s threads=%d reps %zu median %.4f ms min %.4f max %.4f | output vs integer "
               "definition: %ld of %zu bytes differ, max |diff| %ld | e nonzero %.4f\n", k + 1, n, nh, meth, T, ts.size(), 1e3 * m,
               1e3 * mn, 1e3 * mxx, d, 2 * sz, mx, dens);
        fprintf(f, "%s,%s,%d,%d,%d,%s,%d,%zu,%.5f,%.5f,%.5f,%zu,%ld,%ld,%.5f,%s\n", date_str().c_str(), tag.c_str(), k + 1, n, nh, meth, T,
                ts.size(), 1e3 * m, 1e3 * mn, 1e3 * mxx, 2 * sz, d, mx, dens, items[0].path.c_str());
        fflush(f);
        fflush(stdout);
      };
      std::vector<double> ts;
      long d, mx;
      for (int r = 0; r < reps_s; r++) {                             // scalar integer definition (the --attn cpu path)
        double t0 = now();
        golden_block(b.bq.p, n, nh, ys.kmul[k], ys.ksh[k], ys.osh[k], ys.vsh[k], eng.eb, oo.data(), ow.data());
        ts.push_back(now() - t0);
      }
      cmp(oo.data(), ow.data(), d, mx);
      report("scalar", 1, ts, d, mx);
      for (int kind : {4, 2, 3}) {
        for (int T : ths) {
          ts.clear();
          for (int r = 0; r < reps + 3; r++) {
            std::fill(oo.begin(), oo.end(), 0);
            double t0 = now();
            cpu_attn_block(kind, T, b.bq.p, n, nh, ys.kmul[k], ys.ksh[k], ys.osh[k], ys.vsh[k], eng.eb, ys.fq[k], oo.data(), ow.data());
            if (r >= 3) ts.push_back(now() - t0);
          }
          cmp(oo.data(), ow.data(), d, mx);
          if (kind == 2 || kind == 4) {
            if (d) fail = true;
            oo[3] ^= 1;                                               // the comparison must see a 1-LSB change
            long d2, mx2;
            cmp(oo.data(), ow.data(), d2, mx2);
            if (d2 != 1) die("attnbench comparison did not report a perturbed byte");
          }
          report(kind == 2 ? "neon" : kind == 4 ? "neon1" : "blas", T, ts, d, mx);
        }
      }
      ts.clear();
      std::vector<double> hw;
      for (int r = 0; r < reps_e; r++) {                             // the engine, as the pipeline calls it
        double t0 = now();
        eng_start(ys, W, k);
        double wall;
        uint32_t cyc, chk;
        eng.finish(wall, cyc, chk);
        mem.invalidate(b.bo);
        mem.invalidate(b.bv);
        ts.push_back(now() - t0);
        hw.push_back(cyc / (eng_mhz * 1e6));
      }
      cmp(b.bo.p, b.bv.p, d, mx);
      if (d) fail = true;
      report("engine", 1, ts, d, mx);
      report("eng_hw", 1, hw, d, mx);
    }
    fclose(f);
    printf("ATTNBENCH %s (NEON and engine outputs vs the integer definition), neon fallbacks %ld, v2 queries on the safe q.k form %ld\n", fail ? "FAIL" : "PASS",
           G_NEON_FALLBACK.load(), G_NEON_SAFEQ.load());
    stage(std::string("BENCH_DONE rc=") + (fail ? "1" : "0"));
    fflush(stdout);
    _exit(fail ? 1 : 0);
  }

  if (mode == "eng") {                                               // engine power and time alone, no DPU
    const int kb = a.i("eng_block", 1) - 1;
    const double secs = a.f("eng_secs", 60.0);
    if (kb < 0 || kb >= ys.nblk) die("--eng_block out of range");
    if (node.empty()) die("no power sensor");
    Worker& W = workers[0];
    Blk& b = W.blk[kb];
    const size_t sz = (size_t)ys.ntok[kb] * ys.nh[kb] * HD;
    auto sample = [&](const char* what, const std::function<void(long&, double&)>& body, double& mean, double& peak, int& ns,
                      long& runs, double& hw_sum, double& wall) {
      PowerSampler ps(node);
      ps.start();
      double t0 = now();
      runs = 0;
      hw_sum = 0;
      while (now() - t0 < secs) body(runs, hw_sum);
      wall = now() - t0;
      ps.stop(mean, peak, ns);
      printf("ENG_PHASE %s secs %.2f runs %ld power mean %.4f W peak %.4f W samples %d\n", what, wall, runs, mean, peak, ns);
      fflush(stdout);
    };
    std::vector<double> cyc_all;
    double m_idle, p_idle, m_act, p_act, m_ctl, p_ctl, hw_idle, hw_act, hw_ctl, w_idle, w_act, w_ctl;
    int n_idle, n_act, n_ctl;
    long r_idle, r_act, r_ctl;
    stage("eng_idle");
    sample("idle", [&](long&, double&) { std::this_thread::sleep_for(std::chrono::milliseconds(50)); }, m_idle, p_idle, n_idle,
           r_idle, hw_idle, w_idle);
    stage("eng_active");
    double hw_s = 0;
    sample("active", [&](long& runs, double& hws) {                  // the pipeline's own engine calls, back to back
             eng_start(ys, W, kb);
             double wall;
             uint32_t cyc, chk;
             eng.finish(wall, cyc, chk);
             mem.invalidate(b.bo);
             mem.invalidate(b.bv);
             W.chk[kb] = chk;
             cyc_all.push_back(cyc);
             hws += cyc / (eng_mhz * 1e6);
             runs++;
           }, m_act, p_act, n_act, r_act, hw_act, w_act);
    hw_s = hw_act / std::max<long>(r_act, 1);
    long nb, od, vd;
    bool ok;
    golden_check(ys, W, kb, nb, od, vd, ok);                         // the last run's output
    printf("ENG_CHECK block%d after %ld runs: o differ %ld v differ %ld of %ld bytes, CHK %s\n", kb + 1, r_act, od, vd, nb,
           ok ? "equal" : "DIFFERENT");
    stage("eng_control");
    const double ov_s = eng.overshoot_s;
    sample("control", [&](long& runs, double&) {                     // same CPU pattern, no START: the engine stays idle
             mem.flush(b.bq);
             double t0 = now();
             double rem = hw_s - ov_s;
             if (rem > 20e-6) std::this_thread::sleep_for(std::chrono::duration<double>(rem));
             while (now() - t0 < hw_s) (void)eng.rd(R_STATUS);
             mem.invalidate(b.bo);
             mem.invalidate(b.bv);
             runs++;
           }, m_ctl, p_ctl, n_ctl, r_ctl, hw_ctl, w_ctl);
    std::vector<double> cs = cyc_all;
    std::sort(cs.begin(), cs.end());
    const double cmed = cs.empty() ? NAN : cs[cs.size() / 2];
    printf("ENG_RESULT tag=%s block%d N=%d NH=%d eng_mhz=%.3f runs %ld hw_ms median %.4f min %.4f max %.4f | wall per run %.4f ms | "
           "duty %.3f | W idle %.4f active %.4f control %.4f | active-idle %.4f W, active-control %.4f W, control-idle %.4f W | "
           "check %s\n", tag.c_str(), kb + 1, ys.ntok[kb], ys.nh[kb], eng_mhz, r_act, cmed / (eng_mhz * 1e3),
           cs.empty() ? NAN : cs.front() / (eng_mhz * 1e3), cs.empty() ? NAN : cs.back() / (eng_mhz * 1e3),
           1e3 * w_act / std::max<long>(r_act, 1), hw_act / w_act, m_idle, m_act, m_ctl, m_act - m_idle, m_act - m_ctl,
           m_ctl - m_idle, (od || vd || !ok) ? "FAIL" : "BIT_EXACT");
    {
      const std::string ep = out_dir + "/eng_power.csv";
      bool nf = !file_exists(ep);
      FILE* f = fopen(ep.c_str(), "a");
      if (f) {
        if (nf) fprintf(f, "date,tag,block,n_tok,n_heads,eng_mhz,secs,runs,hw_ms_median,wall_ms_per_run,duty,idle_W,active_W,control_W,"
                           "active_minus_idle_W,active_minus_control_W,samples_idle,samples_active,samples_control,check,bit_md5,xmodel_md5,fclk0_mhz\n");
        fprintf(f, "%s,%s,%d,%d,%d,%.3f,%.2f,%ld,%.5f,%.5f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%d,%d,%d,%s,%s,%s,%.3f\n", date_str().c_str(),
                tag.c_str(), kb + 1, ys.ntok[kb], ys.nh[kb], eng_mhz, secs, r_act, cmed / (eng_mhz * 1e3),
                1e3 * w_act / std::max<long>(r_act, 1), hw_act / w_act, m_idle, m_act, m_ctl, m_act - m_idle, m_act - m_ctl, n_idle,
                n_act, n_ctl, (od || vd || !ok) ? "FAIL" : "BIT_EXACT", bit_md5.c_str(), (ys.A.md5 + "+" + ys.B.md5).c_str(), fclk0);
        fclose(f);
      }
    }
    printf("ENGINE_END runs %ld STATUS 0x%x ERR 0x%x\n", eng.runs, eng.rd(R_STATUS), eng.rd(R_ERR));
    stage(std::string("BENCH_DONE rc=") + ((od || vd || !ok) ? "1" : "0"));
    printf("BENCH_DONE\n");
    fflush(stdout);
    _exit((od || vd || !ok) ? 1 : 0);
  }

  const std::string csv_path = out_dir + "/bench_cpp.csv";
  const char* hdr = "date,tag,family,mode,threads,images,input,conf,fps,lat_mean_ms,lat_p50_ms,lat_p99_ms,read_ms,jpeg_ms,pre_ms,"
                    "dpu_ms,dpuA_ms,dpuB_ms,dpuC_ms,glueA_ms,glueB_ms,attn1_ms,attn2_ms,post_ms,eng_lockwait_ms,"
                    "eng_start_to_done_ms,eng_hw_ms,eng_cycles_b1,eng_cycles_b2,eng_mhz,idle_W,active_W,peak_W,fps_per_W,"
                    "power_samples,dets_per_image,verify_runs,verify_bytes,verify_o_diff,verify_v_diff,verify_chk_bad,fingerprint,"
                    "xmodel_md5,bit_md5,model,power_sensor,fclk0_mhz,cv_threads,overlap,eng_wait,preload,warmup,opencv,binary_md5,jpeg_path,dpu_prio,attn,"
                    "dpuB1_ms,glueB1_ms,attn3_ms,eng_cycles_b3";   // four columns at the end
  const std::string bin_md5 = md5_file(exe);
  int rcode = 0;
  for (int nt : tlist) {
    stage("run_begin threads=" + std::to_string(nt));
    Result r = run_config(rc, workers, nt, items, blobs, preload, node);
    const double dpu = r.t[T_DPUA] + r.t[T_DPUB] + r.t[T_DPUC] + r.t[T_DPUB1];   // + SegB1 (0 otherwise)
    const double lockw = r.t[T_LOCKW1] + r.t[T_LOCKW2] + r.t[T_LOCKW3], engw = r.t[T_ENGW1] + r.t[T_ENGW2] + r.t[T_ENGW3];
    const double hw = y26 ? (r.t[T_CYC1] + r.t[T_CYC2] + r.t[T_CYC3]) / (eng_mhz * 1e3) : 0.0;
    const double fpw = (r.active_W == r.active_W && r.active_W > 0) ? r.fps / r.active_W : NAN;
    if (y26)
      printf("RESULT tag=%s family=%s attn=%s threads=%d fps=%.2f lat_ms mean=%.2f p50=%.2f p99=%.2f | jpeg=%.2f pre=%.2f | "
             "dpuA=%.2f dpuB=%.2f dpuC=%.2f (DPU %.2f) | engine1=%.3f engine2=%.3f (stage %.3f: lock wait %.3f, START-to-DONE %.3f, "
             "hardware %.3f = %.0f + %.0f cycles at %.2f MHz) | glueA=%.2f glueB=%.2f | post=%.2f | W idle=%.3f active=%.3f "
             "fps/W=%.2f | dets/img %.2f\n", tag.c_str(), family.c_str(), attn_mode.c_str(), nt, r.fps, r.lat_mean, r.lat_p50, r.lat_p99, r.t[T_JPEG], r.t[T_PRE],
             r.t[T_DPUA], r.t[T_DPUB], r.t[T_DPUC], dpu, r.t[T_ATTN1], r.t[T_ATTN2], r.t[T_ATTN1] + r.t[T_ATTN2], lockw, engw, hw,
             r.t[T_CYC1], r.t[T_CYC2], eng_mhz, r.t[T_GLUEA], r.t[T_GLUEB], r.t[T_POST], idle, r.active_W, fpw,
             (double)r.ndet / std::max<long>(r.images, 1));
    if (y26 && ys.l3)                                                // the SegB1 graph and the third block
      printf("RESULT_L3 threads=%d dpuA=%.2f dpuB1=%.2f dpuB2=%.2f dpuC=%.2f (DPU %.2f) | engine1=%.3f engine2=%.3f engine3=%.3f | "
             "cycles %.0f + %.0f + %.0f | glueA=%.2f glueB1=%.2f glueB2=%.2f\n", nt, r.t[T_DPUA], r.t[T_DPUB1], r.t[T_DPUB], r.t[T_DPUC], dpu,
             r.t[T_ATTN1], r.t[T_ATTN2], r.t[T_ATTN3], r.t[T_CYC1], r.t[T_CYC2], r.t[T_CYC3], r.t[T_GLUEA], r.t[T_GLUEB1], r.t[T_GLUEB]);
    else
      printf("RESULT tag=%s family=%s threads=%d fps=%.2f lat_ms mean=%.2f p50=%.2f p99=%.2f | read=%.2f jpeg=%.2f pre=%.2f "
             "dpu=%.2f post=%.2f | W idle=%.3f active=%.3f peak=%.3f fps/W=%.2f | dets/img %.2f\n", tag.c_str(), family.c_str(), nt, r.fps,
             r.lat_mean, r.lat_p50, r.lat_p99, r.t[T_READ], r.t[T_JPEG], r.t[T_PRE], dpu, r.t[T_POST], idle, r.active_W, r.peak_W,
             fpw, (double)r.ndet / std::max<long>(r.images, 1));
    {
      double tr = 0, tt = 0;
      for (int i = 0; i < nt; i++) {
        tr += workers[i].pre.t_resize;
        tt += workers[i].pre.t_table;
      }
      printf("PRE_SPLIT threads=%d resize=%.2f ms table+pad=%.2f ms per frame\n", nt, 1e3 * tr / r.images, 1e3 * tt / r.images);
    }
    if (y26 && rc.verify_every > 0) {
      bool bad = r.ver[2] || r.ver[3] || r.ver[4];
      if (bad) rcode = 1;
      printf("VERIFY threads=%d engine runs checked %ld, output bytes %ld, o differ %ld, v differ %ld, CHK mismatches %ld: %s\n", nt,
             r.ver[0], r.ver[1], r.ver[2], r.ver[3], r.ver[4], bad ? "FAIL" : "BIT_EXACT");
      if (ys.cpu_attn) {                                              // the CPU path's own output against the engine
        const bool cbad = (r.ver[5] || r.ver[6]) && ys.attn_kind != 3;
        if (cbad) rcode = 1;
        printf("VERIFY_CPU_VS_ENGINE threads=%d attn=%s runs %ld, bytes %ld, o differ %ld, v differ %ld, max |diff| %ld: %s\n", nt,
               attn_mode.c_str(), r.ver[0], r.ver[1], r.ver[5], r.ver[6], r.ver[7],
               (r.ver[5] || r.ver[6]) ? (ys.attn_kind == 3 ? "DIFFERENT (float path, expected)" : "FAIL") : "BIT_EXACT");
      }
    }
    {
      bool nf = !file_exists(csv_path);
      FILE* f = fopen(csv_path.c_str(), "a");
      if (!f) die("cannot write " + csv_path);
      if (nf) fprintf(f, "%s\n", hdr);
      fprintf(f, "%s,%s,%s,%s,%d,%ld,%dx%d,%g,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,"
                 "%.4f,%.4f,%.1f,%.1f,%.3f,%.3f,%.3f,%.3f,%.3f,%d,%.2f,%ld,%ld,%ld,%ld,%ld,%s,%s,%s,%s,%s,%.3f,%d,%d,%s,%d,%d,%s,%s,%s,%d,%s,%.3f,%.3f,%.3f,%.1f\n",
              date_str().c_str(), tag.c_str(), family.c_str(), mode.c_str(), nt, r.images, in_size, in_size, conf, r.fps, r.lat_mean,
              r.lat_p50, r.lat_p99, r.t[T_READ], r.t[T_JPEG], r.t[T_PRE], dpu, r.t[T_DPUA], r.t[T_DPUB], r.t[T_DPUC], r.t[T_GLUEA],
              r.t[T_GLUEB], r.t[T_ATTN1], r.t[T_ATTN2], r.t[T_POST], lockw, engw, hw, r.t[T_CYC1], r.t[T_CYC2], y26 ? eng_mhz : 0.0,
              idle, r.active_W, r.peak_W, fpw, r.power_samples, (double)r.ndet / std::max<long>(r.images, 1), r.ver[0], r.ver[1],
              r.ver[2], r.ver[3], r.ver[4], fingerprint.c_str(), md5s.c_str(), bit_md5.c_str(), model_path.c_str(), node_name.c_str(),
              fclk0, cv::getNumThreads(), y26 ? (int)ys.overlap : 0, y26 ? a.s("eng_wait", "sleep").c_str() : "none", (int)preload,
              rc.warmup, CV_VERSION, bin_md5.c_str(), G_TURBO ? "libjpeg-turbo_direct" : "cv_imdecode", G_DPU_PRIO,
              y26 ? attn_mode.c_str() : "none", r.t[T_DPUB1], r.t[T_GLUEB1], r.t[T_ATTN3], r.t[T_CYC3]);   // YOLO26l
      fclose(f);
    }
    if (rc.keep) {
      std::vector<std::pair<long long, std::vector<Det>>*> all;
      for (int i = 0; i < nt; i++)
        for (auto& d : workers[i].dets) all.push_back(&d);
      std::sort(all.begin(), all.end(), [](auto* x, auto* y) { return x->first < y->first; });
      std::string jp = out_dir + "/dets_" + tag + "_map.json";
      if (file_exists(jp) || file_exists(jp + ".gz")) {              // results are never overwritten
        char b[32];
        time_t t = time(nullptr);
        strftime(b, sizeof b, "%Y%m%d_%H%M%S", localtime(&t));
        jp = out_dir + "/dets_" + tag + "_map_" + b + ".json";
      }
      long nrows = 0;
      FILE* f = fopen(jp.c_str(), "w");
      if (!f) die("cannot write " + jp);
      fputc('[', f);
      const char* sep = "";
      for (auto* d : all)
        for (auto& b : d->second) {                                  // y26_common.to_coco
          double x1 = b.x1, y1 = b.y1, x2 = b.x2, y2 = b.y2;
          fprintf(f, "%s{\"image_id\": %lld, \"category_id\": %d, \"bbox\": [%.3f, %.3f, %.3f, %.3f], \"score\": %.5f}", sep,
                  d->first, G_CAT_PLUS1 ? b.cls + 1 : COCO80_TO_91[b.cls], x1, y1, x2 - x1, y2 - y1, (double)b.score);
          sep = ", ";
          nrows++;
        }
      fputc(']', f);
      fclose(f);
      f = fopen((jp + ".ids.json").c_str(), "w");
      fputc('[', f);
      for (size_t i = 0; i < all.size(); i++) fprintf(f, "%s%lld", i ? ", " : "", all[i]->first);
      fputc(']', f);
      fclose(f);
      f = fopen((jp + ".bench.json").c_str(), "w");
      fprintf(f, "{\n \"tag\": \"%s\",\n \"family\": \"%s\",\n \"mode\": \"map\",\n \"pipeline\": \"bench_cpp (C++)\",\n \"conf\": %g,\n"
                 " \"iou\": %g,\n \"max_det\": %d,\n \"imgsz\": %d,\n \"images\": %zu,\n \"rows\": %ld,\n \"model\": \"%s\",\n"
                 " \"xmodel_md5\": \"%s\",\n \"fingerprint\": \"%s\",\n \"bit_md5\": \"%s\",\n \"fclk0_mhz\": %.3f,\n \"eng_mhz\": %.3f,\n"
                 " \"overlap\": %d,\n \"verify_every\": %d,\n \"verify\": {\"engine_runs_checked\": %ld, \"bytes\": %ld, \"o_diff\": %ld, "
                 "\"v_diff\": %ld, \"chk_bad\": %ld},\n \"engine_runs_total\": %ld,\n \"threads\": %d,\n \"fps\": %.3f,\n"
                 " \"binary_md5\": \"%s\",\n \"opencv\": \"%s\",\n \"attn\": \"%s\",\n \"date\": \"%s\"\n}\n",
              tag.c_str(), family.c_str(), conf, y26 ? -1.0 : vs.model.iou, max_det, in_size, all.size(), nrows, model_path.c_str(),
              md5s.c_str(), fingerprint.c_str(), bit_md5.c_str(), fclk0, y26 ? eng_mhz : 0.0, y26 ? (int)ys.overlap : 0,
              rc.verify_every, r.ver[0], r.ver[1], r.ver[2], r.ver[3], r.ver[4], y26 ? eng.runs : 0L, nt, r.fps, bin_md5.c_str(),
              CV_VERSION, y26 ? attn_mode.c_str() : "none", date_str().c_str());
      fclose(f);
      printf("DETS_WRITTEN %ld rows %zu images -> %s\n", nrows, all.size(), jp.c_str());
    }
    char b[64];
    snprintf(b, sizeof b, "run_done threads=%d fps=%.2f", nt, r.fps);
    stage(b);
    std::this_thread::sleep_for(std::chrono::seconds(2));
  }
  if (y26) printf("ENGINE_END runs %ld STATUS 0x%x ERR 0x%x\n", eng.runs, eng.rd(R_STATUS), eng.rd(R_ERR));
  if (G_DPU_PRIO) printf("DPU_PRIO %d: scheduler calls that failed %ld\n", G_DPU_PRIO, G_PRIO_FAIL.load());
  printf("JPEG_DECODE direct libjpeg-turbo %ld, cv::imdecode %ld (warm-up frames included)\n", G_TURBO_N.load(), G_OPENCV_N.load());
  printf("CSV_WRITTEN %s\n", csv_path.c_str());
  stage("BENCH_DONE rc=" + std::to_string(rcode));
  printf("BENCH_DONE\n");
  fflush(stdout);
  _exit(rcode);                                                      // no destructor order games with VART / XRT at exit
}
