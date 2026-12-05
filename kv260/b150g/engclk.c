// engclk.c -- Switches and reads the engine clock enable of overlay B150G through its AXI GPIO at 0xB001_0000.
// yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static volatile uint32_t* g;

static int witness_changes(int n, int us) {
  uint32_t prev = g[2] & 0xffu;
  int ch = 0;
  for (int i = 0; i < n; i++) {
    usleep(us);
    uint32_t v = g[2] & 0xffu;
    if (v != prev) ch++;
    prev = v;
  }
  return ch;
}

int main(int argc, char** argv) {
  if (argc != 2 || (strcmp(argv[1], "read") && strcmp(argv[1], "on") && strcmp(argv[1], "off"))) {
    fprintf(stderr, "usage: engclk read|on|off\n");
    return 2;
  }
  int fd = open("/dev/mem", O_RDWR | O_SYNC);
  if (fd < 0) { perror("open /dev/mem"); return 2; }
  void* p = mmap(NULL, 0x1000, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0xB0010000);
  if (p == MAP_FAILED) { perror("mmap 0xB0010000"); return 2; }
  g = (volatile uint32_t*)p;
  int want = -1;                                           // -1 read only, 0 running, 1 stopped
  if (!strcmp(argv[1], "on")) want = 0;
  if (!strcmp(argv[1], "off")) want = 1;
  if (want >= 0) { g[0] = (uint32_t)want; usleep(2000); }
  uint32_t r = g[0];
  int ch = witness_changes(50, 1000);
  int off = (int)(r & 1u);
  const char* st = ch ? "RUNNING" : "STOPPED";
  int ok = 1;
  if (want == 0) ok = !off && ch > 0;
  if (want == 1) ok = off && ch == 0;
  printf("ENGCLK cmd=%s reg=0x%08x eng_clk_off=%d witness_changes=%d/50 witness=0x%02x state=%s %s\n", argv[1], r, off, ch,
         g[2] & 0xffu, st, want < 0 ? "READ" : (ok ? (want ? "ENGCLK_OFF_OK" : "ENGCLK_ON_OK") : (want ? "ENGCLK_OFF_FAIL" : "ENGCLK_ON_FAIL")));
  fflush(stdout);
  munmap(p, 0x1000);
  close(fd);
  return ok ? 0 : 1;
}
