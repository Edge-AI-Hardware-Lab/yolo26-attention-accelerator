# On-board code (KV260, Ubuntu 22.04 + PYNQ 3.0.1 + DPU-PYNQ 3.5)

All scripts assume the work folder `/home/ubuntu/yolo26_amd` (see the quick start in the top README) and run as root
inside the PYNQ venv through `harness/run_py.sh`.

| File | What |
|---|---|
| `cpp/bench_cpp_s26.cpp`, `cpp/exp_lut.h`, `cpp/build_s26.sh` | the native C++ pipeline of the published results: `--family y26` (YOLO26 split model: SegA, engine block 1, SegB, engine block 2, SegC, NMS-free decode), `--family y11` (YOLO11 with one C2PSA block on the engine, DFL decode + NMS), `--family y26f` (single DPU graph), `--family yolov5` (AMD Model Zoo yolov5 / OFA-YOLO); modes `fps`, `map`, `gate`, `eng`; `--attn cpu` runs the attention on the A53 with the same integer definition; `--verify_every N` re-checks the engine against the integer definition inside a run |
| `cpp/launch.py` | loads an overlay with PYNQ, sets PL clock 0 (100 MHz), then execs the C++ program |
| `harness/run_py.sh` | runs a Python script as root in the PYNQ venv with the XRT environment |
| `integ/integ_bringup.py`, `integ/run_integ.sh` | bring-up of a new overlay: DPU against the stock overlay on fixed inputs, engine golden cases, concurrent DPU + engine stress, restore of the stock overlay |
| `sessions_2026-11-26/` | the exact scripts of the published board runs of YOLO26n / s / m, YOLO11s, approximated attention and engine power (paths as they were on the board, `kria_session/s26/` = this folder) |
| `sessions_2026-11-26_27/` | the scripts of the board runs behind the AMD scoreboard, as run (paths as they were on the board, `kria_session/<name>/` = these folders): `g13/` (AMD zoo on the stock overlay, YOLO26m sweep, engine against CPU attention; program `examples/common/bench_cpp_g13.cpp`), `b2/` (AMD zoo on B150), `b1l/` (YOLO26l; program `examples/common/bench_cpp_l3.cpp`), `b150g/` (yolox-nano FPS/W on stock, B150 and B150G). The zoo runs need AMD's KV260 xmodels of the Vitis AI 3.0 Model Zoo (not redistributed) in `zoo/` |
| `b150g/engclk.c`, `b150g/with_engclk.sh` | engine clock switch of overlay B150G (`docs/B150G.md`); refuses on any other bitstream |

The examples (`examples/`) and the demo (`demo/`) use `bench_cpp_g13.cpp` and `bench_cpp_l3.cpp`, the newer versions
of `bench_cpp_s26.cpp` (same detections for the YOLO26 models; they add the zoo families, the CPU attention paths
and YOLO26l).

Engine golden vectors for `integ_bringup.py`: `hw/attention_int8/golden/vectors_kw` and `vectors_n256`.
Python reference pipelines used by the gates (`gate` mode) are in `ultralytics_derived/board_gates/`.
