# YOLO26 on the AMD Kria KV260: an INT8 attention engine beside AMD's DPU, with quantization-aware models

![YOLO26 on the Kria KV260: board, headline numbers and a frame of the live camera demo](figures/hero/hero_banner.png)

YOLO26 needs softmax attention, which the AMD DPUCZDX8G of Vitis AI 3.5 does not run: on a Kria KV260 the Softmax
and the activation-by-activation MatMul of the attention blocks fall back to the Arm CPU. This repository adds two
things that keep that attention and run the whole detector in real time on the KV260:

1. **An INT8 attention engine in the programmable logic, in the same bitstream as an unmodified AMD DPU B4096**
   (overlay B150). The DPU runs every convolution; the engine computes Q·Kᵀ, an integer softmax and A·V for each
   attention block (0.741 ms per block at the 512 px shape, 150 MHz); the Arm Cortex-A53 (4 cores, 1.333 GHz) runs
   JPEG decode, letterbox and the NMS-free YOLO26 decode in one native C++ program.
2. **Quantization-aware INT8 models** for the DPU and the engine: YOLO26 n / s / m / l and YOLO11s on COCO, and a
   YOLO26s trained on Pascal VOC. SiLU is replaced by LeakyReLU 26/256 (ReLU after depthwise convolutions) so every
   convolution maps to the DPU, then each model is fine-tuned for 100 epochs and trained with quantization-aware
   training (QAT).

Everything below was measured on our KV260 board. The measurement conditions of every number and the full tables are in
[`RESULTS.md`](RESULTS.md).

## Live demo

[![Frame of the live camera demo: YOLO26s on the KV260, two potted plants detected](figures/demo/frame_t20.jpg)](figures/demo/yolo26s_kv260_live.mp4)

YOLO26s (QAT, 512 px) live from a Logitech C270 USB camera (640 x 480, 30 fps) on the Kria's own monitor, 4 worker
threads: 29.47 FPS mean (the camera delivered 29.47 FPS), 0 frames dropped, 34.1 ms median from camera frame to
display, 7.917 W board power while running. Click the frame for the 45 s clip
([`figures/demo/yolo26s_kv260_live.mp4`](figures/demo/yolo26s_kv260_live.mp4), 1.06 MB). Program:
[`demo/camera_cpp/`](demo/camera_cpp/README.md).

## Quick start on a KV260

The examples in [`examples/`](examples/README.md) were tested one by one on our board. The board
setup below repeats what our board has; it has **not yet been repeated on a freshly flashed board**.

1. Board image: Ubuntu 22.04 for Kria with Kria-PYNQ (PYNQ 3.0.1) and DPU-PYNQ built from branch
   `design_contest_3.5` (AMD's overlay in `/home/ubuntu/DPU-PYNQ/build/lib/pynq_dpu/`).
2. Work folder and files:

   ```bash
   mkdir -p /home/ubuntu/yolo26_amd/{cpp,harness,integ/overlay/B150,xm,coco}
   cp -r examples demo /home/ubuntu/yolo26_amd/
   cp kv260/cpp/launch.py /home/ubuntu/yolo26_amd/cpp/          # used by demo/ and kv260/ scripts
   cp kv260/harness/run_py.sh /home/ubuntu/yolo26_amd/harness/
   ```

3. From the Release `<RELEASE_TAG>`: `overlay_kv260_B150/{dpu.bit,dpu.hwh,dpu.xclbin}` to `integ/overlay/B150/`, and
   the `.xmodel` files of every folder in `xmodels_kv260_b4096/` to `xm/` (one flat folder; the names match
   `examples/common/models.txt`). Check them with `sha256sum -c SHA256SUMS`.
4. For the image example and the benchmark: COCO val2017 images in `coco/val2017/` and
   `coco/annotations/instances_val2017.json` (from https://cocodataset.org).
5. Build once and run:

   ```bash
   cd /home/ubuntu/yolo26_amd/examples
   bash cpp/build.sh                                            # 4 min 21 s on our board
   sudo bash cpp/detect.sh --source /home/ubuntu/yolo26_amd/coco/val2017/000000000139.jpg   # boxes + detections.json in yolo26_out/
   sudo bash cpp/detect.sh --source /dev/video0                 # USB camera, window on the Kria's monitor
   sudo bash cpp/detect.sh --source street.mp4 --model yolo26n  # video file, another model
   sudo bash 08_benchmark/benchmark.sh all                      # our FPS and mAP measurement (example 8)
   ```

Every run loads the B150 overlay, sets PL clock 0 to 100 MHz and checks the engine against the reference integer
model on the first frame. PYNQ leaves PL clock 0 at 66.67 MHz after loading this overlay family; the launcher sets the
design value of 100 MHz (DPU 300 MHz, engine 150 MHz). Without it the DPU runs at 200 MHz.

Examples: [1 images](examples/01_images/README.md), [2 video file](examples/02_video/README.md),
[3 USB webcam](examples/03_webcam/README.md), [4 IP camera](examples/04_ip_camera/README.md),
[5 options](examples/05_options/README.md), [6 Python and C++](examples/06_python_and_cpp/README.md),
[7 train on your own data](examples/07_train_your_own/README.md), [8 benchmark](examples/08_benchmark/README.md).

## Against AMD's Vitis AI Model Zoo on the same KV260: the four metrics

AMD side: the eight COCO detectors of the AMD Vitis AI 3.0 Model Zoo that we measured on our board (list below),
on AMD's stock DPU-PYNQ overlay. Our side: our models on B150, and AMD's yolox-nano on our two bitstreams. Same
board, same C++ code base, board mAP50-95 on COCO val2017 (5,000 images), end-to-end FPS on 500 real JPEG images,
median of 4 runs, power on the K26 SOM input rail.

| Metric | AMD (model, bitstream) | Ours (model, bitstream) | Ours minus AMD |
|---|---|---|---|
| Highest board mAP50-95 | 47.22 at 13.32 FPS, yolov6m, stock | **48.56** at 11.12 FPS, YOLO26l @640 QAT, B150 | +1.34 mAP, -2.20 FPS |
| Board mAP50-95 at 30+ FPS end to end | 37.86 at 35.33 FPS, OFA-YOLO-0.5, stock | **40.05** at 53.57 FPS, YOLO26s @512 QAT, B150 | +2.19 mAP, +18.24 FPS |
| Highest end-to-end FPS | 160.69, yolox-nano, stock | **160.88**, AMD's yolox-nano on B150 (161.10 on B150G, engine clock off) | +0.19 (B150), +0.41 (B150G), one session, 8 threads |
| Highest FPS/W | 23.62, yolox-nano, stock (one session, 8 threads) | **23.72** B150G engine clock off; **23.32** B150 (same session) | B150G +0.10; B150 -0.30 |

- The last two rows are AMD's own yolox-nano model run on our bitstreams (its detections are row-identical on stock,
  B150 and B150G). Our fastest YOLO26 is YOLO26n: 34.28 mAP at 71.65 FPS, 8.44 FPS/W; AMD's
  yolov5-nano gives 26.25 at 120.72 FPS and yolox-nano 21.16 at 160.69 FPS.
- **B150G** (overlay with a clock enable on the engine clock) is used **only** for the FPS/W row; every other
  number in this repository is measured on B150. Both values are always given next to AMD's stock value:
  [`docs/B150G.md`](docs/B150G.md).
- YOLO26s reaches real time from 2 worker threads (23.76 FPS at 1 thread, 37.54 at 2).
- yolov6m (47.22), yolov4-csp (46.31) and yolov5-large (45.59) have a higher board mAP than our YOLO26m (44.62) and
  run at 13.32, 8.38 and 9.90 FPS against its 21.96 FPS.
- Scope: the 8 zoo COCO detectors measured here. The other 11 COCO rows of the zoo list were not measured; their
  published quantized mAP is 0.42 at most.

![Board mAP against end-to-end FPS, and the four AMD metrics](figures/amd_scoreboard/fig_headline_amd.png)

### AMD's zoo detectors on our board, stock overlay and B150

| Detector | Published mAP | Board mAP50-95 / mAP50 | Best end-to-end FPS, stock (threads) | Best end-to-end FPS, B150 | FPS/W at best, stock / B150 |
|---|---|---|---|---|---|
| yolox-nano 416 | 21.0 | 21.16 / 36.97 | 160.69 (8) | 160.88 (8) | 23.62 / 23.32 |
| yolov5-nano | 26.2 | 26.25 / 44.30 | 120.72 (6) | 119.97 (6) | 13.09 / 12.99 |
| OFA-YOLO-0.5 | 37.8 | 37.86 / 57.03 | 35.33 (4) | 35.34 (4) | 3.52 / 3.50 |
| OFA-YOLO-0.3 | 40.1 | 40.10 / 59.86 | 26.43 (2) | 26.43 (2) | 2.61 / 2.60 |
| OFA-YOLO | 42.1 | 42.21 / 62.27 | 20.14 (2) | 20.14 (2) | 1.97 / 1.95 |
| yolov5-large | 45.5 | 45.59 / 65.23 | 9.90 (2) | 9.90 (2) | 0.95 / 0.94 |
| yolov4-csp | 46.3 | 46.31 / 65.95 | 8.38 (2) | 8.38 (2) | 0.82 / 0.81 |
| yolov6m | 47.5 | 47.22 / 65.79 | 13.32 (2) | 13.32 (2) | 1.44 / 1.43 |

Our C++ program reproduces the decoded pixels, INT8 input, DPU
tensors and detections of AMD's Python pipeline bit for bit for all eight, on stock and on B150.
Stock FPS of yolox-nano, yolov5-nano, yolov5-large, yolov4-csp and yolov6m come from one session; all B150
values and the stock OFA-YOLO values from a second session. AMD's published yolov6m speed was not reproduced (13.33 FPS DPU-only at 2 threads against 20.12 published).

## Released models (KV260, overlay B150, board measurements)

COCO val2017, 5,000 images, pycocotools, conf 0.001, max_det 300. FPS: end to end on the first 500 val2017 JPEGs
(JPEG decode, letterbox, INT8 input, DPU, engine, decode), conf 0.25, native C++, best thread count, median of 4
runs unless marked "1 run". Power: INA260 on the K26 SOM input rail.

| Model (Release folder) | Input | Board mAP50-95 / mAP50 | Best FPS (threads) | W | FPS/W |
|---|---|---|---|---|---|
| YOLO26n QAT, concat-fixed (`yolo26n_qat_640_concatfix`) | 640 | 34.28 / 49.81 | 71.65 (6) | 8.48 | 8.44 |
| **YOLO26s QAT** (`yolo26s_qat_512`, main model) | 512 | **40.05** / 56.68 | **53.57** (6); 53.72 (6) in another session | 9.63 | 5.54 |
| YOLO26m QAT, concat-fixed (`yolo26m_qat_512_concatfix`) | 512 | 44.62 / 62.29 | 21.96 (6) | 10.27 | 2.14 |
| YOLO26l QAT, concat-fixed (`yolo26l_qat_640_concatfix`; 4 DPU graphs, 3 engine blocks) | 640 | 48.56 / 65.93 | 11.12 (6) | 10.30 | 1.08 |
| YOLO11s QAT (`yolo11s_qat_512`; 1 engine block) | 512 | 41.05 / 57.84 | 55.61 (6) | 9.91 | 5.61 |
| YOLO26s PTQ (`yolo26s_ptq_512`) | 512 | 39.11 / 56.27 | 53.44 (6) | 9.60 | 5.57 |
| YOLO26s with our approximated attention, no engine (`yolo26s_approxattn_qat_512_concatfix`, ablation) | 512 | 38.82 / 55.13 | 58.94 (4) | 9.94 | 5.93 |
| YOLO26s QAT, Pascal VOC (`yolo26s_voc_qat_512`) | 512 | VOC07 test 64.15 / 83.33 | 53.96 (6), 1 run | 9.64 | 5.60 |

Board minus INT8 simulation of the same model: YOLO26n +0.07, YOLO26s QAT -0.08, YOLO26m 0.00, YOLO26l -0.02,
YOLO11s 0.00, approximated YOLO26s 0.00, VOC +0.01 (pycocotools). A YOLO26s trained on KITTI was measured (KITTI val 59.39, 54.43 FPS, 1 run) and is held back
pending a decision on the KITTI dataset licence. Model card, files and checksums: `release_assets/README.md` of the
Release and [`models/README.md`](models/README.md).

## Attention on the CPU against the engine

The Ultralytics integration page for AMD documents YOLO26 on the KV260 with the attention on the CPU. Same C++
program, board and session,
YOLO26s @512 QAT: our engine gives 53.72 FPS and 5.57 FPS/W; the best CPU path we wrote (NEON INT8 on the Arm
Cortex-A53, 4 cores, 1.333 GHz) gives 46.46 FPS and 5.04 FPS/W, a ratio of 1.16 in FPS and 1.10 in FPS/W. Per
attention block: 0.771 ms on the engine against 3.53 to 3.82 ms for NEON on 4 threads (4.6 to 5.0 times). The NEON path gives detections byte-identical to the engine.

![End-to-end FPS of YOLO26s against threads, engine and four CPU attention paths](figures/results/fig_abl_engine_vs_cpu.png)

## More figures

All figures, PDF and PNG, with a description of each: [`figures/README.md`](figures/README.md). Among them: board
power against threads ([`fig_power`](figures/amd_scoreboard/fig_power.png)), time per frame by stage
([`fig_time_per_frame`](figures/results/fig_time_per_frame.png)), attention on the engine against our approximated
attention ([`fig_abl_real_vs_approx`](figures/results/fig_abl_real_vs_approx.png)), PTQ against QAT
([`fig_abl_ptq_vs_qat`](figures/results/fig_abl_ptq_vs_qat.png)), detections on COCO images
([`fig_examples`](figures/results/fig_examples.png)), and the block diagrams of the overlay, the model split and the
engine datapath ([`figures/diagrams/`](figures/diagrams/)).

## How to reproduce

| What | How |
|---|---|
| FPS and mAP of a model on your KV260 | [`examples/08_benchmark/benchmark.sh`](examples/08_benchmark/README.md): `sudo bash 08_benchmark/benchmark.sh all` (YOLO26s; `MODEL=yolo26n` etc. for the others). Our rerun: 23.82 / 37.78 / 50.41 / 53.37 / 53.87 FPS at 1 / 2 / 4 / 6 / 8 threads, mAP50-95 40.05, detections md5 cad2a50c, byte-identical to the published run |
| The runs behind the tables | `kv260/sessions_2026-11-26/` (YOLO26n / s / m, YOLO11s, approximated attention, engine power) and `kv260/sessions_2026-11-26_27/` (zoo on stock and B150, YOLO26m sweep, engine against CPU attention, YOLO26l, B150G FPS/W); the zoo runs need AMD's KV260 xmodels of the Vitis AI 3.0 Model Zoo, which are not redistributed here |
| The models | [`examples/07_train_your_own/`](examples/07_train_your_own/README.md) (step by step, VOC as the example) and [`ultralytics_derived/`](ultralytics_derived/README.md) (fine-tune, QAT, export, compile; YOLO26l with `train_qat_l3.py`), then the concat check of [`tools/concat_fix/`](tools/concat_fix/README.md) |
| The overlay | [`boards/kv260_som/`](boards/kv260_som/README.md): B150 (`scripts/build.sh`) and B150G (`scripts/build_B150G.sh`), Vivado + Vitis 2023.1 |
| The engine | [`hw/attention_int8/`](hw/attention_int8/README.md): RTL, self-checking testbench, integer golden model, test vectors |

## Versions

| Item | Version |
|---|---|
| Board | AMD Kria KV260 Vision AI Starter Kit (K26 SOM), revision `<KV260_REV>` |
| Host CPU | Arm Cortex-A53, 4 cores, 1.333 GHz |
| Board OS | Ubuntu 22.04, kernel 5.15.0-1027-xilinx-zynqmp, PYNQ 3.0.1, pynq-dpu 3.5.0 |
| Runtime | VART / XIR 3.5.0, XRT 2.13.479, OpenCV 4.5.4 (C++), libjpeg-turbo 2.1.2, g++ 11.4.0 |
| DPU | DPUCZDX8G B4096, 300 / 600 MHz, fingerprint 0x101000056010407 (stock KV260 configuration) |
| Engine | `y26_attn`, INT8, 150 MHz, control at 0xB000_0000 (HPM1_FPD), data on S_AXI_HP2_FPD |
| Overlays | B150 = DPU + engine (every result); B150G = B150 + engine clock enable (FPS/W line only) |
| Bitstream flow | DPU-PYNQ branch `design_contest_3.5`, Vivado + Vitis 2023.1 `v++ -l`, part `xck26-sfvc784-2LV-c` |
| Quantizer, compiler | Vitis AI 3.5 (`xilinx/vitis-ai-pytorch-cpu:ubuntu2004-3.5.0.306`: torch 1.13.1, vai_q_pytorch / nndct 3.5.0, vai_c_xir) |
| QAT | torch 2.0.1 + CUDA 11.8 with pytorch_nndct built from Vitis-AI v3.5 |
| Training | `ultralytics` 8.4.0, torch 2.6.0 + CUDA 12.4 |
| Resources, B150 (routed, whole design) | 61,394 LUT (52.4 %), 114,199 FF, 100.5 BRAM, 46 URAM, 1,035 DSP (82.9 %); engine 7,844 LUT, 12,222 FF, 325 DSP, 16 RAMB36 + 4 RAMB18 |
| Timing, B150 | WNS 0.000 ns, WHS +0.009 ns (DPU 600 MHz clock limits); engine clock +0.148 ns |

## Repository layout

| Path | Licence | What |
|---|---|---|
| `examples/` | Apache-2.0, except `common/python_lib/`, `python/` and `07_train_your_own/y26_ds_build.py` (AGPL-3.0) | ready-to-run examples 1 to 8 (C++ and Python), the benchmark, the board tests they passed |
| `demo/camera_cpp/` | Apache-2.0 | the live camera demo program |
| `figures/` | Apache-2.0 (COCO images keep their own licences) | figures (PDF, PNG), the demo clip |
| `hw/attention_int8/` | Apache-2.0 | engine RTL, self-checking testbench, synthesis script, integer golden model, test vectors, `SPEC.md` |
| `boards/kv260_som/` | Apache-2.0 | KV260 build (DPU-PYNQ / Vitis v++ flow with the engine as a platform IP), build records of B150 and B150G |
| `kv260/` | Apache-2.0 | on-board code: benchmark program `bench_cpp_s26.cpp`, overlay loader `launch.py`, engine bring-up, B150G clock tool, the session scripts of the published runs |
| `tools/concat_fix/` | Apache-2.0 | xmodel checker and fixer for the requantizing concats that hang the DPU (`docs/CONCAT_FIX.md`) |
| `docs/` | Apache-2.0 | `COEXISTENCE.md` (DPU + custom PL IP recipe), `CONCAT_FIX.md`, `B150G.md` |
| `models/` | Apache-2.0 (text) | list of the released xmodels with checksums |
| `ultralytics_derived/` | **AGPL-3.0** | everything that imports or ports Ultralytics code: training, QAT, export and compile, accuracy harness, Python reference pipelines |

Prebuilt binaries (overlays, xmodels, weights) are in the GitHub Release `<RELEASE_TAG>`, not in git. The xmodels and
weights are derived from Ultralytics YOLO26 / YOLO11 weights and are released under AGPL-3.0 (model card in the
Release).

## Validated and not validated

Validated on our KV260 board:

- Detection with YOLO26 n / s / m / l, YOLO11s and the VOC model, single stream, overlay B150; full COCO val2017
  accuracy for every COCO model; board mAP within 0.08 of the INT8 simulation for the QAT models (YOLO26s PTQ: +0.15,
  its simulation used float attention).
- Engine output equal to its integer definition inside every accuracy run (400 checks for YOLO26 n / s / m, 600 for
  YOLO26l), ERR register 0.
- DPU output of the combined overlay bit-identical to the stock DPU-PYNQ overlay; AMD's eight zoo detectors give
  row-identical detections on stock and B150.
- Examples 1 to 8 (images, video file, USB camera, HTTP MJPEG stream, options, Python and C++, benchmark), each
  against the detections of the benchmark program.

Not validated, or validated with limits:

- **RTSP input was tested with a second computer as the camera** (MediaMTX, H.264 640 x 480 at 30 fps, see
  `examples/04_ip_camera/README.md`): C++ 31.05 FPS, Python 25.80 FPS. No commercial IP camera was tested.
- **Single runs are labelled "1 run":** the VOC and KITTI FPS. YOLO26s QAT has two medians of 4 from two sessions
  (53.57 and 53.72 FPS at 6 threads); the "highest FPS" row pairs two sessions (the one-session values are given).
- YOLO26m and YOLO26l were not run at 8 threads on the KV260 (use at most 6). YOLO26l at 512 px is not released (its
  last DPU graph failed to export).
- Only the KV260 with DPU B4096; detection only, batch 1, single stream. Segment, pose, OBB and classification
  tasks were not tried.
- The engine at 200 MHz beside the DPU did not meet timing; 150 MHz is the release.
- Power is the K26 SOM input rail; loads on the carrier board (USB camera, fan) are not in the watts. Idle power
  read 4.65 to 4.93 W depending on the method, so no figure here rests on active minus idle.
- AMD's own `test_performance_*` programs did not run on this board image.
- The live camera rate is the camera's limit (30 fps), not the pipeline's.
- The Python examples run YOLO26 n / s / m and the VOC model; YOLO26l and YOLO11s run in C++ only.
- These are fine-tuned LeakyReLU variants, not the stock Ultralytics weights: stock YOLO26s at 512 px scores 45.36
  FP32 in our harness, our variant 42.09 FP32 before quantization.
- The board setup of the quick start has not been repeated on a freshly flashed board.

## Licence

Apache-2.0 for everything outside `ultralytics_derived/`, `examples/common/python_lib/`, `examples/python/` and
`examples/07_train_your_own/y26_ds_build.py` (see `LICENSE` and `NOTICE`); those import Ultralytics or our
Ultralytics-derived pipeline and are AGPL-3.0 (`ultralytics_derived/LICENSE`). The released xmodels and weights are
derived from Ultralytics weights and are AGPL-3.0. The overlays contain the AMD DPUCZDX8G IP, used under AMD's
terms.

## Contact

joseilton.deoliveirafilho@ku.ac.ae, Khalifa University
