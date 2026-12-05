# Results

The measured numbers behind `README.md`, the model card and the figures, with their conditions. Every number comes
from a run on our KV260 board; this file covers the KV260 only.

Common conditions:

- **mAP** = COCO val2017, 5,000 images, mAP50-95 (mAP50 after the slash), pycocotools, conf 0.001, max_det 300.
  "board" = detections produced on the board and scored; "sim" = INT8 simulation of the same quantized model with
  vai_q_pytorch / nndct (not a board number).
- **FPS** = end to end on the first 500 val2017 JPEGs (JPEG decode, letterbox, INT8 input, DPU, engine, decode),
  conf 0.25, native C++ pipeline, median of 4 runs (each a new process and a new overlay load). "1 run" marks every
  single-run value.
- **FPS/W** = FPS / active board W at the best thread count. Power: INA260 `ina260_u14` on the K26 SOM input rail
  (not the carrier board). No figure rests on active minus idle.
- **Host CPU** of every number: Arm Cortex-A53, 4 cores, 1.333 GHz (K26 SOM).
- **Bitstreams:** B150 = AMD DPU B4096 (300 MHz) + our INT8 attention engine (150 MHz), the bitstream of every result
  of our models and of the zoo "on B150" values. B150G = B150 + a clock enable on the engine clock, used only
  for the FPS/W line of AMD's yolox-nano. Stock = AMD's DPU-PYNQ `design_contest_3.5` overlay.
- **Our models are LeakyReLU variants** of YOLO26 / YOLO11 (SiLU replaced by LeakyReLU 26/256, ReLU after depthwise
  convolutions, 100-epoch fine-tune, INT8): stock YOLO26s at 512 px is 45.36 FP32 in our harness, our variant
  42.09 FP32.

## 1. The four AMD metrics (our models and AMD's zoo on the same KV260)

| Metric | AMD (model, bitstream) | Ours (model, bitstream) | Ours minus AMD |
|---|---|---|---|
| Highest board mAP50-95 | 47.22 / 65.79, yolov6m, stock, 13.32 FPS (2T) | 48.56 / 65.93, YOLO26l @640 QAT, B150, 11.12 FPS (6T) | +1.34 mAP; -2.20 FPS |
| Highest end-to-end FPS | 160.69, yolox-nano 416 (AMD model), stock, 8T | 160.88, the same AMD yolox-nano on B150, 8T (161.10 on B150G, engine off) | +0.19 (B150), +0.41 (B150G), one session |
| Board mAP at 30+ FPS end to end | 37.86 at 35.33 FPS (4T), OFA-YOLO-0.5, stock | 40.05 at 53.57 FPS (6T), YOLO26s @512 QAT, B150; 53.72 FPS (6T) in another session | +2.19 mAP; +18.24 FPS (53.57) |
| Highest FPS/W | 23.62 (160.69 FPS, 6.805 W), yolox-nano, stock, 8T, one session | 23.72 (161.10 FPS, 6.792 W), yolox-nano, B150G engine clock off; B150 23.32 (160.88 FPS, 6.900 W), same session | B150G +0.10; B150 -0.30 |

Scope: the 8 COCO detectors of the AMD Vitis AI 3.0 zoo measured on this board (the other 11 COCO rows of the zoo
list were not measured; their published quantized mAP is 0.42 at most and their published multi-thread DPU-only FPS
173.64 at most). The zoo mAP of yolov6m on the board is by row identity with the file scored off the board (board
scoring of 1,500,000 rows ran out of memory). YOLO26l ran in `bench_cpp_l3` (md5 502f9b70) and the zoo
in `bench_cpp_g13` (md5 278b2747), which share one code base; the l3 binary reproduces the YOLO26s detections of
 byte for byte.

## 2. Our models on the KV260 (B150, engine in the fabric)

| Model | Board mAP50-95 / mAP50 | Sim INT8 | Board minus sim | FPS at 1 / 2 / 4 / 6 / 8 threads | Best FPS (T), W, FPS/W |
|---|---|---|---|---|---|
| YOLO26n QAT @640, concat-fixed | 34.28 / 49.81 | 34.21 (fixed) | +0.07 | 28.66 / 47.65 / 62.58 / 71.65 / 71.61 | 71.65 (6), 8.48, 8.44 |
| YOLO26s QAT @512 | 40.05 / 56.68 | 40.13 | -0.08 | 23.76 / 37.54 / 49.33 / 53.57 / 53.13; other session 23.80 / 37.60 / 50.12 / 53.72 / 51.81 | 53.57 (6), 9.63, 5.54; 53.72 (6), 9.64, 5.57 |
| YOLO26s PTQ @512 | 39.11 / 56.27 | 38.96 (float attention in the sim) | +0.15 | 23.78 / 37.57 / 48.26 / 53.44 / 51.97 | 53.44 (6), 9.60, 5.57 |
| YOLO26m QAT @512, concat-fixed | 44.62 / 62.29 | 44.62 (fixed) | 0.00 | 14.11 / 18.50 / 20.48 / 21.96 / not run | 21.96 (6), 10.27, 2.14 |
| YOLO26l QAT @640, 4 DPU graphs + 3 engine blocks, SegB2 concat-fixed | 48.56 / 65.93 | 48.58 (fixed) | -0.02 | 8.38 / 10.01 / 11.05 / 11.12 / not run | 11.12 (6), 10.30, 1.08 |
| YOLO11s QAT @512 (1 attention block) | 41.05 / 57.84 | 41.05 | 0.00 | 23.09 / 41.89 / 54.68 / 55.61 / 53.12 | 55.61 (6), 9.91, 5.61 |
| YOLO26s approximated attention QAT @512, concat-fixed, no engine | 38.82 / 55.13 | 38.82 (fixed) | 0.00 | n/a | 58.94 (4), 9.94, 5.93 |

Engine correctness in every accuracy run: the engine output of every 25th image is recomputed on the CPU with the
integer definition and compared byte for byte; 400 checks (YOLO26 n / s / m), 600 (YOLO26l), 0 differences, ERR 0
. Bring-up: DPU output of B150 bit-identical to the stock overlay, engine 56 of 56
golden cases equal. YOLO26m on the KV260 ran 6 threads with no hang (4 runs). The FPS/W of and
 is the median of per-run FPS/W; median FPS / median W from the same files gives 5.56 and 8.45.

Ultralytics' table format (latency = median of the 4 runs' mean per-frame latency at 1 thread):

| Model | size (pixels) | mAP<sup>val</sup> 50-95 (board, INT8) | Latency 1 thread (ms) | Time per frame at best (ms, 1000 / FPS) | FPS (1 / best threads) | Board W at best | FPS/W |
|---|---|---|---|---|---|---|---|
| YOLO26n | 640 | 34.28 | 34.88 | 13.96 | 28.66 / 71.65 (6T) | 8.48 | 8.44 |
| YOLO26s | 512 | 40.05 | 42.08 | 18.67 | 23.76 / 53.57 (6T) | 9.63 | 5.54 |
| YOLO26m | 512 | 44.62 | 70.89 | 45.54 | 14.11 / 21.96 (6T) | 10.27 | 2.14 |

## 3. AMD Vitis AI Model Zoo on the same KV260 (our C++ program, stock and B150)

FPS median of 4 at 1 / 2 / 4 / 6 / 8 threads. B150 detections row-identical to stock for all eight. Gates: the
C++ program reproduces AMD's decoded pixels, INT8 input, DPU tensors and detections of the Python pipeline bit for
bit for all eight, on stock and on B150 (11 of 11 PASS).

| Detector | Published mAP | Board mAP50-95 / mAP50 | Published DPU-only FPS 1 / multi thread | Our DPU-only FPS 1 / 2 threads, stock | End-to-end FPS, stock | End-to-end FPS, B150 | Best: W, FPS/W, stock vs B150 |
|---|---|---|---|---|---|---|---|
| yolox-nano 416 | 21.0 | 21.16 / 36.97 | 198.11 / 275.72 | 236.91 / 269.16 | 43.70 / 81.93 / 147.29 / 157.44 / 160.69 | 43.77 / 82.78 / 147.57 / 156.70 / 160.88 | 8T: 6.80 vs 6.90 W; 23.62 vs 23.32 |
| yolov5-nano | 26.2 | 26.25 / 44.30 | 78.12 / 137.51 | 108.27 / 137.33 | 41.48 / 78.26 / 117.70 / 120.72 / 119.31 | 41.36 / 78.11 / 117.13 / 119.97 / 119.26 | 6T: 9.22 vs 9.23 W; 13.09 vs 12.99 |
| OFA-YOLO-0.5 | 37.8 | 37.86 / 57.03 | 29.50 / 35.42 | 32.95 / 35.22 | 22.12 / 35.18 / 35.33 / 35.33 / 35.32 | 22.11 / 35.18 / 35.34 / 35.33 / 35.34 | 4T: 10.04 vs 10.11 W; 3.52 vs 3.50 |
| OFA-YOLO-0.3 | 40.1 | 40.10 / 59.86 | 22.89 / 26.37 | 25.12 / 26.18 | 18.23 / 26.43 / 26.42 / 26.43 / 26.42 | 18.23 / 26.43 / 26.42 / 26.42 / 26.42 | 2T: 10.12 vs 10.18 W; 2.61 vs 2.60 |
| OFA-YOLO | 42.1 | 42.21 / 62.27 | 17.85 / 20.07 | 19.29 / 20.13 | 15.00 / 20.14 / 20.13 / 20.13 / 20.13 | 15.00 / 20.14 / 20.13 / 20.13 / 20.13 | 2T: 10.25 vs 10.31 W; 1.97 vs 1.95 |
| yolov5-large | 45.5 | 45.59 / 65.23 | 9.31 / 9.89 | 9.70 / 9.90 | 8.47 / 9.90 / 9.90 / 9.90 / 9.90 | 8.47 / 9.90 / 9.90 / 9.90 / 9.90 | 2T: 10.45 vs 10.52 W; 0.95 vs 0.94 |
| yolov4-csp | 46.3 | 46.31 / 65.95 | 7.89 / 8.37 | 8.24 / 8.39 | 7.34 / 8.38 / 8.38 / 8.38 / 8.38 | 7.33 / 8.38 / 8.38 / 8.38 / 8.38 | 2T: 10.26 vs 10.33 W; 0.82 vs 0.81 |
| yolov6m | 47.5 | 47.22 / 65.79 | 18.07 / 20.12 | 13.06 / 13.33 (published FPS not reproduced) | 10.44 / 13.32 / 13.31 / 13.31 / 13.31 | 10.44 / 13.32 / 13.31 / 13.31 / 13.31 | 2T: 9.23 vs 9.34 W; 1.44 vs 1.43 |

FPS on B150 minus stock at any point: -0.75 to +0.59 (-0.6 % to +0.4 %); spread of 4 runs within 1.5 %.

## 4. FPS/W of AMD's yolox-nano on three bitstreams, one session

FPS (median of 4, rounds rotated) / active W (median) / FPS/W per thread count.

| Bitstream | 1T | 2T | 4T | 6T | 8T (best for all) | In-process idle W |
|---|---|---|---|---|---|---|
| AMD stock | 43.70 / 5.257 / 8.31 | 81.93 / 5.893 / 13.90 | 147.29 / 6.619 / 22.25 | 157.44 / 6.784 / 23.21 | 160.69 / 6.805 / 23.62 | 4.669 |
| B150 | 43.77 / 5.324 / 8.22 | 82.78 / 5.960 / 13.89 | 147.57 / 6.681 / 22.09 | 156.70 / 6.828 / 22.95 | 160.88 / 6.900 / 23.32 | 4.733 |
| B150G, engine clock OFF | 43.62 / 5.190 / 8.40 | 85.03 / 5.739 / 14.82 | 146.71 / 6.556 / 22.38 | 156.63 / 6.711 / 23.34 | 161.10 / 6.792 / 23.72 | 4.676 |
| B150G, engine clock ON | 43.57 / 5.355 / 8.14 | 85.23 / 5.907 / 14.43 | 146.55 / 6.718 / 21.82 | 156.61 / 6.852 / 22.86 | 160.80 / 6.866 / 23.42 | 4.753 |

One low run per bitstream at 8 threads (122.58 / 147.28 / 131.41 / 109.55 FPS) is absorbed by the median. B150G
gates: engine ON, YOLO26s full-val detections md5 cad2a50c (as B150), 400 checks equal, 10,042 runs ERR 0; engine
OFF, yolox-nano full-val detections md5 f718f143 (as B150).

## 5. Attention on the CPU against our engine (YOLO26s @512 QAT, B150, one session)

| Attention path | FPS 1 / 2 / 4 / 6 / 8 threads | Best FPS (T), W, FPS/W | Board mAP50-95 | Per block, ms (256 tokens, 4 heads) |
|---|---|---|---|---|
| Our engine in the fabric | 23.80 / 37.60 / 50.12 / 53.72 / 51.81 | 53.72 (6), 9.64 W, 5.57 | 40.05 | 0.771 wall, 0.741 hardware |
| NEON INT8, 1 thread per block | 15.01 / 28.62 / 44.03 / 44.56 / 46.46 | 46.46 (8), 9.22 W, 5.04 | 40.05, detections byte-identical to the engine | 12.54 / 12.69 |
| NEON INT8, 4 threads per block | 20.42 / 35.81 / 44.08 / 46.18 / 46.04 | 46.18 (6), 4.96 at 6T | same code | 3.82 / 3.53 |
| OpenBLAS float32 | 14.00 / 26.75 / 41.82 / 42.95 / 43.57 | 43.57 (8), 4.70 at 8T | 40.12 / 56.77 | 14.61 / 14.59 (1T), 4.47 / 4.48 (4T) |
| Scalar C++ integer (another session) | 4.58 / 8.99 / 16.16 / 17.34 / 17.66 | 17.66 (8), 2.51 to 2.53 | 40.05 | 89.57 / 88.41 |

Engine over the best CPU path, end to end: 53.72 / 46.46 = 1.16 in FPS, 5.57 / 5.04 = 1.10 in FPS/W; per block 4.6
to 5.0 times NEON on 4 threads. The CPU paths are our implementations on the Arm Cortex-A53, 4 cores, 1.333 GHz.

## 6. Other datasets (YOLO26s QAT @512, board, FPS 1 run per thread count)

| Dataset | mAP50-95 pycocotools / Ultralytics rule | mAP50 | Sim (pycocotools) | FPS 1 / 2 / 4 / 6 threads | W, FPS/W at 6T |
|---|---|---|---|---|---|
| Pascal VOC 2007 test (4,952 images), concat-fixed SegA | 64.15 / 64.74 | 83.33 / 83.63 | 64.14 | 28.47 / 41.26 / 49.05 / 53.96 | 9.64, 5.60 |
| KITTI val (1,496 images), model held back (dataset licence) | 59.39 / 60.04 | 85.12 / 85.35 | 59.46 | 28.08 / 41.46 / 49.04 / 54.43 | 9.55, 5.70 |

The VOC concat fix costs 0.11 mAP50-95 on the board on both scorers (unfixed model, measured at 1 thread: 64.26 /
64.85).

## 7. Ablations

Real (engine) vs our own approximated attention (`dpu_block_v2`, one DPU graph, no engine), YOLO26s @512, same recipe:

| Seed | Kind | Engine attention | Approximated | Difference |
|---|---|---|---|---|
| 0 | FP32 | 42.09 | 40.71 | +1.38 |
| 0 | PTQ, sim | 38.96 | 37.22 | +1.74 |
| 0 | QAT, sim | 40.13 | 38.81 | +1.32 |
| 0 | QAT, board | 40.05 at 53.57 FPS (6T), 5.54 FPS/W | 38.82 at 58.94 FPS (4T), 5.93 FPS/W | +1.23 mAP, -9 % FPS |
| 1 | FP32 | 41.85 | 40.58 | +1.27 |
| 1 | PTQ, sim | 38.41 | 37.71 | +0.70 |
| 1 | QAT, sim | 39.76 | 38.41 | +1.35 |

PTQ vs QAT:

| Model | PTQ | QAT | QAT minus PTQ | Kind |
|---|---|---|---|---|
| YOLO26s @512 | 39.11 | 40.05 | +0.94 | board |
| YOLO26s @512, seed 0 / seed 1 | 38.96 / 38.41 | 40.13 / 39.76 | +1.17 / +1.35 | sim |
| YOLO26n @640 | 33.44 | 34.19 | +0.75 | sim |
| YOLO26m @512 | 44.07 | 44.67 | +0.60 | sim |
| YOLO26l @640 | 45.67 | 48.60 | +2.93 | sim |
| YOLO11s @512 | 40.39 | 41.05 | +0.66 | sim |
| YOLO26s @512, VOC / KITTI (pycocotools) | 61.02 / 56.72 | 64.14 / 59.46 | +3.12 / +2.74 | sim |

Cost of the concat fix (it removes large requantizing concats that hung the DPU under multi-threaded load): YOLO26n
+0.02, YOLO26m -0.05, approximated YOLO26s +0.01, YOLO26l SegB2 -0.02, VOC SegA +0.04 / -0.05 (sim); VOC SegA
-0.11 on the board. The simulation resolves these costs only to 0.1 mAP.

Integer attention of the engine vs float attention, stock FP32 weights, rest FP32: YOLO26n 40.25 to 40.28, YOLO26s
47.70 to 47.66, YOLO26m 52.47 to 52.45.

## 8. Engine (KV260, B150, 150 MHz)

| Measure | Value |
|---|---|
| Per block, 256 tokens, 4 heads (512 px), engine alone | 0.7410 / 0.7410 / 0.7411 ms (111,150 to 111,159 cycles) |
| Per block, 400 tokens, 4 heads / 2 heads | 1.2383 / 0.6187 ms |
| Per block inside the pipeline, YOLO26s, 1 / 6 threads | 0.748 / 0.787 ms |
| YOLO26l @640, 3 blocks, 1 thread | 0.88 / 0.99 / 0.77 ms |
| Area in B150 | 7,844 LUT, 12,222 FF, 325 DSP, 16 RAMB36 + 4 RAMB18, 0 URAM |
| Throughput | 99.26 GOPS at 400 tokens (0.305 GOPS/DSP); 67.92 GOPS at 256 tokens (0.209 GOPS/DSP, derived) |
| Board power, engine back to back (96 % duty), minus idle of the same run | +0.27 / +0.25 W |
| Vivado estimate, engine cell | 0.354 W |
| Engine at 200 MHz | met timing out of context only; beside the DPU it did not close |

## 9. Overlays B150 and B150G (Vivado 2023.1, routed)

| Measure | B150 | B150G |
|---|---|---|
| Whole-design WNS / WHS | 0.000 / +0.009 ns | +0.003 / +0.010 ns |
| WNS engine 150 MHz / DPU 300 MHz / DPU 600 MHz | +0.148 / +0.002 / 0.000 ns | +0.249 / +0.025 / +0.003 ns |
| LUT / FF | 61,394 (52.4 %) / 114,199 | 61,717 / 115,941; BRAM, URAM, DSP unchanged |
| BRAM / URAM / DSP | 100.5 (69.8 %) / 46 (71.9 %) / 1,035 (82.9 %) | same |
| Vivado power estimate | 7.041 W on chip: DPU 3.548, PS 2.678, engine 0.354 | not reported |
| `dpu.bit` md5 | dbc608d7 | 2596b706 |

## 10. Demo and examples (YOLO26s QAT @512, B150)

| Item | Result |
|---|---|
| Live USB camera demo (C270, 640 x 480 at 30 fps, 4 threads, 45 s) | 29.47 FPS mean, 30.00 median per second, 0 dropped; camera to display 34.1 ms median (p90 37.1); inference 33.2 ms median; 7.917 W while running (idle 4.934, peak 10.960); engine 2,700 runs ERR 0 |
| Demo gate (20 COCO images) | detections byte-identical to the benchmark program at conf 0.25 and 0.001 |
| Examples 1 to 6 (images, video, USB camera, HTTP MJPEG stream, options, Python and C++) | C++ detections byte-identical to the benchmark program for all six models; Python 110 of 110 rows at conf 0.25, 3,138 of 3,193 at 0.001 (the other 55 rows are ties at the 300-box cut); video 199 / 199 frames (C++ 42.09 FPS, Python 30.90); C270 C++ 29.59 FPS, Python 29.31; MJPEG stream C++ 31.21, Python 24.39; RTSP not tested |
| Example 8 rerun of the benchmark | 23.82 / 37.78 / 50.41 / 53.37 / 53.87 FPS at 1 / 2 / 4 / 6 / 8 threads (median of 4), best FPS/W 5.49 at 8 threads (9.82 W); mAP50-95 40.05, detections md5 cad2a50c (as the accuracy run) |

## 11. Known limits

1. YOLO26m and YOLO26l were not run at 8 threads on the KV260. YOLO26l has no board run at 512 px
   (its last graph failed to export).
2. Power is the K26 SOM input rail; carrier loads (USB camera, fan) are not in the watts.
3. Idle power moves with the method: 180 s shell sampling 4.80 to 4.93 W, 2 s in-process 4.65 to 4.77 W on the same
   overlays.
4. FPS/W differences between bitstreams are 0.10 to 0.30 FPS/W at 8 threads, measured in one session with the four
   bitstreams rotated over 4 rounds.
5. AMD's own `test_performance_*` programs could not run on this board image; AMD's published yolov6m FPS was
   not reproduced.
6. 11 of the 19 COCO detectors of the zoo list were not measured.
7. The seed spread rests on one extra seed (YOLO26s, both attention kinds).
8. Why the last 8 % to the DPU-only rate is lost end to end was not measured (YOLO26s PTQ: 53.44 of 58.37 FPS).
9. RTSP input was tested with a second computer serving the stream (C++ 31.05 FPS, Python 25.80 FPS); no commercial IP camera was tested.
