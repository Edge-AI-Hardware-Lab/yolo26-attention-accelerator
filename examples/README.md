# YOLO26 on the AMD Kria KV260: examples

Ready-to-run object detection on the Kria KV260 Vision AI Starter Kit. The convolutions run on AMD's DPU and the
attention layers of YOLO26 run on our INT8 attention engine, both in the FPGA, so the model keeps its real attention
and runs in real time.

| # | Example | What you get |
|---|---|---|
| 1 | [Images](01_images/README.md) | one photo or a folder in, the same photos with boxes plus a `detections.json` out |
| 2 | [Video file](02_video/README.md) | an MP4 in, the same MP4 with boxes out |
| 3 | [USB webcam](03_webcam/README.md) | live detection from a USB camera on the monitor plugged into the Kria |
| 4 | [IP / RTSP camera](04_ip_camera/README.md) | live detection from a network camera |
| 5 | [Options](05_options/README.md) | choose the model, the confidence, the classes, the threads |
| 6 | [Python and C++](06_python_and_cpp/README.md) | the same examples in Python (PYNQ) and in C++ |
| 7 | [Train on your own data](07_train_your_own/README.md) | fine-tune, quantize, compile and run your own detector (shown with Pascal VOC) |
| 8 | [Benchmark](08_benchmark/README.md) | reproduce our FPS and mAP numbers on your board |

## What you need

- A Kria KV260 with the Ubuntu 22.04 + PYNQ 3.0.1 + DPU-PYNQ image (the setup described in the top-level README of
  this repository), reachable over SSH. Examples 3 and 4 also need a monitor (HDMI or DisplayPort) on the Kria to see
  the live window, a USB camera for example 3 and a network camera for example 4.
- This `examples/` folder copied to the Kria, for example to `/home/ubuntu/yolo26_amd/examples/`.
- The FPGA overlay (`dpu.bit`, `dpu.hwh`, `dpu.xclbin`: AMD's DPU B4096 plus our attention engine) and the compiled
  models (`.xmodel` files) from the release. By default the examples look for them in
  `/home/ubuntu/yolo26_amd/integ/overlay/B150/` and `/home/ubuntu/yolo26_amd/xm/`; if yours are elsewhere, change
  the paths at the top of [`common/kv260_env.sh`](common/kv260_env.sh).

## Quick start

On the Kria:

```bash
cd /home/ubuntu/yolo26_amd/examples
bash cpp/build.sh                                          # once, 4 min 21 s on our board
sudo bash cpp/detect.sh --source /home/ubuntu/yolo26_amd/coco/val2017/000000000139.jpg
ls yolo26_out/                                              # 000000000139.jpg (with boxes) and detections.json
```

Every command first loads the overlay into the FPGA, sets its clock, loads the
model and checks the attention engine against a reference model on the first frame (the line
`ENGINE_CHECK ... output equal to the reference model: yes`). After that, frames go as fast as the board allows.

Checked on our board: this command wrote the annotated photo and a `detections.json` with 16 objects.
The board tests of every example are at the end of each example's README.

When you are done with the examples, put AMD's original overlay back (optional; nothing else needs ours):

```bash
sudo bash common/restore_stock_overlay.sh
```

## Models

`--model` picks one line of [`common/models.txt`](common/models.txt). Numbers measured on our KV260 (COCO val2017,
5,000 images, mAP50-95; end-to-end FPS on real JPEG images: JPEG decode, pre-processing, DPU, engine and box decode,
no drawing; best thread count):

| `--model` | Input | mAP50-95 | FPS | Notes |
|---|---|---|---|---|
| `yolo26n` | 640 | 34.28 | 71.65 (6 threads) | highest FPS |
| `yolo26s` (default) | 512 | 40.05 | 53.57 (6 threads) | live USB camera: 29 FPS median, limited by the camera's 30 FPS |
| `yolo26m` | 512 | 44.62 | 21.96 (6 threads) | use at most 6 threads |
| `yolo26l` | 640 | 48.56 | 11.12 (6 threads) | highest mAP; C++ only; use at most 6 threads |
| `yolo11s` | 512 | 41.05 | 55.61 (6 threads) | YOLO11 with its attention block on the engine; C++ only |
| `yolo26s-voc` | 512 | 64.15 (Pascal VOC 2007 test) | 53.96 (6 threads) | 20 VOC classes, the model built in example 7 |

## Folder layout

| Path | What |
|---|---|
| `cpp/` | `yolo26_detect.cpp` (examples 1 to 5), `build.sh`, `detect.sh` |
| `python/` | `yolo26_detect.py` (examples 1 to 5 in Python / PYNQ), `detect.sh` |
| `common/` | `models.txt`, class-name files, `kv260_env.sh` (paths), `launch.py` (loads the overlay and sets the clock), the detection pipeline sources (`bench_cpp_l3.cpp`, `bench_cpp_g13.cpp`, `python_lib/`: unchanged copies of the programs our published board numbers were measured with) |
| `01_images/` ... `08_benchmark/` | one README per example (plus the stream test script and the benchmark scripts) |
| `tests/` | the board tests these examples passed (`gate_examples.sh`, `compare_dets.py`) |

## Good to know

- Run the detectors with `sudo`: the DPU, the engine and the FPGA clock need root.
- Only one detector at a time can use the FPGA. Stop one (`q` in the window or `Ctrl+C`) before starting the next.
- Every program prints a `SUMMARY` line at the end (frames, FPS, time per frame) and `ENGINE_END ... ERR 0x0`
  (the engine reported no error).
- The C++ version runs the detection code of our benchmark program unchanged, and the Python version runs our measured
  Python pipeline; the board comparison of their boxes is in [`06_python_and_cpp`](06_python_and_cpp/README.md).
- Licences: as in the rest of the repository (LICENSE and NOTICE). The models are derived from Ultralytics YOLO26 /
  YOLO11 and are AGPL-3.0; so are the Python pipeline files in `common/python_lib/` that come from the repository's
  `ultralytics_derived/` folder.
