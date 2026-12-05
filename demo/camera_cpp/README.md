# Live camera demo (the program behind the demo clip)

`camera_demo` shows YOLO26s (QAT, 512 px) live from a USB camera, full screen on the monitor plugged into the
Kria KV260, with boxes, labels, scores and the frame rate. It is the program that recorded the clip in
[`../../figures/demo/`](../../figures/demo/). For general use (photos, video files, USB and IP cameras, other
models, Python), start with [`../../examples/`](../../examples/README.md): example 3 does the same live view.

The detection pipeline is not re-implemented here: `bench_cpp_g13.cpp` (our benchmark program, copied unchanged,
md5 f92b3d80) is compiled into `camera_demo.cpp`, and every frame goes through its frame function (letterbox, the
three DPU graphs, the two attention blocks on our engine, the NMS-free decode).

## Files

| File | What |
|---|---|
| `camera_demo.cpp` | camera capture, worker threads, window, optional MP4 recording; file mode for the gate below |
| `bench_cpp_g13.cpp`, `exp_lut.h` | the benchmark program and its exponent table (unchanged copies) |
| `build_demo.sh` | native build on the Kria (writes `build_demo_md5.txt`) |
| `run_demo.sh` | loads overlay B150, sets PL clock 0 to 100 MHz, starts `camera_demo` with the YOLO26s xmodels |
| `gate_demo.sh` | checks that the demo gives the same detections as the benchmark program on 20 COCO images |

## Run it

The scripts expect the work folder of the top-level README quick start: `/home/ubuntu/yolo26_amd` with
`cpp/launch.py` and `harness/run_py.sh` (from `kv260/`), the overlay in `integ/overlay/B150/` and the YOLO26s
xmodels in `xm/`. Copy this folder to `/home/ubuntu/yolo26_amd/demo/camera_cpp/`, then on the Kria:

```bash
cd /home/ubuntu/yolo26_amd
bash demo/camera_cpp/build_demo.sh                       # once
sudo bash demo/camera_cpp/run_demo.sh                    # q / Esc in the window or Ctrl+C stops
sudo bash demo/camera_cpp/run_demo.sh --seconds 45 --save demo.mp4
```

Options: `--seconds N`, `--save out.mp4`, `--threads 4`, `--conf 0.25`, `--classes person,car`,
`--cam_w 640 --cam_h 480`, `--display 0` (no window), `--fullscreen 0`.

## Measured on our board

Logitech C270 at 640 x 480 and 30 frames per second, 4 threads, conf 0.25, overlay B150, 45 s, full screen on the
Kria monitor. Host CPU: Arm Cortex-A53, 4 cores, 1.333 GHz.

| Measure | Value |
|---|---|
| Frames shown | 29.47 FPS mean, 30.00 median per second (28 to 30); the camera delivered 29.47 FPS; 0 frames dropped |
| Camera to display | median 34.1 ms (p90 37.1 ms) |
| Inference per frame | median 33.2 ms |
| Board power (K26 SOM input rail) | 7.917 W while running (idle 4.934 W, peak 10.960 W) |
| Engine | 2,700 runs, ERR 0 |

The camera limits this run: the same model processes 53.57 FPS on stored JPEG images (6 threads, example 8).

Gate on the board: on the first 20 COCO val2017 images the demo's detections are byte-identical to those of
the benchmark program (md5 10971a63 at conf 0.25, 71fe7119 at conf 0.001), and the self-test (the 0.25 file against
the 0.001 file) reports a difference, as it must. To run the gate with the benchmark binary of the examples:
`sudo env BENCH=/home/ubuntu/yolo26_amd/examples/cpp/build/yolo26_bench bash demo/camera_cpp/gate_demo.sh`.
