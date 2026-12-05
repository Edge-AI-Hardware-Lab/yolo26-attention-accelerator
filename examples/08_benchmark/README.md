# Example 8: reproduce our FPS and mAP on your KV260

[`benchmark.sh`](benchmark.sh) measures YOLO26s on your board the way we measured it for the published numbers: the
same program (`common/bench_cpp_g13.cpp`, unchanged, built by `cpp/build.sh` as `cpp/build/yolo26_bench`; our
published run 1 below used exactly this source, run 2 and the accuracy run used its earlier versions, which give
byte-identical detections), the same model files, the same overlay and clock, the same images and settings.

## What you need

- The examples built: `bash cpp/build.sh`.
- COCO val2017 on the Kria: `/home/ubuntu/yolo26_amd/coco/val2017/` (5,000 JPEGs) and
  `/home/ubuntu/yolo26_amd/coco/annotations/instances_val2017.json` (from https://cocodataset.org; set `COCO=...`
  if yours is elsewhere).
- Free disk for the results: the accuracy run writes one detections file of all boxes (gzipped at the end).
- Nothing else using the DPU while it runs; leave the board alone (no desktop session doing work) for clean timing.

## Run it

```bash
cd /home/ubuntu/yolo26_amd/examples
sudo bash 08_benchmark/benchmark.sh fps      # speed, 6 min 19 s on our board
sudo bash 08_benchmark/benchmark.sh map      # accuracy, 12 min (3 min detection + 9 min pycocotools scoring)
sudo bash 08_benchmark/benchmark.sh all      # both
```

**Speed** (`fps`): 500 val2017 images, read into memory first, then JPEG decode, letterbox, DPU, attention engine
and box decode for every image, with 1, 2, 4, 6 and 8 worker threads; 4 rounds, each a new process with a fresh
overlay load; the median of the 4 rounds per thread count. Board power comes from the KV260's own INA260 sensor.

**Accuracy** (`map`): all 5,000 val2017 images at 4 threads, confidence 0.001, at most 300 boxes per image; on every
25th image the attention engine's output is recomputed on the CPU with the reference integer model and must be equal
byte for byte (`VERIFY ... BIT_EXACT`). Then pycocotools scores the boxes on the board.

## What you should get

`summary.txt` in `08_benchmark/results_<date>_yolo26s/` puts your numbers next to ours:

| Threads | 1 | 2 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| Our FPS (published, run 1) | 23.80 | 37.60 | 50.12 | 53.72 | 51.81 |
| Our FPS (published, run 2) | 23.76 | 37.54 | 49.33 | 53.57 | 53.13 |

Accuracy: mAP50-95 **40.05**, mAP50 56.68. The detections file is deterministic: on our board every rerun gave the
same file, md5 `cad2a50c04ba8b9136011871e76773d5`, and `summary.txt` tells you whether yours is the same.

FPS moves between runs (our two published runs differ by 0.04 to 1.32 FPS depending on the thread count); a board that
is much slower usually has the PL clock at the PYNQ default (66.67 MHz instead of 100 MHz: check the line
`PL_CLOCK ... -> 99.999 MHz` in the logs) or another program on the CPU.

## Options

```bash
sudo env MODEL=yolo26n bash 08_benchmark/benchmark.sh fps     # another model of models.txt (y26 or y11 family)
sudo env ROUNDS=2 THREADS=4,6 bash 08_benchmark/benchmark.sh fps
sudo env COCO=/data/coco bash 08_benchmark/benchmark.sh map
```

Reference values in `summary.txt` exist only for `yolo26s`; the others are in the [top README](../README.md#models).

## Checked on our board

`sudo bash 08_benchmark/benchmark.sh all` on our KV260 (overlay B150, PL clock 99.999 MHz; the program
`cpp/build/yolo26_bench` built by `cpp/build.sh` has md5 278b2747, the same binary as our published run 1). Summary of that run:
[`reference_run_20261129/summary.txt`](reference_run_20261129/summary.txt) (the full results folder, 9.0 MB with the
gzipped detections, is not in this repository).

| Threads | 1 | 2 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| FPS, median of 4 rounds (this run) | 23.82 | 37.78 | 50.41 | 53.37 | 53.87 |
| FPS of the 4 rounds | 23.57 to 23.90 | 35.33 to 37.85 | 49.67 to 50.53 | 53.31 to 54.04 | 53.61 to 53.92 |
| Board W, median | 7.05 | 8.28 | 9.52 | 9.77 | 9.82 |
| FPS/W, median | 3.38 | 4.54 | 5.29 | 5.48 | 5.49 |
| Published run 1 / run 2 | 23.80 / 23.76 | 37.60 / 37.54 | 50.12 / 49.33 | 53.72 / 53.57 | 51.81 / 53.13 |

Accuracy: mAP50-95 40.05, mAP50 56.68 (pycocotools on the board, 5,000 images, 765,271 boxes); detections md5
`cad2a50c04ba8b9136011871e76773d5`, byte-identical to the published run; engine re-checked on 400 images:
`VERIFY ... BIT_EXACT`, `ERR 0x0`.
