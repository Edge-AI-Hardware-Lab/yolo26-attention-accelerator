# Example 5: options (model, confidence, classes, threads)

The same options work for every input (photos, video, webcam, IP camera) and in both versions (`cpp/detect.sh`,
`python/detect.sh`).

## Model: `--model`

```bash
sudo bash cpp/detect.sh --source photo.jpg --model yolo26n      # faster
sudo bash cpp/detect.sh --source photo.jpg --model yolo26m      # more accurate
sudo bash cpp/detect.sh --list_models                           # what is in common/models.txt
```

| `--model` | mAP50-95 (COCO) | FPS on the KV260 | Python |
|---|---|---|---|
| `yolo26n` | 34.28 | 71.65 | yes |
| `yolo26s` (default) | 40.05 | 53.57 | yes |
| `yolo26m` | 44.62 | 21.96 | yes |
| `yolo26l` | 48.56 | 11.12 | C++ only |
| `yolo11s` | 41.05 | 55.61 | C++ only |
| `yolo26s-voc` | 64.15 (Pascal VOC) | 53.96 | yes |

(Board measurements at the best thread count, 6 for all; see the [top README](../README.md#models).)
A model you trained yourself is one more line in [`../common/models.txt`](../common/models.txt), see
[example 7](../07_train_your_own/README.md).

## Confidence: `--conf`

Each box has a score from 0 to 1. Boxes below `--conf` are dropped (default 0.25).

```bash
sudo bash cpp/detect.sh --source photo.jpg --conf 0.5       # fewer, surer boxes
sudo bash cpp/detect.sh --source photo.jpg --conf 0.1       # more boxes, more false alarms
```

YOLO26 needs no overlap threshold (NMS): its head gives one box per object by design. The most boxes per image is 300
(`--max_det`).

## Classes: `--classes`

Keep only some classes, by name or by number, separated by commas (names as in
[`../common/coco.names`](../common/coco.names), or `voc.names` for the VOC model):

```bash
sudo bash cpp/detect.sh --source /dev/video0 --classes person
sudo bash cpp/detect.sh --source street.mp4 --classes "car,bus,truck,traffic light"
sudo bash cpp/detect.sh --source street.mp4 --classes 0,2,5
```

The other classes are still computed (the network always predicts all of them) but are not drawn or written.

## Threads: `--threads`

Each worker thread runs whole frames; several threads keep the DPU, the attention engine and the four Arm cores busy
at the same time. Default 4.

| `--threads` (yolo26s) | 1 | 2 | 4 | 6 | 8 |
|---|---|---|---|---|---|
| FPS, our board | 23.80 | 37.60 | 50.12 | 53.72 | 51.81 |

More threads raise the throughput but also the time each frame spends in the pipeline; for a live camera 4 is a good
choice. For `yolo26m` and `yolo26l` use at most 6 (we did not measure more). The boxes do not depend on the number of
threads.

## Other options

| Option | Meaning |
|---|---|
| `--output DIR` | output folder (default `yolo26_out`) |
| `--show 0/1`, `--fullscreen 1` | window on the Kria's monitor |
| `--json 0/1`, `--save_images 0/1`, `--save_video 0/1`, `--record 0/1` | which files to write |
| `--hud 0/1` | FPS text on the frames |
| `--seconds N`, `--max_frames N` | stop early |
| `--exact_unletterbox 1` | for very wide images (for example 1242 x 375 KITTI frames): map the boxes back with one scale per axis |

`sudo bash cpp/detect.sh --help` lists everything.

## Checked on our board

Kria KV260, overlay B150, PL clock 99.999 MHz; every run ended with `ENGINE_END ... ERR 0x0`. Test script [`../tests/gate_examples.sh`](../tests/gate_examples.sh) (it writes its logs to `tests/out_<date>/`; the logs of our run are not in this repository). Inputs: the first 20 COCO val2017 images.

| Option | Result |
|---|---|
| `--model yolo26n / yolo26m / yolo11s / yolo26s-voc` | detections byte-identical to our benchmark program `bench_cpp_g13` (86, 116, 113, 64 boxes) |
| `--model yolo26l` | byte-identical to `bench_cpp_l3` (123 boxes) |
| `--classes person` | exactly the benchmark's 43 person boxes (11 images) |
| `--threads 1` | byte-identical to the benchmark (and so to `--threads 4`), 110 boxes |
