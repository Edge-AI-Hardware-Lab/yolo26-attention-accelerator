# Example 1: detect objects in images

Give the detector one photo or a folder of photos; it writes the same photos with boxes and labels, and one
`detections.json` with every box.

## Run it

On the Kria, in the `examples` folder (build once with `bash cpp/build.sh`):

```bash
# one photo
sudo bash cpp/detect.sh --source /home/ubuntu/yolo26_amd/coco/val2017/000000000139.jpg

# a whole folder (.jpg, .jpeg, .png, .bmp), results in my_results/
sudo bash cpp/detect.sh --source /home/ubuntu/my_photos --output my_results
```

Python version, same options and the same output files:

```bash
sudo bash python/detect.sh --source /home/ubuntu/my_photos --output my_results_py
```

## What you get

```
my_results/
  photo1.jpg          the photo with boxes, class names and scores
  photo2.jpg
  ...
  detections.json     every box of every photo
```

`detections.json` (format; the values here are only an illustration):

```json
{"model": "yolo26s", "source": "/home/ubuntu/my_photos", "conf": 0.25, "classes": ["person", "bicycle", ...],
 "images": [
 {"image": "photo1.jpg", "width": 640, "height": 426, "detections": [
   {"class_id": 0, "class": "person", "score": 0.91234, "box_xyxy": [412.35, 157.61, 465.85, 295.62]}, ...]},
 ...
]}
```

`box_xyxy` is left, top, right, bottom in pixels of the original photo. `score` is the model's confidence (0 to 1).

The console ends with lines like these (your numbers will differ):

```
JSON yolo26_out/detections.json (<images> images, <boxes> objects)
IMAGES <images> annotated image(s) in yolo26_out
SUMMARY frames <images> in <seconds> s = <fps> FPS (4 threads) | inference per frame median <ms> ms | input-to-output median <ms> ms
ENGINE_END runs <n> STATUS 0x... ERR 0x0
```

(The FPS of a short folder includes the start of the threads; for the real speed see example 8.)

## Useful options

| Option | Default | Meaning |
|---|---|---|
| `--output DIR` | `yolo26_out` | where the photos and `detections.json` go (existing files with the same names are replaced) |
| `--conf 0.4` | 0.25 | keep only boxes with a score of at least 0.4 |
| `--classes person,car` | all | keep only these classes (names from [`../common/coco.names`](../common/coco.names) or ids 0-79) |
| `--model yolo26n` | `yolo26s` | another model (see [example 5](../05_options/README.md)) |
| `--save_images 0` | 1 | only `detections.json`, no annotated photos (faster for big folders) |
| `--coco_json file.json` |  | also write the boxes in the COCO results format, for scoring with pycocotools |

## Scoring on your own labelled images

`--coco_json` writes the format `pycocotools` reads (image ids from numeric file names such as COCO's
`000000000139.jpg`, otherwise 1, 2, 3 ... in file-name order; COCO category ids for the 80-class models, class + 1
for others). For speed and accuracy numbers measured the way we published them, use
[example 8](../08_benchmark/README.md).

## Checked on our board

Kria KV260, overlay B150, PL clock 99.999 MHz; every run ended with `ENGINE_END ... ERR 0x0`. Test script [`../tests/gate_examples.sh`](../tests/gate_examples.sh) (it writes its logs to `tests/out_<date>/`; the logs of our run are not in this repository). Inputs: the first 20 COCO val2017 images (`tests/val20/`).

| Check | Result |
|---|---|
| C++, yolo26s, conf 0.25, 4 threads, against our benchmark program `bench_cpp_g13` (the binary of the published runs, md5 278b2747; `cpp/build.sh` rebuilds exactly this binary) | byte-identical, 110 boxes (md5 10971a63) |
| C++, yolo26s, conf 0.001 | byte-identical, 3,193 boxes (md5 71fe7119) |
| self-test: the 0.25 file against the benchmark's 0.001 file | reported as different (the comparison can fail) |
| C++, other models, conf 0.25 | byte-identical: yolo26n 86 boxes, yolo26m 116, yolo11s 113, yolo26s-voc 64 (benchmark with `--nc 20`), yolo26l 123 (against `bench_cpp_l3`) |
| Python, yolo26s, conf 0.25 | the same 110 boxes, scores and coordinates equal (rows in another order in the file) |
| Python, yolo26s, conf 0.001 | 3,138 of 3,193 rows identical; the other 55 rows per side are boxes whose score equals the score of the 300th box in their image (6 images with 300 boxes): ties at the 300-box cut, where the C++ decode keeps the lower index and NumPy leaves the order open |
| Python, yolo26s-voc, conf 0.25 | the same 64 boxes as the benchmark program |
