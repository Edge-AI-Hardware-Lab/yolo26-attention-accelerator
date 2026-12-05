# Example 6: the same examples in Python (PYNQ) and in C++

Every example has two versions with the same options and the same output files:

| | C++ | Python (PYNQ) |
|---|---|---|
| Program | [`cpp/yolo26_detect.cpp`](../cpp/yolo26_detect.cpp) | [`python/yolo26_detect.py`](../python/yolo26_detect.py) |
| Run | `sudo bash cpp/detect.sh --source ...` | `sudo bash python/detect.sh --source ...` |
| Build | once: `bash cpp/build.sh` (4 min 21 s on our board) | nothing to build |
| Models | all of `models.txt` | YOLO26 n / s / m and your own YOLO26 models (not `yolo26l`, `yolo11s`) |
| Speed | the published numbers | slower: our Python pipeline reached about two thirds of the C++ FPS |
| Live window | yes (system OpenCV) | if the Python OpenCV of the image has window support |
| Good for | deploying, measuring | trying ideas, adding your own logic in a few lines |

## How each version works

Both run the same steps for every frame:

1. read the frame (JPEG decode, video decode or camera);
2. letterbox it to the model's square input (512 or 640 pixels) and convert it to INT8 with a lookup table;
3. run the first part of the network on AMD's DPU (`SegA`);
4. run the first attention block on our attention engine in the FPGA (the DPU cannot run attention);
5. run the middle part on the DPU (`SegB`), the second attention block on the engine, the last part on the DPU (`SegC`);
6. turn the outputs into boxes (YOLO26 gives one box per object, no NMS needed) and map them back to the frame.

The **C++** program compiles our benchmark program (`common/bench_cpp_l3.cpp`, the program of our published board
numbers, unchanged) into itself and calls its frame function; [`cpp/yolo26_detect.cpp`](../cpp/yolo26_detect.cpp) adds
only the inputs, outputs, window and options. The **Python** program imports our measured Python pipeline
(`common/python_lib/`, unchanged: PYNQ loads the overlay, VART runs the DPU, `pynq.allocate` gives the engine its
memory) and adds the same inputs and outputs. Several worker threads each run whole frames; one shared lock lets the
threads take turns on the engine.

## Your own code in Python

The pipeline objects are ordinary Python. A minimal loop over a folder, with your own logic per box:

```python
# run with:  sudo bash -c 'source common/kv260_env.sh; pynq_env; python3 my_loop.py'   (from the examples folder)
import argparse, glob, sys
sys.path.insert(0, "python"); sys.path.insert(0, "common/python_lib")
import cv2, bench_e2e as be
import yolo26_detect as yd

args = argparse.Namespace(bit="/home/ubuntu/yolo26_amd/integ/overlay/B150/dpu.bit", eng_mhz=150.0, conf=0.25,
                          max_det=300, exact_unletterbox=0)
X = "/home/ubuntu/yolo26_amd/xm/y26s_lky_qat_i512_Seg"
names = yd.read_names("common/coco.names")
files = sorted(glob.glob("/home/ubuntu/my_photos/*.jpg"))
first = cv2.imread(files[0])
pipes, eng, _ = yd.setup(args, [X + "A.xmodel", X + "B.xmodel", X + "C.xmodel"], len(names), first, 1)
for f in files:
    img = cv2.imread(f)
    boxes, scores, classes = pipes[0].frame(img, be.new_t())     # boxes: N x 4 (x1, y1, x2, y2) in image pixels
    for b, s, c in zip(boxes, scores, classes):
        if names[int(c)] == "person":
            print(f, "person at", b.round(1), "score %.2f" % s)
```

## Checked on our board

Kria KV260, overlay B150, PL clock 99.999 MHz; every run ended with `ENGINE_END ... ERR 0x0`. Test script [`../tests/gate_examples.sh`](../tests/gate_examples.sh) (it writes its logs to `tests/out_<date>/`; the logs of our run are not in this repository).

- Same boxes: see the table of [example 1](../01_images/README.md#checked-on-our-board). At confidence 0.25 the C++ and
  Python versions give the same boxes, scores and coordinates as our benchmark program (C++ byte for byte). At
  confidence 0.001 (up to 300 boxes per image) the only difference is the order of boxes tied in score at the 300-box
  cut (55 of 3,193 rows on 20 images).
- The Python snippet above ran on the 20 test images and printed 43 "person at" lines: the benchmark program's 43
  person boxes.
- Speed on the 199-frame video of example 2 at 4 threads: C++ 42.09 FPS, Python 30.90 FPS.
