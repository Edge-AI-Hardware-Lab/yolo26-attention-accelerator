# snippet_06.py -- The Python code of 06_python_and_cpp/README.md with the photo folder taken from the command line, run by gate_examples.sh.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
import argparse, glob, sys
sys.path.insert(0, "python"); sys.path.insert(0, "common/python_lib")
import cv2, bench_e2e as be
import yolo26_detect as yd

args = argparse.Namespace(bit="/home/ubuntu/yolo26_amd/integ/overlay/B150/dpu.bit", eng_mhz=150.0, conf=0.25,
                          max_det=300, exact_unletterbox=0)
X = "/home/ubuntu/yolo26_amd/xm/y26s_lky_qat_i512_Seg"
names = yd.read_names("common/coco.names")
files = sorted(glob.glob(sys.argv[1] + "/*.jpg"))
first = cv2.imread(files[0])
pipes, eng, _ = yd.setup(args, [X + "A.xmodel", X + "B.xmodel", X + "C.xmodel"], len(names), first, 1)
for f in files:
    img = cv2.imread(f)
    boxes, scores, classes = pipes[0].frame(img, be.new_t())     # boxes: N x 4 (x1, y1, x2, y2) in image pixels
    for b, s, c in zip(boxes, scores, classes):
        if names[int(c)] == "person":
            print(f, "person at", b.round(1), "score %.2f" % s)
