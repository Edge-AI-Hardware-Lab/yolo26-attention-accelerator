# Example 7: train YOLO26 on your own dataset and run it on the KV260 (shown with Pascal VOC)

This guide takes a dataset in the Ultralytics YOLO format to a model that runs with the examples of this folder.
It is the recipe we used for the `yolo26s-voc` model of [`../common/models.txt`](../common/models.txt) (Pascal VOC,
20 classes; KV260 board: mAP50-95 64.15 with pycocotools, 64.74 by the Ultralytics rule, 53.96 FPS at 6 threads).

**Nothing in this guide runs on the Kria except step 7.** Training needs an NVIDIA GPU; quantizing and compiling need
AMD's Vitis AI 3.5 tools on an x86 Linux machine. Training used one GPU; the other steps run on CPU.
The commands below are the ones we ran, without our machine-specific job scripts (not part of this repository).

## The steps

| Step | What | Where | Time we measured (VOC) |
|---|---|---|---|
| 1 | Dataset in YOLO format + a COCO-style copy of the val labels | any Linux PC | download time |
| 2 | Fine-tune YOLO26s for your classes, with DPU-friendly activations | GPU | 40.5 s per epoch, 100 epochs |
| 3 | Score the trained model (float) | GPU or CPU | minutes |
| 4 | Quantization-aware training (QAT) to INT8 | GPU, Vitis AI quantizer | 0.27 s per iteration |
| 5 | INT8 score, export and compile the three DPU graphs | Vitis AI 3.5 CPU container | about 1 hour |
| 6 | Check the compiled graphs for large requantizing concats (and fix them) | Vitis AI 3.5 CPU container | minutes |
| 7 | Copy to the Kria, add one line to `models.txt`, run the examples | Kria | minutes |

Scripts used below (in the repository): `ultralytics_derived/train/train_qat.py` (fine-tune, QAT, export, compile),
`ultralytics_derived/harness/eval_coco.py` and `y26_common.py` (scoring, the same decode as the board),
`tools/concat_fix/` (step 6), and [`y26_ds_build.py`](y26_ds_build.py) in this folder (step 1).

## The three software environments

1. **Training** (steps 2, 3): Python 3.11, `torch==2.6.0 torchvision==0.21.0` (CUDA 12.4 wheels),
   `ultralytics==8.4.0`, `pycocotools`, `faster-coco-eval>=1.6.7`, `opencv-python-headless`.
2. **QAT** (step 4): Python 3.10, `torch==2.0.1 torchvision==0.15.2` (CUDA 11.8 wheels), `numpy==1.24.2`,
   `scipy==1.9.3`, `setuptools==69.5.1`, `ultralytics==8.4.0`, and AMD's quantizer `pytorch_nndct` built **with CUDA
   kernels** from the Vitis AI v3.5 source (`git clone -b v3.5 https://github.com/Xilinx/Vitis-AI`, then
   `src/vai_quantizer/vai_q_pytorch/pytorch_binding/setup.py bdist_wheel` with `nvcc` 11.8 on the PATH). There is no
   ready-made GPU image of Vitis AI 3.5, and the CPU-only kernels crash on CUDA tensors during QAT.
3. **Vitis AI 3.5 CPU container** (steps 5, 6): `docker pull xilinx/vitis-ai-pytorch-cpu:ubuntu2004-3.5.0.306`
   (it has `vai_q_pytorch`, `xir` and the compiler `vai_c_xir`; the KV260 target file is
   `/opt/vitis_ai/compiler/arch/DPUCZDX8G/KV260/arch.json`, fingerprint `0x101000056010407`, the DPU of our overlay).

Below, `R=<the repository>`, `T=$R/ultralytics_derived/train`, `H=$R/ultralytics_derived/harness`,
`DS=<your dataset folder>`, `BASE=yolo26s.pt` (Ultralytics' YOLO26s weights, version 8.4.0).

## Step 1: dataset

The scripts need one folder per split and the val labels also as a COCO JSON (so the same pycocotools call scores
COCO, VOC or your data):

```
$DS/images/train/*.jpg      $DS/labels/train/*.txt     (YOLO format: class x_center y_center width height, 0-1)
$DS/images/val/*.jpg        $DS/labels/val/*.txt
$DS/annotations/instances_val.json                     (COCO format: category id = class + 1, image id = 1, 2, 3 ... in file-name order)
$DS/data.yaml               path: $DS / train: images/train / val: images/val / names: {0: aeroplane, 1: bicycle, ...}
```

For **Pascal VOC** we built exactly this with [`y26_ds_build.py`](y26_ds_build.py), which runs Ultralytics' own
`VOC.yaml` download and label conversion (train = VOC2007 + VOC2012 trainval, 16,551 images; val = VOC2007 test,
4,952 images; objects marked difficult are left out), merges the folders and writes `instances_val.json`:

```bash
# the script insists on a work folder under /scratch/ (a fast local disk)
sudo mkdir -p /scratch/voc_work && sudo chown $USER /scratch/voc_work
python3 y26_ds_build.py voc /scratch/voc_work ./voc_built       # training environment (needs ultralytics 8.4.0)
mkdir -p $DS && tar -xf voc_built/voc_yolo.tar -C $DS             # images/ labels/ annotations/ names.yaml
{ echo "path: $DS"; echo "train: images/train"; echo "val: images/val"; cat $DS/names.yaml; } > $DS/data.yaml
```

For **your own data**, label it in any tool that exports the YOLO format, put it in the layout above, and write
`instances_val.json` from the val labels (the `"val"` part of `y26_ds_build.py` shows how: pixel boxes from the
normalized ones, `category_id = class + 1`, `image_id = index + 1` in sorted file order).

## Step 2: fine-tune

The model keeps YOLO26s's structure and its real attention, with two changes that make every convolution run on the
DPU: LeakyReLU (slope 26/256) after the regular convolutions and ReLU after the depthwise ones (SiLU does not map to
the DPU), and the network split into three graphs (`SegA`, `SegB`, `SegC`) around the two attention blocks, which run
on our engine. The class head is rebuilt for your number of classes (read from `data.yaml`).

```bash
python3 $T/train_qat.py --mode fp32 --variant split --act leaky --base $BASE --data $DS/data.yaml --imgsz 512 \
   --epochs 100 --batch 64 --lr 0.005 --warmup 1 --warmup_bias_lr 0 --workers 20 --out runs/ft
# -> runs/ft/split_leaky_best.pt  (the EMA weights of the best epoch)
```

`--warmup_bias_lr 0` matters: Ultralytics' default (0.1) destroyed the pretrained weights in the first iterations in
our runs.

## Step 3: float score

```bash
python3 $H/eval_coco.py --mode pt --variant split --act leaky --nc 20 --base $BASE --ckpt runs/ft/split_leaky_best.pt \
   --imgsz 512 --ultra 1 --exact_unletterbox 1 --device cpu \
   --imgs $DS/images/val --ann $DS/annotations/instances_val.json --out_json runs/ft/dets.json
```

It prints `RESULT ... mAP50-95=` (pycocotools) and `RESULT_ULTRA ... mAP50-95=` (the rule `yolo val` uses). VOC:
67.26 pycocotools, 68.04 Ultralytics rule. Use your class count for `--nc` in this and every later step.

## Step 4: quantization-aware training (QAT)

QAT learns INT8 weights and scales by distillation from the float model (train images, no labels needed), in the
QAT environment:

```bash
python3 $T/train_qat.py --mode qat --variant split --act leaky --nc 20 --head_out split --head_seg merged --taps 1 \
   --attn_ebits 0 --imgsz 512 --base $BASE --ckpt runs/ft/split_leaky_best.pt --out runs/qat \
   --calib_dir $DS/images/train --train_dir $DS/images/train --val_dir $DS/images/val \
   --ann $DS/annotations/instances_val.json --epochs 86 --val_every 8 --batch 48 --lr 2e-5 --lr_q 1e-3
# -> runs/qat/qat_last.pt
```

`--head_out split` gives the box and class outputs their own INT8 scale; `--taps 1` makes every tensor handed between
the three graphs readable from the DPU. We used 86 epochs on VOC (the same number of iterations as 12 epochs on COCO;
12 epochs on VOC gave 63.99 instead of 64.78 by the Ultralytics rule). For comparison, post-training quantization
alone (`eval_coco.py --mode quant --quant ptq --recalib --calib_dir $DS/images/train --calib_n 1024 ...`) took VOC
from 68.04 to 61.73 (Ultralytics rule); QAT took it to 64.78.

## Step 5: INT8 score, export, compile (Vitis AI 3.5 CPU container)

```bash
B="--variant split --act leaky --nc 20 --head_out split --head_seg merged --taps 1 --attn_ebits 0 --imgsz 512 \
   --base $BASE --ckpt runs/ft/split_leaky_best.pt --device cpu"
# INT8 score of exactly what will be exported (VOC: 64.14 pycocotools, 64.78 Ultralytics rule)
python3 $H/eval_coco.py --mode quant --quant qat --qat_ckpt runs/qat/qat_last.pt $B --out runs/qat \
   --imgs $DS/images/val --ann $DS/annotations/instances_val.json --out_json runs/qat/dets_int8.json --ultra 1 --exact_unletterbox 1
for G in SegA SegB SegC; do      # one graph per process
  python3 $T/train_qat.py --mode export --quant qat --seg $G --qat_ckpt runs/qat/qat_last.pt $B --out runs/qat
  python3 $T/train_qat.py --mode compile --xmodel runs/qat/qat_$G/${G}_int.xmodel \
     --arch_json /opt/vitis_ai/compiler/arch/DPUCZDX8G/KV260/arch.json --net_name y26s_voc_$G --out runs/qat
done
# -> runs/qat/compiled_y26s_voc_Seg{A,B,C}/y26s_voc_Seg{A,B,C}.xmodel
```

The compile step stops with an error unless each graph compiles to exactly one DPU subgraph with no operator left on
the CPU (`DPU subgraph number 1`, no `aten::` line): that is what the board pipeline expects. If `vai_c_xir` exits with
255, run only the compile again.

## Step 6: concat check (do not skip)

When a concatenation's inputs get a different INT8 scale than its output, the compiler adds requantize instructions;
on large feature maps these hung the DPU under multi-threaded load. That happened with our first VOC model (one concat
in `SegA` at 128 x 128). Check every compiled graph, and fix any concat that requantizes more than 524,288 bytes
(details: `docs/CONCAT_FIX.md` of the repository):

```bash
cd $R/tools/concat_fix
Q=<the runs/qat folder>
for G in SegA SegB SegC; do python3 xm_concat.py $Q/compiled_y26s_voc_$G/y26s_voc_$G.xmodel; done   # MISMATCH = requantizing concat
# a graph with a large requantizing concat: report, fix the quantized graph, compile the fixed file again
python3 fix_concat_fp_all.py $Q/qat_SegA/SegA_int.xmodel $Q/qat_SegA/SegA_fixed_int.xmodel --min_bytes 524288 --dry
python3 fix_concat_fp_all.py $Q/qat_SegA/SegA_int.xmodel $Q/qat_SegA/SegA_fixed_int.xmodel --min_bytes 524288
python3 $T/train_qat.py --mode compile --xmodel $Q/qat_SegA/SegA_fixed_int.xmodel \
   --arch_json /opt/vitis_ai/compiler/arch/DPUCZDX8G/KV260/arch.json --net_name y26s_voc_SegA_fixed --out $Q
```

The fix cost our VOC model 0.11 mAP50-95 on the board (pycocotools: 64.26 before the fix, measured at 1 thread where it
did not hang; 64.15 after, at 4 threads).

## Step 7: run it on the Kria

```bash
# from the training machine
scp runs/qat/compiled_y26s_voc_Seg{A,B,C}/*.xmodel ubuntu@<kria-ip>:/home/ubuntu/yolo26_amd/xm/
scp $DS/names.yaml ubuntu@<kria-ip>:/home/ubuntu/yolo26_amd/examples/common/
```

On the Kria, make the class-name file (one name per line, in class order) and add one line to `common/models.txt`:

```bash
cd /home/ubuntu/yolo26_amd/examples
sed -n 's/^ *[0-9]*: *//p' common/names.yaml > common/my_voc.names
echo "my-voc  y26  my_voc.names  y26s_voc_SegA.xmodel y26s_voc_SegB.xmodel y26s_voc_SegC.xmodel" >> common/models.txt
sudo bash cpp/detect.sh --model my-voc --source /home/ubuntu/my_photos
sudo bash cpp/detect.sh --model my-voc --source /dev/video0
```

Everything of examples 1 to 6 works with it (`--classes` takes the VOC names). The `yolo26s-voc` line already in
`models.txt` is our VOC model (the `.xmodel` files of the release folder `yolo26s_voc_qat_512`).

To measure the board mAP on the VOC test images, use the benchmark program (`cpp/build/yolo26_bench`) with the
dataset options it has, then score with pycocotools on the board:

```bash
# on the Kria, in the examples folder; voc/ = your dataset folder copied to the Kria (images/val, annotations/)
python3 -c "import json; a=json.load(open('voc/annotations/instances_val.json')); \
  print('\n'.join('%s %d' % (i['file_name'], i['id']) for i in a['images']))" > voc/id_map.txt
X=/home/ubuntu/yolo26_amd/xm/y26s_voc_Seg
sudo bash -c "source common/kv260_env.sh; pynq_env; python3 common/launch.py --bit \$OVERLAY --fclk0_mhz 100 -- \
  $PWD/cpp/build/yolo26_bench --family y26 --eng_mhz 150 --segA ${X}A.xmodel --segB ${X}B.xmodel --segC ${X}C.xmodel \
  --images voc/images/val --mode map --threads 4 --conf 0.001 --max_det 300 \
  --nc 20 --cat_plus1 1 --exact_unletterbox 1 --id_map voc/id_map.txt --out_dir voc_out --tag voc"
sudo bash -c "source common/kv260_env.sh; pynq_env; python3 common/python_lib/eval_coco.py --mode dets --nc 20 --ultra 1 \
  --ann voc/annotations/instances_val.json --dets voc_out/dets_voc_map.json"
```

## Status of this guide

Not re-run for this guide: the commands are the ones we ran, without our machine-specific job scripts (not part of
this repository); on another machine, expect to adapt paths and the environments. `python3 train_qat.py --help` lists
its options.
