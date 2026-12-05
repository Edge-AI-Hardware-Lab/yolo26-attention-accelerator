# ultralytics_derived/ (AGPL-3.0)

Everything in this folder imports, patches or ports code of Ultralytics YOLO
(https://github.com/ultralytics/ultralytics, AGPL-3.0) and is therefore released under the GNU Affero General
Public License v3.0 (`LICENSE` in this folder). The rest of the repository is Apache-2.0.

| Folder | What |
|---|---|
| `train/train_qat.py` | one CLI for the whole model flow: `--mode selftest | fp32 | ptq | qat | export | compile`. Builds the split YOLO26 model (SegA, SegB, SegC around the two attention blocks), swaps SiLU for LeakyReLU 26/256 (ReLU after depthwise convolutions), fine-tunes with the Ultralytics trainer, quantizes with vai_q_pytorch (PTQ) or QatProcessor (QAT), exports the `*_int.xmodel` per segment and compiles it with vai_c_xir for the KV260 B4096 |
| `train/train_qat_y11.py`, `train/y11_split.py` | the same for YOLO11s (one C2PSA block on the engine) |
| `train/train_qat_l3.py`, `train/split3.py`, `harness/eval_coco_l3.py` | the same for YOLO26l (two PSABlocks in the C2PSA plus one attention block: 4 DPU graphs SegA, SegB1, SegB2, SegC and 3 engine blocks) |
| `train/dpu_block_v2.py` | the approximated-attention block used for the ablation model (`--variant surrogate`) |
| `harness/y26_common.py` | the one pre / post-processing path (letterbox, INT8 input table, NMS-free decode, Model Zoo decodes, pycocotools call) shared by every accuracy and board number |
| `harness/eval_coco.py`, `eval_coco_y11.py`, `y11_decode.py` | accuracy harness: FP32 (`--mode pt`), INT8 simulation (`--mode quant`), and scoring of a board detections JSON (`--mode dets`) |
| `harness/bench_board.py`, `bench_split.py`, `bench_e2e.py`, `selftest_nms.py` | the Python board pipelines (the C++ program in `kv260/cpp/` is their port) |
| `attention_torch/` | torch port of the engine's integer attention, capture of real attention tensors, COCO mAP with the integer attention patched in, a proposed patch of `train_qat.py` for training with the integer attention |
| `board_gates/` | Python reference pipelines and comparators used to prove the C++ program byte-identical on 20 images (`gate` mode); `gate_py_ref_zoo.py` / `gate_compare_g13.py` for the AMD zoo families, `gate_py_ref_l3.py` / `gate_compare_l3.py` for YOLO26l |
| `concat_fix_eval/cfx_eval_patched.py` | INT8 score of a model with the fix_points of the concat fix patched in |

## The recipe of the main model (YOLO26s, 512 px)

Environments: FP32 training in torch 2.6 + `ultralytics` 8.4.0; QAT in torch 2.0.1 + CUDA 11.8 with pytorch_nndct
built from Vitis-AI v3.5; PTQ, INT8 scoring, export and compile in the Vitis AI 3.5 CPU container
(`xilinx/vitis-ai-pytorch-cpu:ubuntu2004-3.5.0.306`). `$COCO` is a COCO 2017 tree in Ultralytics layout.

```bash
# 1. FP32 fine-tune, 100 epochs, LeakyReLU, from the stock weights (one GPU: about 10 h)
python train/train_qat.py --mode fp32 --variant split --act leaky --base yolo26s.pt --data coco.yaml --imgsz 512 \
  --epochs 100 --batch 64 --lr 0.005 --warmup 1 --warmup_bias_lr 0 --workers 20 --out runs/ft_26s
COMMON="--variant split --act leaky --head_out split --head_seg merged --taps 1 --attn_ebits 0 --imgsz 512"
DATA="--calib_dir $COCO/images/train2017 --train_dir $COCO/images/train2017 --val_dir $COCO/images/val2017 \
      --ann $COCO/annotations/instances_val2017.json"
# 2. QAT, 12 epochs, distillation from the FP32 model (GPU env with pytorch_nndct)
python train/train_qat.py --mode qat $COMMON --base yolo26s.pt --ckpt runs/ft_26s/split_leaky_best.pt \
  --out runs/qat_26s $DATA --epochs 12 --batch 48 --lr 2e-5 --lr_q 1e-3
# 3. INT8 score (Vitis AI 3.5 container, CPU)
python harness/eval_coco.py --mode quant --quant qat --qat_ckpt runs/qat_26s/qat_last.pt $COMMON --base yolo26s.pt \
  --ckpt runs/ft_26s/split_leaky_best.pt --device cpu --out runs/int8 --imgs $COCO/images/val2017 \
  --ann $COCO/annotations/instances_val2017.json --out_json runs/int8/dets_int8.json
# 4. export and compile each segment (Vitis AI 3.5 container)
for G in SegA SegB SegC; do
  python train/train_qat.py --mode export --quant qat --seg $G --qat_ckpt runs/qat_26s/qat_last.pt $COMMON \
    --base yolo26s.pt --ckpt runs/ft_26s/split_leaky_best.pt --device cpu --out runs/qat_26s
  python train/train_qat.py --mode compile --xmodel runs/qat_26s/qat_$G/${G}_int.xmodel \
    --arch_json /opt/vitis_ai/compiler/arch/DPUCZDX8G/KV260/arch.json --net_name y26s_lky_qat_i512_$G --out runs/qat_26s
done
```

Every compiled segment must report one DPU subgraph and no `aten::` operator. Then check the concats
(`tools/concat_fix/`, `docs/CONCAT_FIX.md`) before any board run.

These commands are the ones the published runs used, rewritten without our machine-specific job scripts and
container paths; the rewritten form has not been re-run as such.
