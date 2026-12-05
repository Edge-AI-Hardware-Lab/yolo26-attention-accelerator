# Released models (KV260, DPUCZDX8G B4096, fingerprint 0x101000056010407)

The files are in the GitHub Release `<RELEASE_TAG>` (folder `xmodels_kv260_b4096/`), with SHA256 in `SHA256SUMS`.
They are compiled from Ultralytics YOLO26 / YOLO11 weights fine-tuned by us and are released under AGPL-3.0. File
names match `examples/common/models.txt`: copy every `.xmodel` into one folder (`/home/ubuntu/yolo26_amd/xm/`).
Rebuild recipe: `examples/07_train_your_own/` and `ultralytics_derived/README.md`. Board results: `RESULTS.md`.

| Release folder | `--model` (examples) | Graphs | Input | md5 (first 8) | Board mAP50-95 (COCO unless stated) | Best FPS (threads) |
|---|---|---|---|---|---|---|
| `yolo26s_qat_512` (main) | `yolo26s` | SegA, SegB, SegC + 2 engine blocks | 512 | 5b3bd224 / ebb70d8a / 6409cadc | 40.05 | 53.57 (6) |
| `yolo26n_qat_640_concatfix` | `yolo26n` | SegA, SegB, SegC + 2 engine blocks | 640 | ac77ae9c / 7d1d3ae8 / 35da95b6 | 34.28 | 71.65 (6) |
| `yolo26m_qat_512_concatfix` | `yolo26m` | SegA, SegB, SegC + 2 engine blocks | 512 | 7ddf7d20 / eb0cdab5 / c9301241 | 44.62 | 21.96 (6) |
| `yolo26l_qat_640_concatfix` | `yolo26l` | SegA, SegB1, SegB2, SegC + 3 engine blocks | 640 | 23b4726e / c9ccf38b / b181b7e1 / 3dfcb289 | 48.56 | 11.12 (6) |
| `yolo11s_qat_512` | `yolo11s` | SegA, SegB + 1 engine block | 512 | e74fe4a2 / fea8dc84 | 41.05 | 55.61 (6) |
| `yolo26s_ptq_512` | (add a line to `models.txt`) | SegA, SegB, SegC + 2 engine blocks | 512 | 1d68d365 / e74acb6d / a6bb66e8 | 39.11 | 53.44 (6) |
| `yolo26s_approxattn_qat_512_concatfix` (ablation) | (benchmark program, `--family y26f`) | one graph, no engine | 512 | 1ac1021c | 38.82 | 58.94 (4) |
| `yolo26s_voc_qat_512` | `yolo26s-voc` | SegA (concat-fixed), SegB, SegC + 2 engine blocks | 512 | 3dcc3b7a / 0ee63634 / be69d4e2 | VOC07 test 64.15 | 53.96 (6, 1 run) |

## Concat fix

"concat-fixed" (`cfx` in the file names) means the fix_points of the quantized graph were rewritten so that no large
concatenation needs requantization; the compiler otherwise adds requantize instructions that hung the DPU under
multi-threaded load (`docs/CONCAT_FIX.md`, `tools/concat_fix/`). Where the fix was applied and what it cost:

| Model | Fixed graphs | Cost of the fix |
|---|---|---|
| YOLO26n @640 | SegA, SegB | +0.02 mAP50-95 (sim) |
| YOLO26m @512 | SegA, SegB (all concats of SegB) | -0.05 (sim) |
| YOLO26l @640 | SegB2 (3 fix-point changes) | -0.02 (sim, 48.60 to 48.58) |
| YOLO26s approximated attention | the single graph | +0.01 (sim) |
| YOLO26s VOC | SegA | -0.11 on the board (pycocotools and Ultralytics rule) |
| YOLO26s QAT, YOLO26s PTQ, YOLO11s | none (shipped as compiled) | n/a |

The other graphs are shipped as compiled. The simulation resolves these costs only to 0.1.

`--family y26` runs the three-graph YOLO26 models, `--family y26l` YOLO26l, `--family y11` the YOLO11s pair and
`--family y26f` the single graph of the ablation model.
