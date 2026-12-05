# DPU hangs from requantizing concats, and the fix

## What happens

When vai_q gives the inputs of a concat a different fix_point than its output, vai_c_xir inserts MISC instructions
that requantize those inputs. With a large feature map this hung the DPUCZDX8G under multi-threaded load: in the
case found first (YOLO26s, VOC, QAT, the first C2f block at 128x128) the job always stopped in a MISC instruction early
in SegA, with full frames at 4 threads hanging within seconds, while single-segment stress never hung.

Observed limit over all board-clean models: **524,288 bytes requantized per concat** (H x W x C of the concat inputs
whose fix_point differs from the output's). The hang case had 1,048,576 bytes at 128x128. Total MISC count is not the
predictor.

## Tools (`tools/concat_fix/`, need the `xir` Python module of Vitis AI 3.5)

| Script | Use |
|---|---|
| `xm_concat.py`, `xm_concat_dims.py` | list every concat of a compiled xmodel with input / output fix_points and shapes |
| `cfx_concat_int.py` | the same check on the quantized `*_int.xmodel` before compiling |
| `cfx_xcheck.py` | cross-check the int-model findings against the compiled xmodel |
| `mc_count.py` | static count of LOAD / CONV / SAVE / MISC instructions from the compiled mc code (matched the DPU hardware counters on 6 of 6 segments) |
| `fix_concat_fp_all.py` (`--min_bytes 524288`) | rewrites the fix_point of the producers of every concat above the limit so the concat needs no requantization, then recompile with vai_c_xir |
| `cfx_lib.py` | shared helpers |

The accuracy cost of the fix is checked by scoring the quantized model with the same fix_points patched in
(`ultralytics_derived/concat_fix_eval/cfx_eval_patched.py`) and, finally, on the board.

## Measured effect (COCO val2017, mAP50-95)

| Model | Before (sim) | After (sim) | After (KV260 board) |
|---|---|---|---|
| YOLO26n QAT @640 | 34.19 | 34.21 | 34.28 |
| YOLO26m QAT @512 | 44.67 | 44.62 | 44.62 |
| YOLO26s approximated attention QAT @512 | 38.81 | 38.82 | 38.82 |
| YOLO26s VOC QAT (SegA only) | 64.26 pycocotools (board, 1 thread) | | 64.15 (board, 4 threads, no hang) |

YOLO11s needed no fix (largest requantizing concat 524,288 bytes).
