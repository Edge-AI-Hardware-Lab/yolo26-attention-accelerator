#!/bin/bash
# run_integ.sh -- Runs the board bring-up of one combined overlay and restores the stock overlay when it passes.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: cd /home/ubuntu/yolo26_amd && sudo bash integ/run_integ.sh <variant> <engine MHz at fclk0 = 100> [extra integ_bringup.py arguments]
V=${1:?variant}; MHZ=${2:?engine MHz}; shift 2
cd /home/ubuntu/yolo26_amd || exit 2
if pgrep -f 'bench_split|bench_board|clock_test|queue_main|orchestrate_split|chain_split|run512|amd_perf|eval_coco' > /dev/null; then
  echo "BOARD_BUSY: another benchmark is running, not started"; exit 3
fi
L=integ/out/bringup_${V}_$(date +%Y%m%d_%H%M%S).log
bash harness/run_py.sh integ/integ_bringup.py full --bit integ/overlay/$V/dpu.bit --eng-mhz "$MHZ" --tag "$V" "$@" 2>&1 | tee "$L"
if grep -q "^STAGE BRINGUP_PASS" "$L"; then
  bash harness/run_py.sh integ/integ_bringup.py restore --tag "${V}_restore" 2>&1 | tee -a "$L"
  echo "RUN_INTEG_PASS log=$L"
else
  echo "RUN_INTEG_FAIL log=$L (stock overlay NOT reloaded; last stage: $(tail -n 1 integ/out/stage.txt))"
  exit 1
fi
