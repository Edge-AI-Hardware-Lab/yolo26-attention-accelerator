#!/usr/bin/env bash
# run_verify.sh -- Mutation testing of the testbench with an external verify_rtl.sh script.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: tb/run_verify.sh [rtl file]
set -uo pipefail
cd "$(dirname "$0")/.."
[ -f tb/verify_rtl.sh ] || { echo "copy a mutation-testing script verify_rtl.sh to tb/ first"; exit 2; }
free -g | sed -n 2p; uptime
ulimit -v 16777216
TARGET=${1:-}
if [ -z "$TARGET" ]; then RTL=$(tr '\n' ' ' < tb/files.f)
else RTL="$TARGET $(grep -v "^$TARGET\$" tb/files.f | tr '\n' ' ')"; fi   # the harness mutates files in list order
mkdir -p sim
LOG=sim/verify_$(basename "${TARGET:-all}" .v).log
timeout ${Y26_TIMEOUT:-86400} bash tb/verify_rtl.sh --tb tb/tb_y26_attn.sv --rtl "$RTL" --run-dir . --top tb_y26_attn \
    --mutants ${Y26_MUTANTS:-36} --sites 3 --timeout ${Y26_SIM_TIMEOUT:-3600} > $LOG 2>&1
grep -E "baseline|killed|SURVIVED|mutants applied|VERDICT" $LOG | tail -60
