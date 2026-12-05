#!/usr/bin/env bash
# run_iverilog.sh -- Runs the system testbench with Icarus Verilog (4-state).
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: tb/run_iverilog.sh [list=quick|full|real] [EB=10] [extra plusargs, e.g. +stall=2 +fault=1]
set -uo pipefail
cd "$(dirname "$0")/.."
LIST=${1:-quick}; EB=${2:-10}; shift $(( $# > 2 ? 2 : $# ))
TAG=iv_${LIST}_eb${EB}$(printf '%s' "${Y26_DEFS:-}$*" | tr -c 'A-Za-z0-9' '_')   # every input that varies is in the name
mkdir -p sim
rm -f sim/$TAG.vvp
iverilog -g2012 -s tb_y26_attn -P tb_y26_attn.EB=$EB ${Y26_DEFS:-} -o sim/$TAG.vvp tb/tb_y26_attn.sv $(cat tb/files.f) \
    > sim/$TAG.compile.log 2>&1 || { echo "COMPILE_FAIL see sim/$TAG.compile.log"; tail -5 sim/$TAG.compile.log; exit 2; }
timeout ${Y26_TIMEOUT:-14400} vvp sim/$TAG.vvp +list=$LIST "$@" > sim/$TAG.log 2>&1; RC=$?
V=$(grep -E '^(PASS|FAIL)' sim/$TAG.log | head -1)
echo "VERDICT[$TAG] ${V:-NO_VERDICT_LINE} rc=$RC mismatch_lines=$(grep -c '^MISMATCH' sim/$TAG.log)"
case "$V" in PASS*) [ $RC -eq 0 ] && exit 0;; esac
exit 1
