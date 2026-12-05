#!/usr/bin/env bash
# run_verilator.sh -- Runs the system testbench with Verilator 5 from a random initial state (2-state).
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: tb/run_verilator.sh [list=quick|full|real] [EB=10] [seed=1] [extra plusargs]
set -uo pipefail
cd "$(dirname "$0")/.."
LIST=${1:-quick}; EB=${2:-10}; SEED=${3:-1}; shift $(( $# > 3 ? 3 : $# ))
D=sim/vl_eb${EB}${Y26_TAG:-}; mkdir -p sim
if [ ! -x $D/tb_y26_attn ] || [ -n "${Y26_REBUILD:-}" ]; then
  rm -rf $D
  verilator --binary --timing -j 4 -O2 --x-assign unique --x-initial unique \
      -Wno-fatal -Wno-WIDTH -Wno-BLKSEQ -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE -Wno-TIMESCALEMOD \
      -GEB=$EB ${Y26_DEFS:-} --top-module tb_y26_attn -Mdir $D -o tb_y26_attn \
      -MAKEFLAGS "CXX=/usr/bin/g++ LINK=/usr/bin/g++ AR=/usr/bin/ar" \
      tb/tb_y26_attn.sv $(cat tb/files.f) > $D.build.log 2>&1 || { echo "BUILD_FAIL see $D.build.log"; tail -8 $D.build.log; exit 2; }
fi
TAG=vl_${LIST}_eb${EB}_s${SEED}$(printf '%s' "$*" | tr -c 'A-Za-z0-9' '_')
timeout ${Y26_TIMEOUT:-7200} $D/tb_y26_attn +list=$LIST +verilator+rand+reset+2 +verilator+seed+$SEED "$@" > sim/$TAG.log 2>&1; RC=$?
V=$(grep -E '^(PASS|FAIL)' sim/$TAG.log | head -1)
echo "VERDICT[$TAG] ${V:-NO_VERDICT_LINE} rc=$RC mismatch_lines=$(grep -c '^MISMATCH' sim/$TAG.log)"
case "$V" in PASS*) [ $RC -eq 0 ] && exit 0;; esac
exit 1
