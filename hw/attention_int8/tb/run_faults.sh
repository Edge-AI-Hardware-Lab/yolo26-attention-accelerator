#!/usr/bin/env bash
# run_faults.sh -- Deliberate-fault run: the testbench must pass on the unmodified design and fail for every stimulus and design fault.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: tb/run_faults.sh [EB=10]
set -uo pipefail
cd "$(dirname "$0")/.."
EB=${1:-10}; SIM=${SIM:-iverilog}
run() {  # $1 = defines ("" or -DNAME), rest = plusargs ; echoes PASS or FAIL
  local defs=$1; shift
  if [ "$SIM" = verilator ]; then
    Y26_DEFS="$defs" Y26_TAG="_$(printf '%s' "$defs" | tr -c 'A-Za-z0-9' '_')" tb/run_verilator.sh quick $EB 1 "$@" >/dev/null 2>&1
  else
    Y26_DEFS="$defs" tb/run_iverilog.sh quick $EB "$@" >/dev/null 2>&1
  fi
  [ $? -eq 0 ] && echo PASS || echo FAIL
}
BASE=$(run "")
echo "BASELINE $BASE"
[ "$BASE" = PASS ] || { echo "FAULTS_VERDICT baseline does not pass: fix that first"; exit 1; }
BAD=0; N=0
for f in 1 2 3 4; do
  r=$(run "" +fault=$f); N=$((N+1)); echo "stimulus fault $f -> $r"; [ "$r" = FAIL ] || BAD=$((BAD+1))
done
for h in Y26_MUT_EXP_NO_ROUND Y26_MUT_NO_RCLAMP Y26_MUT_NO_SAT Y26_MUT_MASK_ALL Y26_MUT_VSH_TRUNC Y26_MUT_MAX_FROM_ZERO; do
  r=$(run "-D$h"); N=$((N+1)); echo "design fault $h -> $r"; [ "$r" = FAIL ] || BAD=$((BAD+1))
done
echo "FAULTS_VERDICT detected $((N-BAD)) of $N faults (EB=$EB, $SIM)"
[ $BAD -eq 0 ]
