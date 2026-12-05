#!/usr/bin/env bash
# mut_hand.sh -- Builds and runs targeted hand mutants of the RTL with Verilator and reports which ones the testbench kills.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: tb/mut_hand.sh [list=tb/mut_hand.list] [EB=10]
set -uo pipefail
cd "$(dirname "$0")/.."
LISTF=${1:-tb/mut_hand.list}; EB=${2:-10}
W=$(mktemp -d /tmp/y26_mut.XXXXXX); trap 'rm -rf "$W"' EXIT
ulimit -v 16777216
mkdir -p logs
OUT=logs/mut_hand_$(basename "$LISTF" .list)_eb$EB.log; : > "$OUT"
say() { echo "$*" | tee -a "$OUT"; }
build_run() {  # $1 = rtl dir ; echoes PASS, FAIL:<stage> or BUILD_FAIL
  local d=$1 stage v
  rm -rf "$W/obj"
  timeout 900 verilator --binary --timing -j 4 -O2 --x-assign unique --x-initial unique \
      -Wno-fatal -Wno-WIDTH -Wno-BLKSEQ -Wno-UNOPTFLAT -Wno-CASEINCOMPLETE -Wno-TIMESCALEMOD \
      -GEB=$EB --top-module tb_y26_attn -Mdir "$W/obj" -o sim \
      -MAKEFLAGS "CXX=/usr/bin/g++ LINK=/usr/bin/g++ AR=/usr/bin/ar" \
      tb/tb_y26_attn.sv $(sed "s|^rtl/|$d/|" tb/files.f) > "$W/build.log" 2>&1 || { echo BUILD_FAIL; return; }
  for stage in "+list=quick" "+list=full" "+list=full +stall=3" "+list=full +stall=0"; do
    timeout 1800 "$W/obj/sim" $stage +verilator+rand+reset+2 +verilator+seed+1 2>&1 | head -c 4000000 > "$W/run.log"
    v=$(grep -E '^(PASS|FAIL)' "$W/run.log" | head -1)
    case "$v" in PASS*) ;; *) echo "FAIL:$(echo "$stage" | tr -d '+' | tr ' ' '_'):$(grep -c '^MISMATCH' "$W/run.log")mm"; return;; esac
  done
  echo PASS
}
B=$(build_run rtl)
say "BASELINE $B"
[ "$B" = PASS ] || { say "MUT_HAND_VERDICT baseline does not pass: fix that first"; exit 1; }
N=0; K=0; S=0; NA=0; BF=0; EQS=0; EQK=0
while IFS= read -r line; do
  case "$line" in ''|'#'*) continue;; esac
  id=${line%%@@*}; r=${line#*@@}; f=${r%%@@*}; r=${r#*@@}; from=${r%%@@*}; to=${r#*@@}
  N=$((N+1))
  rm -rf "$W/rtl"; cp -r rtl "$W/rtl"
  FROM="$from" TO="$to" perl -0pi -e 'BEGIN { $f = $ENV{FROM}; $t = $ENV{TO}; $n = 0 } $n += s/\Q$f\E/$t/; END { exit($n ? 0 : 3) }' "$W/rtl/$(basename "$f")"
  if [ $? -ne 0 ] || cmp -s "$f" "$W/rtl/$(basename "$f")"; then NA=$((NA+1)); say "NOT_APPLIED $id [$f] text not found"; continue; fi
  R=$(build_run "$W/rtl")
  case "$id:$R" in
    EQ_*:PASS)       EQS=$((EQS+1)); say "equivalent, survived as argued  $id [$f]"; continue;;
    EQ_*:BUILD_FAIL) ;;
    EQ_*)            EQK=$((EQK+1)); say "EQ_KILLED $id [$f] by ${R#FAIL:}: the equivalence argument is wrong"; continue;;
  esac
  case "$R" in
    PASS)       S=$((S+1));  say "SURVIVED  $id [$f] '$from' -> '$to'";;
    BUILD_FAIL) BF=$((BF+1)); say "BUILD_FAIL $id [$f] $(grep -m1 '%Error' "$W/build.log")";;
    *)          K=$((K+1));  say "killed    $id [$f] by ${R#FAIL:}";;
  esac
done < "$LISTF"
say "MUT_HAND_VERDICT mutants $N: killed $K, survived $S, equivalent survived $EQS (killed $EQK), not applied $NA, build failures $BF (EB=$EB, Verilator, random initial state)"
[ $S -eq 0 ] && [ $NA -eq 0 ] && [ $BF -eq 0 ] && [ $EQK -eq 0 ]
