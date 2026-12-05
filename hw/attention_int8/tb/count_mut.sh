#!/usr/bin/env bash
# count_mut.sh -- Prints the number of mutants tb/verify_rtl.sh would apply to one RTL file.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: count_mut.sh <rtl file>
set -uo pipefail
cd "$(dirname "$0")/.."
F=$1
AWK_CODE=$(sed -n "/^AWK_CODE='/,/^  END/p" tb/verify_rtl.sh | sed "1s/^AWK_CODE='//; \$s/'\$//")
T=0
for from in '==' '!=' ' + ' ' - ' ' & ' ' < ' ' > ' ' && ' ' || ' ' ^ ' "1'b1" "1'b0"; do
  n=$(awk -v mode=c -v from="$from" "$AWK_CODE" "$F")
  [ "$n" -eq 0 ] && continue
  s=$(printf '%s\n' 1 $(( (n+1)/2 )) "$n" | awk '!seen[$0]++' | head -n 3 | wc -l)
  T=$((T+s))
done
[ $T -gt 36 ] && T=36
[ $T -lt 1 ] && T=1
echo $T
