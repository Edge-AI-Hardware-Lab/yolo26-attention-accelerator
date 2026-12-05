#!/usr/bin/env bash
# check_mut_compile.sh -- Rebuilds the mutants of the mutation test and only compiles them with Icarus, to count the mutants that do not compile.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: tb/check_mut_compile.sh
set -uo pipefail
cd "$(dirname "$0")/.."
W=$(mktemp -d /tmp/y26_mc.XXXXXX); trap 'rm -rf "$W"' EXIT
ulimit -v 16777216
mkdir -p logs
OUT=logs/mut_compile_check.log; : > $OUT
AWK_CODE=$(sed -n "/^AWK_CODE='/,/^  END/p" tb/verify_rtl.sh | sed "1s/^AWK_CODE='//; \$s/'\$//")
N=0; BAD=0
for f in $(grep -v exp_lut tb/files.f); do
  base=$(basename $f)
  for from_to in '==@@!=' '!=@@==' ' + @@ - ' ' - @@ + ' ' & @@ | ' ' < @@ >= ' ' > @@ <= ' ' && @@ || ' ' || @@ && ' ' ^ @@ ~^ ' "1'b1@@1'b0" "1'b0@@1'b1"; do
    from="${from_to%%@@*}"; to="${from_to#*@@}"
    n=$(awk -v mode=c -v from="$from" "$AWK_CODE" "$f")
    [ "$n" -eq 0 ] && continue
    for k in $(printf '%s\n' 1 $(( (n+1)/2 )) "$n" | awk '!seen[$0]++' | head -n 3); do
      rm -rf "$W/rtl"; cp -r rtl "$W/rtl"
      awk -v mode=m -v from="$from" -v to="$to" -v k="$k" "$AWK_CODE" "$f" > "$W/rtl/$base"
      cmp -s "$f" "$W/rtl/$base" && continue
      N=$((N+1))
      ln=$(diff "$f" "$W/rtl/$base" | sed -n '1s/[^0-9].*//p')
      if ! timeout 300 iverilog -g2012 -s tb_y26_attn -o "$W/x.vvp" tb/tb_y26_attn.sv $(sed "s|^rtl/|$W/rtl/|" tb/files.f) > "$W/c.log" 2>&1; then
        BAD=$((BAD+1)); echo "DOES_NOT_COMPILE [$base:$ln] '$from' -> '$to' (site $k/$n): $(head -1 "$W/c.log" | cut -c1-160)" | tee -a $OUT
      else
        echo "compiles [$base:$ln] '$from' -> '$to' (site $k/$n)" >> $OUT
      fi
    done
  done
done
echo "MUT_COMPILE_VERDICT $N mutants rebuilt, $BAD do not compile" | tee -a $OUT
