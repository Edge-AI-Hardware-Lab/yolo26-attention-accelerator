#!/bin/bash
# summarize_b150g.sh -- Summarizes the yolox-nano runs of run_b150g.sh: median FPS, active and idle W and FPS/W per bitstream and thread count.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: summarize_b150g.sh <bench_cpp.csv>
CSV=$1; m=yolox_nano_pt
med() { sort -g | awk '{a[NR]=$1} END{if(NR%2) print a[(NR+1)/2]; else printf "%.4f\n",(a[NR/2]+a[NR/2+1])/2}'; }
echo "variant threads n fps_med fps_min fps_max active_W idle_W fps_per_W"
for P in fps_stock_ fps_b150_ fps_b150goff_ fps_b150gon_; do
  best=""; bf=0
  for t in 1 2 4 6 8; do
    R=$(awk -F, -v p="^${P}${m}_r[1-4]$" -v t=$t '$2 ~ p && $4=="fps" && $5==t' "$CSV")
    [ -z "$R" ] && continue
    n=$(echo "$R" | wc -l | tr -d ' ')
    f=$(echo "$R" | cut -d, -f9 | med); a=$(echo "$R" | cut -d, -f32 | med); i=$(echo "$R" | cut -d, -f31 | med)
    mn=$(echo "$R" | cut -d, -f9 | sort -g | head -1); mx=$(echo "$R" | cut -d, -f9 | sort -g | tail -1)
    fw=$(echo "$f $a" | awk '{printf "%.4f",$1/$2}')
    printf "%-14s %d %d %8.2f %8.2f %8.2f %6.3f %6.3f %7.3f\n" ${P#fps_} $t $n $f $mn $mx $a $i $fw
    if awk -v x=$f -v y=$bf 'BEGIN{exit !(x>y)}'; then bf=$f; best="$t $f $a $fw"; fi
  done
  [ -n "$best" ] && echo "BEST ${P#fps_} threads fps active_W fps_per_W: $best"
done
