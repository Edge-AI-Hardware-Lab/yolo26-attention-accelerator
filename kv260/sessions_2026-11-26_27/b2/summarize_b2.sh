#!/bin/bash
# summarize_b2.sh -- Summarizes zoo timing runs: median FPS, active and idle W and FPS/W per model and thread count.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: summarize_b2.sh <bench_cpp.csv> <tag prefix>
CSV=$1; P=$2
med() { sort -g | awk '{a[NR]=$1} END{if(NR%2) print a[(NR+1)/2]; else printf "%.4f\n",(a[NR/2]+a[NR/2+1])/2}'; }
for m in yolox_nano_pt yolov5_nano_pt yolov5_large_pt yolov4_csp_pt yolov6m_pt ofa_yolo_pruned_0_30_pt ofa_yolo_pruned_0_50_pt ofa_yolo_pt; do
  for t in 1 2 4 6 8; do
    R=$(awk -F, -v p="^${P}${m}_r[1-4]$" -v t=$t '$2 ~ p && $4=="fps" && $5==t' "$CSV")
    [ -z "$R" ] && continue
    n=$(echo "$R" | wc -l | tr -d ' ')
    f=$(echo "$R" | cut -d, -f9 | med); a=$(echo "$R" | cut -d, -f32 | med); i=$(echo "$R" | cut -d, -f31 | med)
    mn=$(echo "$R" | cut -d, -f9 | sort -g | head -1); mx=$(echo "$R" | cut -d, -f9 | sort -g | tail -1)
    printf "%-26s %d %d %8.2f %8.2f %8.2f %6.2f %6.3f %6.2f\n" $m $t $n $f $mn $mx $a $i $(echo "$f $a" | awk '{printf "%.4f",$1/$2}')
  done
done
