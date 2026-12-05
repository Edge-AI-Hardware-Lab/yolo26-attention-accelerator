#!/bin/bash
# benchmark.sh -- Reproduces the published KV260 FPS, board power and mAP of YOLO26s (example 8).
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: sudo bash 08_benchmark/benchmark.sh fps|map|all
source "$(dirname "$0")/../common/kv260_env.sh"
need_root "$@"
WHAT=${1:-all}
case "$WHAT" in fps|map|all) ;; *) echo "usage: sudo bash $0 fps|map|all"; exit 2;; esac
MODEL=${MODEL:-yolo26s}; COCO=${COCO:-$YOLO26_HOME/coco}; ROUNDS=${ROUNDS:-4}; THREADS=${THREADS:-1,2,4,6,8}
BIN=$EX/cpp/build/yolo26_bench
[ -x "$BIN" ] || { echo "Build first:  bash $EX/cpp/build.sh"; exit 1; }
[ -d "$COCO/val2017" ] && [ -f "$COCO/annotations/instances_val2017.json" ] || { echo "COCO val2017 not found under $COCO (set COCO=...)"; exit 1; }
check_files
pynq_env
if ps -eo cmd | grep -E "bench_cpp|yolo26_bench|yolo26_detect|camera_demo" | grep -v grep > /dev/null; then
  echo "Another DPU program is running; stop it first."; exit 3
fi
LINE=$(grep -v "^#" "$EX/common/models.txt" | awk -v m="$MODEL" '$1 == m')
[ -n "$LINE" ] || { echo "unknown MODEL $MODEL (see common/models.txt)"; exit 2; }
FAM=$(echo "$LINE" | awk '{print $2}')
set -- $(echo "$LINE" | awk '{for (i = 4; i <= NF; i++) print $i}')
case "$FAM" in
  y26) SEGS="--segA $MODELS_DIR/$1 --segB $MODELS_DIR/$2 --segC $MODELS_DIR/$3";;
  y11) SEGS="--segA $MODELS_DIR/$1 --segB $MODELS_DIR/$2";;
  *) echo "$MODEL (family $FAM) is not supported by this benchmark program"; exit 2;;
esac
O=$EX/08_benchmark/results_$(date +%Y%m%d_%H%M)_$MODEL; mkdir -p $O/logs
echo "Results: $O"
md5sum $BIN $EX/common/bench_cpp_g13.cpp ${OVERLAY%.bit}.bit $(echo $SEGS | tr ' ' '\n' | grep xmodel) > $O/md5.txt
{ uname -a; lscpu | grep -E "Model name|^CPU\(s\)|max MHz"; uptime; free -m; df -h / | tail -1; } > $O/env.txt 2>&1
run() {  # <tag> <bench arguments>
  local tag=$1; shift
  echo "=== $tag $(date '+%F %T')"
  python3 $EX/common/launch.py --bit $OVERLAY --fclk0_mhz 100 -- $BIN --family $FAM --eng_mhz $ENGINE_MHZ --images $COCO/val2017 \
      --out_dir $O --tag $tag $SEGS "$@" > $O/logs/$tag.log 2>&1 || { grep "FATAL\|rror" $O/logs/$tag.log | tail -5; echo "FAILED $tag"; exit 1; }
  grep "^RESULT\|^DETS_WRITTEN\|^VERIFY" $O/logs/$tag.log | cut -c1-200
}
if [ "$WHAT" != map ]; then
  for r in $(seq 1 $ROUNDS); do run fps_r$r --mode fps --n 500 --threads $THREADS; done
fi
if [ "$WHAT" != fps ]; then
  run map --mode map --threads 4 --conf 0.001 --max_det 300 --verify_every 25
  D=$O/dets_map_map.json
  md5sum $D | tee $O/dets_md5.txt
  echo "=== scoring with pycocotools $(date '+%F %T')"
  python3 $EX/common/python_lib/eval_coco.py --mode dets --ann $COCO/annotations/instances_val2017.json --dets $D \
      > $O/logs/score_map.log 2>&1 || { tail -5 $O/logs/score_map.log; echo "FAILED scoring"; exit 1; }
  grep "^RESULT" $O/logs/score_map.log
  gzip -f $D
fi
python3 $EX/08_benchmark/summarize.py $O $MODEL | tee $O/summary.txt
echo "Done. To put AMD's stock overlay back: sudo bash $EX/common/restore_stock_overlay.sh"
