#!/bin/bash
# run_b2.sh -- The eight AMD Model Zoo detectors on overlay B150 (and the OFA-YOLO models on stock): gates, timing, full-val detections, row comparisons and idle power.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: cd /home/ubuntu/yolo26_amd && sudo bash kria_session/b2/run_b2.sh
R=/home/ubuntu/yolo26_amd
cd $R || exit 2
S=kria_session/b2
if ps -eo cmd | grep -E "^python3 (harness|integ|e2e|cpp)/|^$R/[^ ]*bench_cpp|run_g13_|run_session" | grep -v grep > /dev/null; then
  echo "BOARD_BUSY: another board script is running, not started"; echo BUSY > $S/B2_FAILED; exit 3
fi
rm -f $S/B2_DONE $S/B2_FAILED
BIN=$R/kria_session/g13/bench_cpp_g13
B150=integ/overlay/B150/dpu.bit
STOCK=/home/ubuntu/DPU-PYNQ/build/lib/pynq_dpu/dpu.bit
GO=kria_session/g13/out_G_20261126_1211          # run_g13_G.sh, stock overlay
A=coco/annotations/instances_val2017.json
O=$S/out_B2_$(date +%Y%m%d_%H%M); mkdir -p $O/logs
echo "OUT $O"
# name family rgb python-map-tag in_G3(1/0 = measured on stock by run_g13_G.sh)
ZOO="yolox_nano_pt:yolox:0:yoloxn:1 yolov5_nano_pt:yolov5:1:yolov5n:1 yolov5_large_pt:yolov5:1:yolov5l:1 yolov4_csp_pt:yolov5:1:none:1 yolov6m_pt:yolov6:1:yolov6m:1 ofa_yolo_pruned_0_30_pt:yolov5:1:ofa03:0 ofa_yolo_pruned_0_50_pt:yolov5:1:ofa05:0 ofa_yolo_pt:yolov5:1:ofa_full:0"
md5sum $BIN kria_session/g13/bench_cpp_g13.cpp $S/run_b2.sh $S/gate_zoo_b2.sh kria_session/g13/gate_py_ref_zoo.py \
  kria_session/g13/gate_compare_g13.py cpp/compare_json.py harness/eval_coco.py $B150 $STOCK \
  zoo/*/[a-z]*_pt.xmodel zoo/*/[a-z]*_pt.prototxt > $O/md5.txt
{ uname -a; uptime; free -m; df -h /; lscpu | grep -E "Model name|^CPU\(s\)|max MHz|min MHz"; \
  cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>/dev/null; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null; \
  echo "CPU: Arm Cortex-A53, 4 cores, 1.333 GHz (KV260 K26 SOM)"; lsusb; } > $O/env.txt 2>&1
fail() { echo "B2_FAILED at $1 $(date '+%F %T')"; echo "$1" > $S/B2_FAILED; exit 1; }
launch() { local bit=$1; shift; bash harness/run_py.sh cpp/launch.py --bit $bit --fclk0_mhz 100 -- "$@"; }
zrun() {  # <bit> <tag> <name> <family> <rgb> <bench_cpp arguments>
  local bit=$1 tag=$2 n=$3 fam=$4 rgb=$5; shift 5
  echo "=== $tag $(date '+%F %T')"
  launch $bit $BIN --family $fam --rgb $rgb --xmodel zoo/$n/$n.xmodel --prototxt zoo/$n/$n.prototxt --images coco/val2017 \
    --out_dir $O --tag $tag "$@" > $O/logs/$tag.log 2>&1 || { grep "FATAL\|rror" $O/logs/$tag.log | tail -5; fail $tag; }
  grep "^RESULT\|^DETS_WRITTEN\|^POWER_NODE\|^YOLOV6_CUT\|^BENCH_CPP" $O/logs/$tag.log | cut -c1-300
}
cmpj() {  # <label> <file a> <file b>
  echo "=== compare_$1 $(date '+%F %T')"
  bash harness/run_py.sh cpp/compare_json.py $2 $3 300 > $O/logs/compare_$1.log 2>&1
  tail -n 4 $O/logs/compare_$1.log | cut -c1-300
}
score() {  # <label> <dets json> <fatal 1/0>
  echo "=== score_$1 $(date '+%F %T')"
  sync; echo 3 > /proc/sys/vm/drop_caches
  if bash harness/run_py.sh harness/eval_coco.py --mode dets --ann $A --dets $2 > $O/logs/score_$1.log 2>&1; then
    grep "^RESULT" $O/logs/score_$1.log | cut -c1-400
  else
    echo "SCORE_FAILED $1 (see logs/score_$1.log; free -m below)"; free -m | head -2
    [ "$3" = 1 ] && fail score_$1
  fi
}
# 1. gates
for z in $ZOO; do
  IFS=: read n fam rgb pt g3 <<< "$z"
  for L in b150:$B150 stock:$STOCK; do
    lb=${L%%:*}; bit=${L#*:}
    [ $lb = stock ] && [ $g3 = 1 ] && continue
    echo "=== gate_${lb}_$n $(date '+%F %T')"
    bash $S/gate_zoo_b2.sh $n $fam $rgb $O $bit $lb > $O/logs/gate_zoo_${lb}_$n.log 2>&1
    cat $O/logs/gate_zoo_${lb}_$n.log
  done
done
# 2. timing
for r in 1 2 3 4; do
  for z in $ZOO; do
    IFS=: read n fam rgb pt g3 <<< "$z"
    zrun $B150 fps_b150_${n}_r$r $n $fam $rgb --mode fps --n 500 --threads 1,2,4,6,8
    [ $g3 = 0 ] && zrun $STOCK fps_stock_${n}_r$r $n $fam $rgb --mode fps --n 500 --threads 1,2,4,6,8
  done
done
# 3. maps, row comparisons, scoring
for z in $ZOO; do
  IFS=: read n fam rgb pt g3 <<< "$z"
  PY=out/map_300mhz/dets_${pt}_map.json
  if [ $g3 = 0 ]; then
    zrun $STOCK map_stock_$n $n $fam $rgb --mode map --threads 4 --conf 0.001 --max_det 300
    JS=$O/dets_map_stock_${n}_map.json
    [ "$pt" != none ] && cmpj py_vs_stock_$n $PY $JS
    score stock_$n $JS 1
  else
    JS=$GO/dets_map_${n}_map.json.gz
  fi
  zrun $B150 map_b150_$n $n $fam $rgb --mode map --threads 4 --conf 0.001 --max_det 300
  JB=$O/dets_map_b150_${n}_map.json
  cmpj stock_vs_b150_$n $JS $JB
  [ "$pt" != none ] && cmpj py_vs_b150_$n $PY $JB
  if [ "$n" = yolov6m_pt ]; then score b150_$n $JB 0; else score b150_$n $JB 1; fi
  for J in $JB $([ $g3 = 0 ] && echo $JS); do md5sum $J >> $O/dets_md5.txt; gzip -f $J; done
  df -h / | tail -1
done
# 4. idle power
for L in stock_idle:$STOCK B150_idle:$B150; do
  echo "=== ${L%%:*} $(date '+%F %T')"
  launch ${L#*:} /bin/bash kria_session/g13/idle_power_1s.sh 180 ${L%%:*} $O/idle_power.csv > $O/logs/${L%%:*}.log 2>&1 || fail ${L%%:*}
  grep "^IDLE_POWER\|^PL_CLOCK" $O/logs/${L%%:*}.log
done
echo "=== restore $(date '+%F %T')"
bash harness/run_py.sh integ/integ_bringup.py restore --tag b2_restore --marker $O/stage_restore.txt \
     --summary $O/summary_restore.json > $O/logs/restore.log 2>&1
grep "^STAGE" $O/logs/restore.log | tail -n 2
df -h / | tail -1
echo "SESSION_B2_DONE $(date '+%F %T') out=$O"
echo "$O" > $S/B2_DONE
