#!/bin/bash
# run_g13_G.sh -- Board run G: C++ gates, timing and accuracy of five AMD zoo models on the stock overlay, the YOLO26m thread sweep on B150 and idle power.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: cd /home/ubuntu/yolo26_amd && sudo bash kria_session/g13/run_g13_G.sh
R=/home/ubuntu/yolo26_amd
cd $R || exit 2
S=kria_session/g13
if ps -eo cmd | grep -E "^python3 (harness|integ|e2e|cpp)/|^$R/[^ ]*bench_cpp" > /dev/null; then
  echo "BOARD_BUSY: another board script is running, not started"; echo BUSY > $S/G_FAILED; exit 3
fi
rm -f $S/G_DONE $S/G_FAILED
BIN=$R/$S/bench_cpp_g13
B150=integ/overlay/B150/dpu.bit
STOCK=/home/ubuntu/DPU-PYNQ/build/lib/pynq_dpu/dpu.bit
A=coco/annotations/instances_val2017.json
O=$S/out_G_$(date +%Y%m%d_%H%M); mkdir -p $O/logs
echo "OUT $O"
MX=xm/y26m_lky_qat_i512_cfx
MSEG="--segA ${MX}_SegA.xmodel --segB ${MX}_SegB.xmodel --segC ${MX}_SegC.xmodel"
# name family rgb python-map-tag
ZOO="yolov5_nano_pt:yolov5:1:yolov5n yolov5_large_pt:yolov5:1:yolov5l yolov4_csp_pt:yolov5:1:none yolox_nano_pt:yolox:0:yoloxn yolov6m_pt:yolov6:1:yolov6m"
md5sum $BIN $S/bench_cpp_g13.cpp $S/gate_zoo.sh $S/gate_py_ref_zoo.py $S/gate_compare_g13.py $B150 $STOCK ${MX}_Seg?.xmodel \
  zoo/*/[a-z]*_pt.xmodel zoo/*/[a-z]*_pt.prototxt > $O/md5.txt
uname -a > $O/env.txt; uptime >> $O/env.txt; free -m >> $O/env.txt; lsusb >> $O/env.txt
fail() { echo "G_FAILED at $1 $(date '+%F %T')"; echo "$1" > $S/G_FAILED; exit 1; }
launch() { local bit=$1; shift; bash harness/run_py.sh cpp/launch.py --bit $bit --fclk0_mhz 100 -- "$@"; }
zrun() {  # <tag> <name> <family> <rgb> <bench_cpp arguments>
  local tag=$1 n=$2 fam=$3 rgb=$4; shift 4
  echo "=== $tag $(date '+%F %T')"
  launch $STOCK $BIN --family $fam --rgb $rgb --xmodel zoo/$n/$n.xmodel --prototxt zoo/$n/$n.prototxt --images coco/val2017 \
    --out_dir $O --tag $tag "$@" > $O/logs/$tag.log 2>&1 || { grep "FATAL\|rror" $O/logs/$tag.log | tail -5; fail $tag; }
  grep "^RESULT\|^DETS_WRITTEN\|^POWER_NODE\|^YOLOV6_CUT" $O/logs/$tag.log | cut -c1-300
}
mrun() {  # <tag> <bench_cpp arguments>   (YOLO26m, B150, engine)
  local tag=$1; shift
  echo "=== $tag $(date '+%F %T')"
  launch $B150 $BIN --family y26 --eng_mhz 150 --images coco/val2017 --out_dir $O --tag $tag $MSEG "$@" > $O/logs/$tag.log 2>&1 \
    || { grep "FATAL\|rror\|timeout" $O/logs/$tag.log | tail -5; return 1; }
  grep "^RESULT\|^ENGINE_END" $O/logs/$tag.log | cut -c1-330
}
idle() {  # <suffix>
  for L in stock_idle_$1:$STOCK B150_idle_$1:$B150; do
    echo "=== ${L%%:*} $(date '+%F %T')"
    launch ${L#*:} /bin/bash $S/idle_power_1s.sh 180 ${L%%:*} $O/idle_power.csv > $O/logs/${L%%:*}.log 2>&1 || fail ${L%%:*}
    grep "^IDLE_POWER\|^PL_CLOCK" $O/logs/${L%%:*}.log
  done
}
# 1. gates
for z in $ZOO; do
  IFS=: read n fam rgb pt <<< "$z"
  echo "=== gate_$n $(date '+%F %T')"
  bash $S/gate_zoo.sh $n $fam $rgb $O > $O/logs/gate_zoo_$n.log 2>&1
  cat $O/logs/gate_zoo_$n.log
  grep -q "^GATE_ZOO_PASS $n" $O/logs/gate_zoo_$n.log || fail gate_$n
done
# 2. timing
for r in 1 2 3 4; do
  for z in $ZOO; do
    IFS=: read n fam rgb pt <<< "$z"
    zrun fps_${n}_r$r $n $fam $rgb --mode fps --n 500 --threads 1,2,4,6,8
  done
done
# 3. maps, row comparison, scoring
for z in $ZOO; do
  IFS=: read n fam rgb pt <<< "$z"
  zrun map_$n $n $fam $rgb --mode map --threads 4 --conf 0.001 --max_det 300
  J=$O/dets_map_${n}_map.json
  if [ "$pt" != none ]; then
    echo "=== compare_$n $(date '+%F %T')"
    bash harness/run_py.sh cpp/compare_json.py out/map_300mhz/dets_${pt}_map.json $J 300 > $O/logs/compare_$n.log 2>&1
    tail -n 4 $O/logs/compare_$n.log | cut -c1-300
  fi
  echo "=== score_$n $(date '+%F %T')"
  if bash harness/run_py.sh harness/eval_coco.py --mode dets --ann $A --dets $J > $O/logs/score_$n.log 2>&1; then
    grep "^RESULT" $O/logs/score_$n.log | cut -c1-400
  else
    echo "SCORE_FAILED $n (see logs/score_$n.log; free -m below)"; free -m | head -2
    [ "$n" = yolov6m_pt ] || fail score_$n
  fi
  md5sum $J >> $O/dets_md5.txt; gzip -f $J
  df -h / | tail -1
done
# 4. YOLO26m 1/2/4 threads
for r in 1 2 3 4; do
  mrun fps_y26m_124_r$r --mode fps --n 500 --threads 1,2,4 || fail fps_y26m_124_r$r
done
# 5. idle at the end (before the 6-thread runs, which may need a reboot)
idle end
# 6. YOLO26m 6 threads
for r in 1 2 3 4; do
  if ! timeout 300 bash -c "$(declare -f launch mrun); O=$O; B150=$B150; BIN=$BIN; MSEG='$MSEG'; mrun fps_y26m_6_r$r --mode fps --n 500 --threads 6"; then
    echo "Y26M_6T_HANG_OR_FAIL round $r $(date '+%F %T')"; dmesg | tail -n 20 > $O/logs/dmesg_y26m_6_r$r.txt; tail -n 5 $O/logs/fps_y26m_6_r$r.log
    echo "y26m_6t_r$r" > $S/G_FAILED; echo "SESSION_G_STOPPED_AT_Y26M_6T $(date '+%F %T') out=$O"; exit 1
  fi
done
echo "=== restore $(date '+%F %T')"
bash harness/run_py.sh integ/integ_bringup.py restore --tag g13G_restore --marker $O/stage_restore.txt \
     --summary $O/summary_restore.json > $O/logs/restore.log 2>&1
grep "^STAGE" $O/logs/restore.log | tail -n 2
df -h / | tail -1
echo "SESSION_G_DONE $(date '+%F %T') out=$O"
echo "$O" > $S/G_DONE
