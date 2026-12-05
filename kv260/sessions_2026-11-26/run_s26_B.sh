#!/bin/bash
# run_s26_B.sh -- Board run B: engine golden cases, the YOLO11s C++ gate, YOLO11s accuracy and timing on overlay B150.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: cd /home/ubuntu/yolo26_amd && sudo bash kria_session/s26/run_s26_B.sh
R=/home/ubuntu/yolo26_amd
cd $R || exit 2
S=kria_session/s26
rm -f $S/B_DONE $S/B_FAILED
for i in $(seq 1 480); do
  [ -f $S/A_DONE ] && break
  [ -f $S/A_FAILED ] && { echo "PART_A_FAILED ($(cat $S/A_FAILED)): part B not run"; echo A_FAILED > $S/B_FAILED; exit 1; }
  sleep 30
done
[ -f $S/A_DONE ] || { echo "PART_A not done after 4 h"; echo A_TIMEOUT > $S/B_FAILED; exit 1; }
if ps -eo cmd | grep -E "^python3 (harness|integ|e2e|cpp)/|^$R/(cpp|dbg_hang)/bench_cpp" > /dev/null; then
  echo "BOARD_BUSY"; echo BUSY > $S/B_FAILED; exit 3
fi
BIN=$R/cpp/bench_cpp_s26
B150=integ/overlay/B150/dpu.bit
A=coco/annotations/instances_val2017.json
O=$S/out_B_$(date +%Y%m%d_%H%M); mkdir -p $O/logs
echo "OUT $O"
YX=xm/y11s_lky_qat_i512
YSEG="--segA ${YX}_SegA.xmodel --segB ${YX}_SegB.xmodel"
md5sum $BIN ${YX}_Seg?.xmodel $S/*.py $S/py/*.py > $O/md5.txt
GATE_OK=0
step_fail() { echo "STEP_FAILED $1 $(date '+%F %T')"; }
launch() { local bit=$1; shift; bash harness/run_py.sh cpp/launch.py --bit $bit --fclk0_mhz 100 -- "$@"; }
yrun() {  # <name> <bench_cpp arguments>; returns 1 on failure
  local name=$1; shift
  echo "=== $name $(date '+%F %T')"
  launch $B150 $BIN --family y11 --eng_mhz 150 --images coco/val2017 --out_dir $O --tag $name "$@" > $O/logs/$name.log 2>&1 \
    || { grep "FATAL\|rror" $O/logs/$name.log | tail -5; step_fail $name; return 1; }
  grep "^RESULT\|^DETS_WRITTEN\|^VERIFY\|^ENGINE_END\|^ENGINE_FIRST\|^S26" $O/logs/$name.log | cut -c1-330
}
# 1. engine golden cases
echo "=== eng_cases $(date '+%F %T')"
V=integ/vectors_n256_s26/vectors_n256/eb10
bash harness/run_py.sh $S/eng_cases.py --cases $V/c000 $V/c001 $V/c002 $V/c003 integ/vectors/eb10/c023 integ/vectors/eb10/c022 \
  --reps 25 --out $O/eng_cases.csv --marker $O/eng_cases_stage.txt > $O/logs/eng_cases.log 2>&1 || step_fail eng_cases
grep "^ENGINE_CASE\|^ENG_CASES\|^STAGE clock" $O/logs/eng_cases.log | cut -c1-300
# 2. YOLO11s gate
echo "=== y11_gate $(date '+%F %T')"
bash harness/run_py.sh $S/gate_py_ref_y11.py $YSEG --images coco/val2017 --ann $A --n 20 --bit $B150 --out $O/ref_y11 \
     > $O/logs/y11_gate_ref.log 2>&1 \
  && launch $B150 $BIN --family y11 $YSEG --eng_mhz 150 --images coco/val2017 --out_dir $O --mode gate --n 20 --conf 0.25 \
     --conf2 0.001 --verify_every 1 --dump_dir $O/dump_y11 --tag y11_gate > $O/logs/y11_gate_cpp.log 2>&1 \
  && bash harness/run_py.sh $S/gate_compare_s26.py --family y11 --ref $O/ref_y11 --cpp $O/dump_y11 --out $O/gate_y11.json \
     > $O/logs/y11_gate_compare.log 2>&1 && GATE_OK=1
if [ $GATE_OK = 1 ]; then
  bash harness/run_py.sh $S/gate_compare_s26.py --family y11 --ref $O/ref_y11 --cpp $O/dump_y11 --selftest 1 \
     --out $O/gate_y11_selftest.json > $O/logs/y11_gate_selftest.log 2>&1 && { echo "SELFTEST did not fail"; GATE_OK=0; }
fi
grep "^GATE_\|rror\|^FATAL\|^REF_\|^ENGINE_FIRST\|^VERIFY\|^GOLDEN" $O/logs/y11_gate_*.log | cut -c1-400
echo "Y11_GATE_OK=$GATE_OK"
# 3-4. YOLO11s runs, only after a passing gate
if [ $GATE_OK = 1 ]; then
  if yrun y11_map $YSEG --mode map --threads 4 --conf 0.001 --max_det 300 --verify_every 25; then
    bash harness/run_py.sh harness/eval_coco.py --mode dets --ann $A --dets $O/dets_y11_map_map.json > $O/logs/score_y11_map.log 2>&1
    grep "^RESULT" $O/logs/score_y11_map.log | cut -c1-400
    for r in 1 2 3 4; do yrun fps_y11_r$r $YSEG --mode fps --n 500 --threads 1,2,4,6,8 || break; done
  fi
fi
# 5. restore
echo "=== restore $(date '+%F %T')"
bash harness/run_py.sh integ/integ_bringup.py restore --tag s26_restore --marker $O/stage_restore.txt \
     --summary $O/summary_restore.json > $O/logs/restore.log 2>&1 || step_fail restore
grep "^STAGE" $O/logs/restore.log | tail -n 2
for j in $O/dets_*_map.json; do [ -f "$j" ] && { md5sum $j >> $O/dets_md5.txt; gzip -f $j; }; done
df -h /home | tail -1
echo "SESSION_B_DONE $(date '+%F %T') out=$O gate=$GATE_OK"
echo "$O" > $S/B_DONE
