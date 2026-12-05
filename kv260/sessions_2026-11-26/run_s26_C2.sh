#!/bin/bash
# run_s26_C2.sh -- Board run C: accuracy and timing of the concat-fixed YOLO26n and the approximated-attention YOLO26s on overlay B150.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: cd /home/ubuntu/yolo26_amd && sudo bash kria_session/s26/run_s26_C2.sh
R=/home/ubuntu/yolo26_amd
cd $R || exit 2
S=kria_session/s26
rm -f $S/C_DONE $S/C_FAILED  # (C2)
for i in $(seq 1 720); do
  [ -f $S/B_DONE ] && break
  [ -f $S/B_FAILED ] && { echo "PART_B_FAILED ($(cat $S/B_FAILED)): part C not run"; echo B_FAILED > $S/C_FAILED; exit 1; }
  sleep 30
done
[ -f $S/B_DONE ] || { echo "PART_B not done after 6 h"; echo B_TIMEOUT > $S/C_FAILED; exit 1; }
if ps -eo cmd | grep -E "^python3 (harness|integ|e2e|cpp)/|^$R/(cpp|dbg_hang)/bench_cpp" > /dev/null; then
  echo "BOARD_BUSY"; echo BUSY > $S/C_FAILED; exit 3
fi
BIN=$R/cpp/bench_cpp_s26
B150=integ/overlay/B150/dpu.bit
A=coco/annotations/instances_val2017.json
O=$S/out_C_$(date +%Y%m%d_%H%M); mkdir -p $O/logs
echo "OUT $O"
NX=xm/y26n_lky_qat_i640_cfx; MX=xm/y26m_lky_qat_i512_cfx; FX=xm/y26sa_lky_qat_i512_cfx_Full.xmodel
NSEG="--segA ${NX}_SegA.xmodel --segB ${NX}_SegB.xmodel --segC ${NX}_SegC.xmodel"
MSEG="--segA ${MX}_SegA.xmodel --segB ${MX}_SegB.xmodel --segC ${MX}_SegC.xmodel"
md5sum $BIN ${NX}_Seg?.xmodel ${MX}_Seg?.xmodel $FX $S/gate_py_ref_y26f.py $S/gate_compare_s26.py > $O/md5.txt
cat $O/md5.txt
fail() { echo "C_FAILED at $1 $(date '+%F %T')"; echo "$1" > $S/C_FAILED; for j in $O/dets_*_map.json; do [ -f "$j" ] && { md5sum $j >> $O/dets_md5.txt; gzip -f $j; }; done; exit 1; }
launch() { local bit=$1; shift; bash harness/run_py.sh cpp/launch.py --bit $bit --fclk0_mhz 100 -- "$@"; }
run() {  # <name> <family> <bench_cpp arguments>
  local name=$1 fam=$2; shift 2
  echo "=== $name $(date '+%F %T')"
  launch $B150 $BIN --family $fam --eng_mhz 150 --images coco/val2017 --out_dir $O --tag $name "$@" > $O/logs/$name.log 2>&1 \
    || { grep "FATAL\|rror\|timeout" $O/logs/$name.log | tail -5; fail $name; }
  grep "^RESULT\|^DETS_WRITTEN\|^VERIFY\|^ENGINE_END\|^ENGINE_FIRST" $O/logs/$name.log | cut -c1-330
}
score() {
  bash harness/run_py.sh harness/eval_coco.py --mode dets --ann $A --dets $O/dets_$1_map.json > $O/logs/score_$1.log 2>&1
  grep "^RESULT" $O/logs/score_$1.log | cut -c1-400
}
MAP="--mode map --threads 4 --conf 0.001 --max_det 300"
FPS="--mode fps --n 500 --threads 1,2,4,6,8"
# YOLO26n and YOLO26m: maps
run y26n_cfx_map y26 $NSEG $MAP --verify_every 25; score y26n_cfx_map
# approximated attention: gate
SA=0
echo "=== y26sa_gate $(date '+%F %T')"
bash harness/run_py.sh $S/gate_py_ref_y26f.py --xmodel $FX --images coco/val2017 --ann $A --n 20 --bit $B150 --out $O/ref_sa \
     > $O/logs/sa_gate_ref.log 2>&1 \
  && launch $B150 $BIN --family y26f --xmodel $FX --images coco/val2017 --out_dir $O --mode gate --n 20 --conf 0.25 --conf2 0.001 \
     --dump_dir $O/dump_sa --tag y26sa_gate > $O/logs/sa_gate_cpp.log 2>&1 \
  && bash harness/run_py.sh $S/gate_compare_s26.py --family y26f --ref $O/ref_sa --cpp $O/dump_sa --out $O/gate_y26sa.json \
     > $O/logs/sa_gate_compare.log 2>&1 && SA=1
if [ $SA = 1 ]; then
  bash harness/run_py.sh $S/gate_compare_s26.py --family y26f --ref $O/ref_sa --cpp $O/dump_sa --selftest 1 \
     --out $O/gate_y26sa_selftest.json > $O/logs/sa_gate_selftest.log 2>&1 && { echo "SELFTEST did not fail"; SA=0; }
fi
grep "^GATE_\|rror\|^FATAL\|^REF_" $O/logs/sa_gate_*.log | cut -c1-400
echo "SA_GATE_OK=$SA"
if [ $SA = 1 ]; then run y26sa_cfx_map y26f --xmodel $FX $MAP; score y26sa_cfx_map; fi
# timing rounds
for r in 1 2 3 4; do
  run fps_y26n_cfx_r$r y26 $NSEG $FPS
  [ $SA = 1 ] && run fps_y26sa_cfx_r$r y26f --xmodel $FX $FPS
done
echo "=== restore $(date '+%F %T')"
bash harness/run_py.sh integ/integ_bringup.py restore --tag s26C_restore --marker $O/stage_restore.txt \
     --summary $O/summary_restore.json > $O/logs/restore.log 2>&1
grep "^STAGE" $O/logs/restore.log | tail -n 2
for j in $O/dets_*_map.json; do [ -f "$j" ] && { md5sum $j >> $O/dets_md5.txt; gzip -f $j; }; done
df -h /home | tail -1
echo "SESSION_C_DONE $(date '+%F %T') out=$O sa_gate=$SA"
echo "$O" > $S/C_DONE
