#!/bin/bash
# run_l3.sh -- Board run of the YOLO26l split model on overlay B150: regression, C++ gate, timing and accuracy with bench_cpp_l3.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: SEGA=... SEGB1=... SEGB2=... SEGC=... TAG=... bash kria_session/b1l/run_l3.sh
R=/home/ubuntu/yolo26_amd
cd $R || exit 2
S=kria_session/b1l
: "${SEGA:?}" "${SEGB1:?}" "${SEGB2:?}" "${SEGC:?}"; TAG=${TAG:-y26l}
if ps -eo cmd | grep -E "^python3 (harness|integ|e2e|cpp|kria_session)/|^$R/[^ ]*bench_cpp" > /dev/null; then
  echo "BOARD_BUSY: another board script is running, not started"; echo BUSY > $S/L3_FAILED; exit 3
fi
rm -f $S/L3_DONE $S/L3_FAILED
BIN=$R/$S/bench_cpp_l3
B150=integ/overlay/B150/dpu.bit
A=coco/annotations/instances_val2017.json
O=$S/out_L3_$(date +%Y%m%d_%H%M); mkdir -p $O/logs
echo "OUT $O"
LSEG="--segA $SEGA --segB1 $SEGB1 --segB2 $SEGB2 --segC $SEGC"
QX=xm/y26s_lky_qat_i512
QSEG="--segA ${QX}_SegA.xmodel --segB ${QX}_SegB.xmodel --segC ${QX}_SegC.xmodel"
md5sum $BIN $S/bench_cpp_l3.cpp $S/exp_lut.h $S/gate_py_ref_l3.py $S/gate_compare_l3.py $SEGA $SEGB1 $SEGB2 $SEGC ${QX}_Seg?.xmodel $B150 > $O/md5.txt
uname -a > $O/env.txt; lscpu | grep -E "Model name|MHz" >> $O/env.txt; uptime >> $O/env.txt; free -m >> $O/env.txt
fail() { echo "L3_FAILED at $1 $(date '+%F %T')"; echo "$1" > $S/L3_FAILED; exit 1; }
launch() { local bit=$1; shift; bash harness/run_py.sh cpp/launch.py --bit $bit --fclk0_mhz 100 -- "$@"; }
crun() {  # <name> <family> <bench_cpp arguments>
  local name=$1 fam=$2; shift 2
  echo "=== $name $(date '+%F %T')"
  launch $B150 $BIN --family $fam --eng_mhz 150 --images coco/val2017 --out_dir $O --tag $name "$@" > $O/logs/$name.log 2>&1 \
    || { grep "FATAL\|rror\|MISMATCH" $O/logs/$name.log | tail -5; fail $name; }
  grep "^RESULT\|^DETS_WRITTEN\|^VERIFY\|^ENGINE_END\|^ENGINE_FIRST\|^GLUE\|^S26\|^POWER_NODE" $O/logs/$name.log | cut -c1-330
}
# L0
crun l0_y26s_map y26 $QSEG --mode map --threads 4 --conf 0.001 --max_det 300
M=$(md5sum < $O/dets_l0_y26s_map_map.json | cut -c1-32); echo "L0 md5 $M (row 123 engine run: cad2a50c04ba8b9136011871e76773d5)"
[ "$M" = cad2a50c04ba8b9136011871e76773d5 ] && echo "L0 Y26_PATH_BYTE_IDENTICAL" || fail l0_not_identical
# L1
echo "=== l1_ref $(date '+%F %T')"
bash harness/run_py.sh $S/gate_py_ref_l3.py $LSEG --bit $B150 --images coco/val2017 --ann $A --n 20 --out $O/gate_ref \
  > $O/logs/l1_ref.log 2>&1 || fail l1_ref
grep "^REF_ENGINE_VS_PYTHON_GOLDEN\|^REF_DONE" $O/logs/l1_ref.log
crun l1_cpp y26l $LSEG --mode gate --n 20 --conf 0.25 --conf2 0.001 --max_det 300 --dump_dir $O/gate_cpp
bash harness/run_py.sh $S/gate_compare_l3.py --family y26l --ref $O/gate_ref --cpp $O/gate_cpp --out $O/gate_l3.json \
  > $O/logs/l1_compare.log 2>&1; GC=$?
grep "^GATE_TENSOR\|^GATE_CHK\|^GATE_DETS\|^GATE_CPP" $O/logs/l1_compare.log
bash harness/run_py.sh $S/gate_compare_l3.py --family y26l --ref $O/gate_ref --cpp $O/gate_cpp --out $O/gate_l3_selftest.json --selftest 1 \
  > $O/logs/l1_selftest.log 2>&1; GS=$?
grep "^GATE_CPP" $O/logs/l1_selftest.log
[ $GC = 0 ] || fail l1_gate
[ $GS != 0 ] || fail l1_selftest_passed_but_must_fail
echo "L1 GATE PASS (20 images), selftest FAILS as it must"
# L2
for r in 1 2 3 4; do
  crun fps_${TAG}_124_r$r y26l $LSEG --mode fps --n 500 --threads 1,2,4
  echo "=== fps_${TAG}_6_r$r $(date '+%F %T')"
  timeout 300 bash -c "$(declare -f launch); launch $B150 $BIN --family y26l --eng_mhz 150 --images coco/val2017 --out_dir $O \
    --tag fps_${TAG}_6_r$r $LSEG --mode fps --n 500 --threads 6" > $O/logs/fps_${TAG}_6_r$r.log 2>&1 || fail fps_6_r$r
  grep "^RESULT\|^ENGINE_END" $O/logs/fps_${TAG}_6_r$r.log | cut -c1-330
done
# L3
crun map_${TAG} y26l $LSEG --mode map --threads 4 --conf 0.001 --max_det 300 --verify_every 25
echo "=== score_map $(date '+%F %T')"
bash harness/run_py.sh harness/eval_coco.py --mode dets --ann $A --dets $O/dets_map_${TAG}_map.json > $O/logs/score_map.log 2>&1 || fail score_map
grep "^RESULT" $O/logs/score_map.log | cut -c1-400
for j in $O/dets_*_map.json; do md5sum $j >> $O/dets_md5.txt; gzip -f $j; done
echo "SESSION_L3_DONE $(date '+%F %T') out=$O"
echo "$O" > $S/L3_DONE
