#!/bin/bash
# run_s26_A.sh -- Board run A: idle power, engine alone, regression of bench_cpp_s26, CPU attention against the engine and timing for YOLO26s on overlay B150.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: cd /home/ubuntu/yolo26_amd && sudo bash kria_session/s26/run_s26_A.sh
R=/home/ubuntu/yolo26_amd
cd $R || exit 2
S=kria_session/s26
if ps -eo cmd | grep -E "^python3 (harness|integ|e2e|cpp)/|^$R/(cpp|dbg_hang)/bench_cpp" > /dev/null; then
  echo "BOARD_BUSY: another board script is running, not started"; echo BUSY > $S/A_FAILED; exit 3
fi
rm -f $S/A_DONE $S/A_FAILED
BIN=$R/cpp/bench_cpp_s26
B150=integ/overlay/B150/dpu.bit
STOCK=/home/ubuntu/DPU-PYNQ/build/lib/pynq_dpu/dpu.bit
A=coco/annotations/instances_val2017.json
O=$S/out_A_$(date +%Y%m%d_%H%M); mkdir -p $O/logs
echo "OUT $O"
QX=xm/y26s_lky_qat_i512; PX=xm/y26s_lky_e100_i512_at512
QSEG="--segA ${QX}_SegA.xmodel --segB ${QX}_SegB.xmodel --segC ${QX}_SegC.xmodel"
PSEG="--segA ${PX}_SegA.xmodel --segB ${PX}_SegB.xmodel --segC ${PX}_SegC.xmodel"
md5sum $BIN cpp/bench_cpp_s26.cpp cpp/exp_lut.h ${QX}_Seg?.xmodel ${PX}_Seg?.xmodel $B150 $STOCK > $O/md5.txt
uname -a > $O/env.txt; lscpu | grep -E "Model name|MHz" >> $O/env.txt; cat /sys/class/hwmon/hwmon2/name >> $O/env.txt
lsusb >> $O/env.txt
fail() { echo "A_FAILED at $1 $(date '+%F %T')"; echo "$1" > $S/A_FAILED; exit 1; }
launch() { local bit=$1; shift; bash harness/run_py.sh cpp/launch.py --bit $bit --fclk0_mhz 100 -- "$@"; }
yrun() {  # <name> <bench_cpp arguments>
  local name=$1; shift
  echo "=== $name $(date '+%F %T')"
  launch $B150 $BIN --family y26 --eng_mhz 150 --images coco/val2017 --out_dir $O --tag $name "$@" > $O/logs/$name.log 2>&1 \
    || { grep "FATAL\|rror" $O/logs/$name.log | tail -5; fail $name; }
  grep "^RESULT\|^ENG_\|^DETS_WRITTEN\|^VERIFY\|^ENGINE_END\|^CPU_ATTN\|^ENGINE_FIRST" $O/logs/$name.log | cut -c1-330
}
score() {  # <tag>
  local j=$O/dets_$1_map.json
  bash harness/run_py.sh harness/eval_coco.py --mode dets --ann $A --dets $j > $O/logs/score_$1.log 2>&1
  grep "^RESULT" $O/logs/score_$1.log | cut -c1-400
}
# 1. idle power
for L in B150_idle_start:$B150 stock_idle_start:$STOCK B150_idle_start2:$B150; do
  echo "=== ${L%%:*} $(date '+%F %T')"
  launch ${L#*:} /bin/bash $S/idle_power.sh 60 ${L%%:*} $O/idle_power.csv > $O/logs/${L%%:*}.log 2>&1 || fail ${L%%:*}
  grep "^IDLE_POWER\|^PL_CLOCK" $O/logs/${L%%:*}.log
done
# 2. engine alone
yrun eng_b1 $QSEG --mode eng --eng_block 1 --eng_secs 60
yrun eng_b2 $QSEG --mode eng --eng_block 2 --eng_secs 60
# 3. regression (new binary, engine path, PTQ model of the reference run)
yrun reg_ptq $PSEG --mode map --threads 4 --conf 0.001 --max_det 300 --verify_every 25
M=$(md5sum < $O/dets_reg_ptq_map.json | cut -c1-32); echo "REG_PTQ md5 $M (rec1 68fae69b72d34fef47cf125e952fa15f)"
[ "$M" = 68fae69b72d34fef47cf125e952fa15f ] || fail reg_ptq_md5
# 4. CPU attention, full val
yrun cpuattn_qat $QSEG --attn cpu --mode map --threads 4 --conf 0.001 --max_det 300 --verify_every 25
M=$(md5sum < $O/dets_cpuattn_qat_map.json | cut -c1-32); echo "CPUATTN_QAT md5 $M (engine run of row 123: cad2a50c04ba8b9136011871e76773d5)"
[ "$M" = cad2a50c04ba8b9136011871e76773d5 ] && echo "CPUATTN_QAT BYTE_IDENTICAL to the engine run" || echo "CPUATTN_QAT DIFFERENT from the engine run"
score cpuattn_qat
score reg_ptq
# 5. timing
for r in 1 2 3 4; do
  yrun fps_eng_qat_r$r $QSEG --mode fps --n 500 --threads 1,2,4,6,8
  yrun fps_cpu_qat_r$r $QSEG --attn cpu --mode fps --n 500 --threads 1,2,4,6,8
done
# 6. compress the detection files (md5 of the JSON kept first)
for j in $O/dets_*_map.json; do md5sum $j >> $O/dets_md5.txt; gzip -f $j; done
df -h /home | tail -1
echo "SESSION_A_DONE $(date '+%F %T') out=$O"
echo "$O" > $S/A_DONE
