#!/bin/bash
# run_b150g.sh -- FPS/W of AMD's yolox-nano on the stock overlay, B150 and B150G (engine clock off and on), with the B150G correctness gates.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: cd /home/ubuntu/yolo26_amd && sudo bash kria_session/b150g/run_b150g.sh
R=/home/ubuntu/yolo26_amd
cd $R || exit 2
S=kria_session/b150g
if ps -eo cmd | grep -E "^python3 (harness|integ|e2e|cpp|kria_session)/|^$R/[^ ]*bench_cpp|run_g13_|run_session|run_b2|run_l3" | grep -v grep > /dev/null; then
  echo "BOARD_BUSY: another board script is running, not started"; echo BUSY > $S/B150G_FAILED; exit 3
fi
rm -f $S/B150G_DONE $S/B150G_FAILED
BIN=$R/kria_session/g13/bench_cpp_g13
B150=integ/overlay/B150/dpu.bit
B150G=integ/overlay/B150G/dpu.bit
STOCK=/home/ubuntu/DPU-PYNQ/build/lib/pynq_dpu/dpu.bit
W=$R/$S/with_engclk.sh
GMD5=$(md5sum < $B150G | cut -c1-32)
B2O=kria_session/b2/out_B2_20261126_2022
GO=kria_session/g13/out_G_20261126_1211
A=coco/annotations/instances_val2017.json
ZX="--family yolox --rgb 0 --xmodel zoo/yolox_nano_pt/yolox_nano_pt.xmodel --prototxt zoo/yolox_nano_pt/yolox_nano_pt.prototxt"
QX=xm/y26s_lky_qat_i512
QSEG="--segA ${QX}_SegA.xmodel --segB ${QX}_SegB.xmodel --segC ${QX}_SegC.xmodel"
O=$S/out_B150G_$(date +%Y%m%d_%H%M); mkdir -p $O/logs
echo "OUT $O  B150G md5 $GMD5"
md5sum $BIN kria_session/g13/bench_cpp_g13.cpp $S/run_b150g.sh $S/gate_zoo_b150g.sh $S/with_engclk.sh $S/engclk $S/engclk.c \
  $S/summarize_b150g.sh kria_session/g13/gate_py_ref_zoo.py kria_session/g13/gate_compare_g13.py kria_session/g13/idle_power_1s.sh \
  cpp/launch.py cpp/compare_json.py integ/overlay/B150G/* integ/overlay/B150/* $STOCK zoo/yolox_nano_pt/yolox_nano_pt.xmodel \
  ${QX}_Seg?.xmodel > $O/md5.txt
{ uname -a; uptime; free -m; df -h /; lscpu | grep -E "Model name|^CPU\(s\)|max MHz|min MHz"; \
  cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>/dev/null; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null; \
  echo "CPU: Arm Cortex-A53, 4 cores, 1.333 GHz (KV260 K26 SOM)"; cat /sys/class/hwmon/hwmon2/name; lsusb; } > $O/env.txt 2>&1
AV=$(df --output=avail -m / | tail -1 | tr -d ' ')
echo "DISK_FREE_MB $AV"
restore() {
  echo "=== restore $(date '+%F %T')"
  bash harness/run_py.sh integ/integ_bringup.py restore --tag b150g_restore --marker $O/stage_restore.txt \
       --summary $O/summary_restore.json > $O/logs/restore.log 2>&1
  grep "^STAGE" $O/logs/restore.log | tail -n 2
}
fail() { echo "B150G_FAILED at $1 $(date '+%F %T')"; restore; echo "$1" > $S/B150G_FAILED; exit 1; }
[ "$AV" -ge 500 ] || fail disk_below_500MB
launch() { local bit=$1; shift; bash harness/run_py.sh cpp/launch.py --bit $bit --fclk0_mhz 100 -- "$@"; }
# brun <label> <bit> <engclk mode: none|on|off|cycle> <tag> <bench_cpp arguments>
brun() {
  local lb=$1 bit=$2 em=$3 tag=$4; shift 4
  echo "=== $tag ($lb, engine clock $em) $(date '+%F %T')"
  if [ $em = none ]; then
    launch $bit $BIN --images coco/val2017 --out_dir $O --tag $tag "$@" > $O/logs/$tag.log 2>&1
  else
    launch $bit /bin/bash $W $em $GMD5 $BIN --images coco/val2017 --out_dir $O --tag $tag "$@" > $O/logs/$tag.log 2>&1
  fi
  local rc=$?
  grep "^ENGCLK\|^RESULT\|^DETS_WRITTEN\|^VERIFY\|^ENGINE_REGS\|^ENGINE_FIRST\|^ENGINE_END\|^POWER_NODE\|^PL_CLOCK" $O/logs/$tag.log | cut -c1-330
  [ $rc = 0 ] || { grep "FATAL\|rror\|MISMATCH\|REFUSED" $O/logs/$tag.log | tail -5; fail $tag; }
}
# ---------------- 1: engine ON ----------------
brun b150gon $B150G on g2_y26s_map --family y26 --eng_mhz 150 $QSEG --mode map --threads 4 --conf 0.001 --max_det 300 --verify_every 25
L=$O/logs/g2_y26s_map.log
[ "$(grep -c '^ENGINE_FIRST_RUN block[12] .*o differ 0 v differ 0 .*CHK equal' $L)" = 2 ] && echo "G2 ENGINE_FIRST_RUN golden equal (2 blocks)" || fail g2_engine_first_run
grep -q "^VERIFY .*: BIT_EXACT" $L && ! grep -q "^VERIFY .*: FAIL" $L && echo "G2 VERIFY BIT_EXACT" || fail g2_verify
M=$(md5sum < $O/dets_g2_y26s_map_map.json | cut -c1-32); echo "G2 dets md5 $M (row 123 / L0: cad2a50c04ba8b9136011871e76773d5)"
md5sum $O/dets_g2_y26s_map_map.json >> $O/dets_md5.txt; gzip -f $O/dets_g2_y26s_map_map.json
[ "$M" = cad2a50c04ba8b9136011871e76773d5 ] && echo "G2 Y26_PATH_BYTE_IDENTICAL" || fail g2_dets_not_identical
brun b150gcyc $B150G cycle g2b_y26s_cycle --family y26 --eng_mhz 150 $QSEG --mode fps --n 200 --threads 4 --verify_every 25
L=$O/logs/g2b_y26s_cycle.log
[ "$(grep -c '^ENGINE_FIRST_RUN block[12] .*o differ 0 v differ 0 .*CHK equal' $L)" = 2 ] && grep -q "^VERIFY .*: BIT_EXACT" $L && \
  ! grep -q "^VERIFY .*: FAIL" $L && echo "G2B OFF_THEN_ON engine golden equal + VERIFY BIT_EXACT" || fail g2b_cycle
echo "G2_PASS $(date '+%F %T')"
# ---------------- 2: engine OFF ----------------
echo "=== g3_gate $(date '+%F %T')"
bash $S/gate_zoo_b150g.sh yolox_nano_pt yolox 0 $O $B150G $GMD5 > $O/logs/g3_gate.log 2>&1
cat $O/logs/g3_gate.log
grep -q "^GATE_ZOO_PASS b150goff_yolox_nano_pt" $O/logs/g3_gate.log || fail g3_gate
brun b150goff $B150G off map_b150goff_yolox_nano_pt $ZX --mode map --threads 4 --conf 0.001 --max_det 300
grep -q "^ENGCLK_OFF_WHOLE_RUN" $O/logs/map_b150goff_yolox_nano_pt.log || fail g3_map_engclk
JG=$O/dets_map_b150goff_yolox_nano_pt_map.json
M=$(md5sum < $JG | cut -c1-32); echo "G3 dets md5 $M (B2 B150 file: $(grep yolox $B2O/dets_md5.txt | cut -c1-32))"
md5sum $JG >> $O/dets_md5.txt
for ref in b150:$B2O/dets_map_b150_yolox_nano_pt_map.json.gz stock:$GO/dets_map_yolox_nano_pt_map.json.gz; do
  echo "=== compare_${ref%%:*}_vs_b150goff $(date '+%F %T')"
  bash harness/run_py.sh cpp/compare_json.py ${ref#*:} $JG 300 > $O/logs/compare_${ref%%:*}_vs_b150goff.log 2>&1
  tail -n 4 $O/logs/compare_${ref%%:*}_vs_b150goff.log | cut -c1-300
  grep -q "only in A 0 | only in B 0 | images identical 5000 of 5000" $O/logs/compare_${ref%%:*}_vs_b150goff.log || fail g3_rows_${ref%%:*}
done
gzip -f $JG
echo "G3_PASS $(date '+%F %T')"
# ---------------- 3: interleaved timing, 4 rounds ----------------
V1="stock:$STOCK:none b150:$B150:none b150goff:$B150G:off b150gon:$B150G:on"
for r in 1 2 3 4; do
  set -- $V1; for k in $(seq 2 $r); do x=$1; shift; set -- "$@" $x; done        # rotate the order by r-1
  for v in "$@"; do
    IFS=: read lb bit em <<< "$v"
    brun $lb $bit $em fps_${lb}_yolox_nano_pt_r$r $ZX --mode fps --n 500 --threads 1,2,4,6,8
  done
done
# ---------------- idle 180 s per variant ----------------
for v in stock:$STOCK:none B150:$B150:none B150G_on:$B150G:on B150G_off:$B150G:off; do
  IFS=: read lb bit em <<< "$v"
  echo "=== idle_$lb $(date '+%F %T')"
  if [ $em = none ]; then
    launch $bit /bin/bash kria_session/g13/idle_power_1s.sh 180 ${lb}_idle $O/idle_power.csv > $O/logs/idle_$lb.log 2>&1 || fail idle_$lb
  else
    launch $bit /bin/bash $W $em $GMD5 /bin/bash kria_session/g13/idle_power_1s.sh 180 ${lb}_idle $O/idle_power.csv > $O/logs/idle_$lb.log 2>&1 || fail idle_$lb
  fi
  grep "^ENGCLK\|^IDLE_POWER\|^PL_CLOCK" $O/logs/idle_$lb.log
done
restore
echo "=== summary $(date '+%F %T')"
bash $S/summarize_b150g.sh $O/bench_cpp.csv | tee $O/summary_b150g.txt
cat $O/idle_power.csv
df -h / | tail -1
echo "SESSION_B150G_DONE $(date '+%F %T') out=$O"
echo "$O" > $S/B150G_DONE
