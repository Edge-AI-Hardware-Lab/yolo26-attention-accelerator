#!/bin/bash
# run_s26_D.sh -- Board run D: accuracy and timing (at most 6 threads) of the concat-fixed YOLO26m on overlay B150, with memory and temperature logging.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: cd /home/ubuntu/yolo26_amd && sudo bash kria_session/s26/run_s26_D.sh
R=/home/ubuntu/yolo26_amd
cd $R || exit 2
S=kria_session/s26
rm -f $S/D_DONE $S/D_FAILED
for i in $(seq 1 720); do
  [ -f $S/C_DONE ] && break
  [ -f $S/C_FAILED ] && { echo "PART_C_FAILED ($(cat $S/C_FAILED)): part D not run"; echo C_FAILED > $S/D_FAILED; exit 1; }
  sleep 30
done
[ -f $S/C_DONE ] || { echo "PART_C not done after 6 h"; echo C_TIMEOUT > $S/D_FAILED; exit 1; }
if ps -eo cmd | grep -E "^python3 (harness|integ|e2e|cpp)/|^$R/(cpp|dbg_hang)/bench_cpp" > /dev/null; then
  echo "BOARD_BUSY"; echo BUSY > $S/D_FAILED; exit 3
fi
BIN=$R/cpp/bench_cpp_s26
B150=integ/overlay/B150/dpu.bit
A=coco/annotations/instances_val2017.json
O=$S/out_D_$(date +%Y%m%d_%H%M); mkdir -p $O/logs
echo "OUT $O"
MX=xm/y26m_lky_qat_i512_cfx
MSEG="--segA ${MX}_SegA.xmodel --segB ${MX}_SegB.xmodel --segC ${MX}_SegC.xmodel"
md5sum $BIN ${MX}_Seg?.xmodel > $O/md5.txt; cat $O/md5.txt
# system monitor: CmaFree / CmaTotal (kB), MemAvailable (kB), AMS temperatures (m degC), every 10 s, synced to disk
( echo "date,cma_free_kB,cma_total_kB,mem_avail_kB,temp1_mC,temp2_mC,temp3_mC"
  while true; do
    echo "$(date '+%F %T'),$(awk '/CmaFree/{print $2}' /proc/meminfo),$(awk '/CmaTotal/{print $2}' /proc/meminfo),$(awk '/MemAvailable/{print $2}' /proc/meminfo),$(cat /sys/class/hwmon/hwmon0/temp1_input 2>/dev/null),$(cat /sys/class/hwmon/hwmon0/temp2_input 2>/dev/null),$(cat /sys/class/hwmon/hwmon0/temp3_input 2>/dev/null)"
    sync; sleep 10
  done ) > $O/sysmon.csv 2>&1 &
MON=$!
echo $MON > $O/sysmon.pid
stop_mon() { kill $MON 2>/dev/null; }
fail() { echo "D_FAILED at $1 $(date '+%F %T')"; echo "$1" > $S/D_FAILED; stop_mon; for j in $O/dets_*_map.json; do [ -f "$j" ] && { md5sum $j >> $O/dets_md5.txt; gzip -f $j; }; done; exit 1; }
launch() { local bit=$1; shift; bash harness/run_py.sh cpp/launch.py --bit $bit --fclk0_mhz 100 -- "$@"; }
run() {  # <name> <bench_cpp arguments>
  local name=$1; shift
  echo "=== $name $(date '+%F %T') $(tail -n 1 $O/sysmon.csv)"
  launch $B150 $BIN --family y26 --eng_mhz 150 --images coco/val2017 --out_dir $O --tag $name "$@" > $O/logs/$name.log 2>&1 \
    || { grep "FATAL\|rror\|timeout" $O/logs/$name.log | tail -5; fail $name; }
  grep "^RESULT\|^DETS_WRITTEN\|^VERIFY\|^ENGINE_END\|^ENGINE_FIRST" $O/logs/$name.log | cut -c1-330
}
run y26m_cfx_map $MSEG --mode map --threads 4 --conf 0.001 --max_det 300 --verify_every 25
bash harness/run_py.sh harness/eval_coco.py --mode dets --ann $A --dets $O/dets_y26m_cfx_map_map.json > $O/logs/score_y26m_cfx_map.log 2>&1
grep "^RESULT" $O/logs/score_y26m_cfx_map.log | cut -c1-400
for r in 1 2 3 4; do run fps_y26m_cfx_r$r $MSEG --mode fps --n 500 --threads 1,2,4,6; done
stop_mon
echo "=== restore $(date '+%F %T')"
bash harness/run_py.sh integ/integ_bringup.py restore --tag s26D_restore --marker $O/stage_restore.txt \
     --summary $O/summary_restore.json > $O/logs/restore.log 2>&1
grep "^STAGE" $O/logs/restore.log | tail -n 2
for j in $O/dets_*_map.json; do [ -f "$j" ] && { md5sum $j >> $O/dets_md5.txt; gzip -f $j; }; done
awk -F, 'NR>1{if(min==""||$2<min)min=$2; if($5>mx)mx=$5} END{print "SYSMON min CmaFree kB", min, "max temp1 mC", mx}' $O/sysmon.csv
echo "SESSION_D_DONE $(date '+%F %T') out=$O"
echo "$O" > $S/D_DONE
