#!/bin/bash
# run_g13_F2.sh -- Board run F: attention time per block and end-to-end accuracy and timing of YOLO26s with NEON and OpenBLAS CPU attention against the engine.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: cd /home/ubuntu/yolo26_amd && sudo bash kria_session/g13/run_g13_F2.sh
R=/home/ubuntu/yolo26_amd
cd $R || exit 2
S=kria_session/g13
if ps -eo cmd | grep -E "^python3 (harness|integ|e2e|cpp)/|^$R/[^ ]*bench_cpp" > /dev/null; then
  echo "BOARD_BUSY: another board script is running, not started"; echo BUSY > $S/F2_FAILED; exit 3
fi
rm -f $S/F2_DONE $S/F2_FAILED
BIN=$R/$S/bench_cpp_g13
B150=integ/overlay/B150/dpu.bit
STOCK=/home/ubuntu/DPU-PYNQ/build/lib/pynq_dpu/dpu.bit
A=coco/annotations/instances_val2017.json
O=$S/out_F2_$(date +%Y%m%d_%H%M); mkdir -p $O/logs
echo "OUT $O"
QX=xm/y26s_lky_qat_i512
QSEG="--segA ${QX}_SegA.xmodel --segB ${QX}_SegB.xmodel --segC ${QX}_SegC.xmodel"
md5sum $BIN $S/bench_cpp_g13.cpp $S/exp_lut.h ${QX}_Seg?.xmodel $B150 $STOCK $S/idle_power_1s.sh \
  /usr/local/share/pynq-venv/lib/python3.10/site-packages/numpy.libs/libopenblas64_p-r0-17488984.3.23.dev.so > $O/md5.txt
uname -a > $O/env.txt; lscpu | grep -E "Model name|MHz" >> $O/env.txt; cat /sys/class/hwmon/hwmon2/name >> $O/env.txt; lsusb >> $O/env.txt
uptime >> $O/env.txt; free -m >> $O/env.txt
fail() { echo "F2_FAILED at $1 $(date '+%F %T')"; echo "$1" > $S/F2_FAILED; exit 1; }
launch() { local bit=$1; shift; bash harness/run_py.sh cpp/launch.py --bit $bit --fclk0_mhz 100 -- "$@"; }
yrun() {  # <name> <bench_cpp arguments>
  local name=$1; shift
  echo "=== $name $(date '+%F %T')"
  launch $B150 $BIN --family y26 --eng_mhz 150 --images coco/val2017 --out_dir $O --tag $name $QSEG "$@" > $O/logs/$name.log 2>&1 \
    || { grep "FATAL\|rror\|MISMATCH" $O/logs/$name.log | tail -5; fail $name; }
  grep "^RESULT\|^DETS_WRITTEN\|^VERIFY\|^ENGINE_END\|^CPU_ATTN\|^ATTN\|^G13\|^BLAS \|^V_EXPF\|^POWER_NODE" $O/logs/$name.log | cut -c1-330
}
# 0. idle power at the start: measured in run F (not repeated)
# 1
yrun attnbench --mode attnbench --reps 50 --reps_scalar 5 --reps_eng 200 --attn_threads_list 1,2,4
grep -q "^ATTNBENCH PASS" $O/logs/attnbench.log || fail attnbench_not_pass
# 2
yrun neon_map --attn neon --attn_threads 1 --mode map --threads 4 --conf 0.001 --max_det 300 --verify_every 25
M=$(md5sum < $O/dets_neon_map_map.json | cut -c1-32); echo "NEON_MAP md5 $M (engine run of row 123: cad2a50c04ba8b9136011871e76773d5)"
[ "$M" = cad2a50c04ba8b9136011871e76773d5 ] && echo "NEON_MAP BYTE_IDENTICAL to the engine run" || fail neon_map_not_identical
# 3
yrun blas_map --attn blas --attn_threads 1 --mode map --threads 4 --conf 0.001 --max_det 300 --verify_every 25
# 4
for r in 1 2 3 4; do
  yrun fps_eng_r$r --mode fps --n 500 --threads 1,2,4,6,8
  yrun fps_neon1_r$r --attn neon --attn_threads 1 --mode fps --n 500 --threads 1,2,4,6,8
  yrun fps_neon4_r$r --attn neon --attn_threads 4 --mode fps --n 500 --threads 1,2,4,6,8
  yrun fps_blas1_r$r --attn blas --attn_threads 1 --mode fps --n 500 --threads 1,2,4,6,8
done
# 5
echo "=== score_blas_map $(date '+%F %T')"
bash harness/run_py.sh harness/eval_coco.py --mode dets --ann $A --dets $O/dets_blas_map_map.json > $O/logs/score_blas_map.log 2>&1 || fail score_blas
grep "^RESULT" $O/logs/score_blas_map.log | cut -c1-400
for j in $O/dets_*_map.json; do md5sum $j >> $O/dets_md5.txt; gzip -f $j; done
df -h / | tail -1
echo "SESSION_F2_DONE $(date '+%F %T') out=$O"
echo "$O" > $S/F2_DONE
