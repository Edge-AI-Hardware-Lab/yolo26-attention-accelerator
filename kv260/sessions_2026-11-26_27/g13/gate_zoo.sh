#!/bin/bash
# gate_zoo.sh -- C++ gate of one AMD zoo model on the stock overlay against the Python reference pipeline.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: gate_zoo.sh <name> <family> <rgb> <out_dir>
N=$1; FAM=$2; RGB=$3; O=$4
cd /home/ubuntu/yolo26_amd
S=kria_session/g13
BIN=$S/bench_cpp_g13
STOCK=/home/ubuntu/DPU-PYNQ/build/lib/pynq_dpu/dpu.bit
X=zoo/${N}/${N}.xmodel; P=zoo/${N}/${N}.prototxt
A=coco/annotations/instances_val2017.json
mkdir -p $O/logs
bash harness/run_py.sh $S/gate_py_ref_zoo.py --family $FAM --rgb $RGB --xmodel $X --prototxt $P --images coco/val2017 --ann $A \
     --n 20 --bit $STOCK --out $O/ref_$N > $O/logs/gate_${N}_ref.log 2>&1 || { echo "GATE_ZOO_FAIL $N ref"; exit 1; }
bash harness/run_py.sh cpp/launch.py --bit $STOCK --fclk0_mhz 100 -- /home/ubuntu/yolo26_amd/$BIN --family $FAM --rgb $RGB \
     --xmodel $X --prototxt $P --images coco/val2017 --out_dir $O --mode gate --n 20 --conf 0.25 --conf2 0.001 \
     --dump_dir $O/dump_$N --tag gate_$N > $O/logs/gate_${N}_cpp.log 2>&1 || { echo "GATE_ZOO_FAIL $N cpp"; exit 1; }
bash harness/run_py.sh $S/gate_compare_g13.py --family $FAM --ref $O/ref_$N --cpp $O/dump_$N --out $O/gate_$N.json \
     > $O/logs/gate_${N}_compare.log 2>&1; G=$?
bash harness/run_py.sh $S/gate_compare_g13.py --family $FAM --ref $O/ref_$N --cpp $O/dump_$N --selftest 1 \
     --out $O/gate_${N}_selftest.json > $O/logs/gate_${N}_selftest.log 2>&1 && { echo "GATE_ZOO_FAIL $N selftest_did_not_fail"; exit 1; }
grep "^GATE_TENSOR\|^GATE_DETS\|^GATE_CPP" $O/logs/gate_${N}_compare.log | cut -c1-330
[ $G = 0 ] && rm -rf $O/ref_$N $O/dump_$N   # PASS: per-image tensor dumps (regenerable inputs of the comparison; the JSON keeps every count); FAIL: kept
[ $G = 0 ] && echo "GATE_ZOO_PASS $N" || echo "GATE_ZOO_FAIL $N"
