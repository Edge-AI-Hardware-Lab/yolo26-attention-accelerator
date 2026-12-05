#!/bin/bash
# gate_zoo_b150g.sh -- C++ gate of one AMD zoo model on overlay B150G with the engine clock off, against the Python reference on the stock overlay.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: gate_zoo_b150g.sh <name> <family> <rgb> <out_dir> <B150G bit> <B150G bit md5>
N=$1; FAM=$2; RGB=$3; O=$4; BIT=$5; GMD5=$6
cd /home/ubuntu/yolo26_amd
S=kria_session/g13
BIN=$S/bench_cpp_g13
W=/home/ubuntu/yolo26_amd/kria_session/b150g/with_engclk.sh
STOCK=/home/ubuntu/DPU-PYNQ/build/lib/pynq_dpu/dpu.bit
X=zoo/${N}/${N}.xmodel; P=zoo/${N}/${N}.prototxt
A=coco/annotations/instances_val2017.json
T=b150goff_$N
mkdir -p $O/logs
bash harness/run_py.sh $S/gate_py_ref_zoo.py --family $FAM --rgb $RGB --xmodel $X --prototxt $P --images coco/val2017 --ann $A \
     --n 20 --bit $STOCK --out $O/ref_$T > $O/logs/gate_${T}_ref.log 2>&1 || { echo "GATE_ZOO_FAIL $T ref"; exit 1; }
bash harness/run_py.sh cpp/launch.py --bit $BIT --fclk0_mhz 100 -- /bin/bash $W off $GMD5 /home/ubuntu/yolo26_amd/$BIN \
     --family $FAM --rgb $RGB --xmodel $X --prototxt $P --images coco/val2017 --out_dir $O --mode gate --n 20 --conf 0.25 \
     --conf2 0.001 --dump_dir $O/dump_$T --tag gate_$T > $O/logs/gate_${T}_cpp.log 2>&1 || { echo "GATE_ZOO_FAIL $T cpp"; exit 1; }
grep "^ENGCLK" $O/logs/gate_${T}_cpp.log
bash harness/run_py.sh $S/gate_compare_g13.py --family $FAM --ref $O/ref_$T --cpp $O/dump_$T --out $O/gate_$T.json \
     > $O/logs/gate_${T}_compare.log 2>&1; G=$?
bash harness/run_py.sh $S/gate_compare_g13.py --family $FAM --ref $O/ref_$T --cpp $O/dump_$T --selftest 1 \
     --out $O/gate_${T}_selftest.json > $O/logs/gate_${T}_selftest.log 2>&1 && { echo "GATE_ZOO_FAIL $T selftest_did_not_fail"; exit 1; }
grep "^GATE_CPP" $O/logs/gate_${T}_selftest.log | sed 's/^/SELFTEST /' | cut -c1-200
grep "^GATE_TENSOR\|^GATE_DETS\|^GATE_CPP" $O/logs/gate_${T}_compare.log | cut -c1-330
[ $G = 0 ] && echo "GATE_ZOO_PASS $T" || echo "GATE_ZOO_FAIL $T"
