#!/bin/bash
# gate_demo.sh -- Correctness gate of the demo: its detections on the first 20 val2017 images must be byte-identical to those of the benchmark program at conf 0.25 and 0.001.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: cd /home/ubuntu/yolo26_amd && sudo bash demo/camera_cpp/gate_demo.sh
R=/home/ubuntu/yolo26_amd
cd $R || exit 2
D=demo/camera_cpp
O=$D/gate_$(date +%Y%m%d_%H%M); mkdir -p $O/logs
BENCH=${BENCH:-$R/kria_session/g13/bench_cpp_g13}   # or examples/cpp/build/yolo26_bench (same source, built by examples/cpp/build.sh)
DEMO=$R/$D/camera_demo
B150=integ/overlay/B150/dpu.bit
QX=xm/y26s_lky_qat_i512
QSEG="--segA ${QX}_SegA.xmodel --segB ${QX}_SegB.xmodel --segC ${QX}_SegC.xmodel"
md5sum $BENCH $DEMO $D/camera_demo.cpp $D/bench_cpp_g13.cpp ${QX}_Seg?.xmodel $B150 > $O/md5.txt
launch() { bash harness/run_py.sh cpp/launch.py --bit $B150 --fclk0_mhz 100 -- "$@"; }
fail() { echo "GATE_DEMO_FAIL $1"; exit 1; }
for c in 0.25 0.001; do
  t=${c/./p}
  launch $BENCH --family y26 --eng_mhz 150 --images coco/val2017 --out_dir $O --tag bench_c$t $QSEG \
         --mode map --limit 20 --threads 1 --conf $c --max_det 300 > $O/logs/bench_c$t.log 2>&1 || fail bench_c$t
  launch $DEMO --input files --images coco/val2017 --n 20 --threads 4 --conf $c --max_det 300 --eng_mhz 150 $QSEG \
         --dets_json $O/demo_c$t.json --annot_first $O/demo_first_c$t.jpg > $O/logs/demo_c$t.log 2>&1 || fail demo_c$t
  grep "^DETS_WRITTEN" $O/logs/bench_c$t.log; grep "^DEMO_DETS\|^DEMO_RESULT" $O/logs/demo_c$t.log | cut -c1-250
  if cmp -s $O/dets_bench_c${t}_map.json $O/demo_c$t.json; then
    echo "GATE_DETS conf $c IDENTICAL bench $(md5sum < $O/dets_bench_c${t}_map.json | cut -c1-32) demo $(md5sum < $O/demo_c$t.json | cut -c1-32)"
  else
    echo "GATE_DETS conf $c DIFFERENT"; fail dets_c$t
  fi
done
cmp -s $O/demo_c0p25.json $O/dets_bench_c0p001_map.json && fail selftest_did_not_differ
echo "GATE_SELFTEST demo conf 0.25 vs bench conf 0.001: differ (the comparison can fail)"
echo "GATE_DEMO_PASS out=$O"
