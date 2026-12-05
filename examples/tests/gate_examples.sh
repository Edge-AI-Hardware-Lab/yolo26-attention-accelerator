#!/bin/bash
# gate_examples.sh -- Board tests of the examples: compares the detections of examples 1 to 6 with those of the benchmark program.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: sudo bash tests/gate_examples.sh <step> [<step> ...]
source "$(dirname "$0")/../common/kv260_env.sh"
need_root "$@"
COCO=${COCO:-$YOLO26_HOME/coco}
G13=$YOLO26_HOME/kria_session/g13/bench_cpp_g13
L3=$YOLO26_HOME/kria_session/b1l/bench_cpp_l3
T=$EX/tests
O=${O:-$T/out_$(date +%Y%m%d)}; mkdir -p $O/logs
CMP="python3 $T/compare_dets.py"
pynq_env
segs() {  # <model> -> bench arguments of that model (models.txt)
  local line fam
  line=$(grep -v "^#" $EX/common/models.txt | awk -v m="$1" '$1 == m')
  fam=$(echo "$line" | awk '{print $2}')
  set -- $(echo "$line" | awk '{for (i = 4; i <= NF; i++) print $i}')
  case "$fam" in
    y26)  echo "--family y26 --segA $MODELS_DIR/$1 --segB $MODELS_DIR/$2 --segC $MODELS_DIR/$3";;
    y11)  echo "--family y11 --segA $MODELS_DIR/$1 --segB $MODELS_DIR/$2";;
    y26l) echo "--family y26l --segA $MODELS_DIR/$1 --segB1 $MODELS_DIR/$2 --segB2 $MODELS_DIR/$3 --segC $MODELS_DIR/$4";;
  esac
}
bench() {  # <binary> <tag> <model> <conf> [extra bench options]
  local bin=$1 tag=$2 model=$3 conf=$4; shift 4
  python3 $EX/common/launch.py --bit $OVERLAY --fclk0_mhz 100 -- $bin $(segs $model) --eng_mhz $ENGINE_MHZ --images $COCO/val2017 \
      --out_dir $O --tag $tag --mode map --limit 20 --threads 1 --conf $conf --max_det 300 "$@" > $O/logs/$tag.log 2>&1 || { echo "STEP_FAIL bench $tag"; return 1; }
  grep "^DETS_WRITTEN" $O/logs/$tag.log
}
restore() { python3 $EX/common/restore_stock_overlay.py $STOCK_OVERLAY > $O/logs/restore_$1.log 2>&1; tail -1 $O/logs/restore_$1.log; }
fail() { echo "GATE_FAIL $1"; restore fail_$1; exit 1; }

for step in "$@"; do
echo "===== $step $(date '+%F %T')"
case $step in
prep)
  mkdir -p $T/val20
  ls $COCO/val2017 | grep "\.jpg$" | sort | head -20 | while read f; do ln -sf $COCO/val2017/$f $T/val20/$f; done
  ls $T/val20 | wc -l
  [ -f $T/test_clip.mp4 ] || /usr/bin/ffmpeg -hide_banner -loglevel error -framerate 3 -pattern_type glob -i "$T/val20/*.jpg" \
      -vf "scale=640:480:force_original_aspect_ratio=decrease,pad=640:480:(ow-iw)/2:(oh-ih)/2,format=yuv420p" -r 30 \
      -c:v libx264 -crf 23 $T/test_clip.mp4
  ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames,width,height,r_frame_rate -of csv=p=0 $T/test_clip.mp4
  ls -la $T/test_clip.mp4 ;;
g1_cpp)
  for c in 0.25 0.001; do
    t=${c/./p}
    bench $G13 g13_s_c$t yolo26s $c || fail g1_bench_$t
    bash $EX/cpp/detect.sh --source $T/val20 --model yolo26s --threads 4 --conf $c --output $O/ex1_cpp_c$t \
         --save_images $([ $c = 0.25 ] && echo 1 || echo 0) --coco_json $O/ex1_cpp_c$t.json > $O/logs/ex1_cpp_c$t.log 2>&1 || fail g1_cpp_$t
    grep "^COCO_JSON\|^JSON\|^IMAGES\|^SUMMARY\|^ENGINE" $O/logs/ex1_cpp_c$t.log
    $CMP $O/dets_g13_s_c${t}_map.json $O/ex1_cpp_c$t.json --label "ex1 C++ yolo26s conf $c vs bench_cpp_g13" || fail g1_cmp_$t
  done
  $CMP $O/dets_g13_s_c0p001_map.json $O/ex1_cpp_c0p25.json --must_differ 1 --label selftest || fail g1_selftest
  echo "GATE_PASS g1_cpp"; restore g1_cpp ;;
g1_models)
  for m in yolo26n yolo26m yolo11s yolo26l yolo26s-voc; do
    B=$G13; X=""; [ $m = yolo26l ] && B=$L3; [ $m = yolo26s-voc ] && X="--nc 20 --cat_plus1 1"   # VOC model: 20 classes, category = class + 1
    bench $B ref_${m}_c0p25 $m 0.25 $X || fail g1_bench_$m
    bash $EX/cpp/detect.sh --source $T/val20 --model $m --threads 4 --conf 0.25 --output $O/ex5_$m --save_images 0 \
         --coco_json $O/ex5_$m.json > $O/logs/ex5_$m.log 2>&1 || fail g1_cpp_$m
    grep "^COCO_JSON\|^SUMMARY" $O/logs/ex5_$m.log
    $CMP $O/dets_ref_${m}_c0p25_map.json $O/ex5_$m.json --label "ex5 C++ $m vs $(basename $B)" || fail g1_cmp_$m
  done
  echo "GATE_PASS g1_models"; restore g1_models ;;
g1_py)
  for c in 0.25 0.001; do
    t=${c/./p}
    [ -f $O/dets_g13_s_c${t}_map.json ] || bench $G13 g13_s_c$t yolo26s $c || fail g1py_bench_$t
    bash $EX/python/detect.sh --source $T/val20 --model yolo26s --threads 4 --conf $c --output $O/ex1_py_c$t \
         --save_images $([ $c = 0.25 ] && echo 1 || echo 0) --coco_json $O/ex1_py_c$t.json > $O/logs/ex1_py_c$t.log 2>&1 || fail g1_py_$t
    grep "^COCO_JSON\|^JSON\|^SUMMARY\|^ENGINE" $O/logs/ex1_py_c$t.log
    $CMP $O/dets_g13_s_c${t}_map.json $O/ex1_py_c$t.json --cut_ties 1 --label "ex1 Python conf $c vs bench_cpp_g13" || fail g1_pycmp_$t
  done
  $CMP $O/dets_g13_s_c0p001_map.json $O/ex1_py_c0p25.json --cut_ties 1 --must_differ 1 --label "selftest cut_ties" || fail g1py_selftest
  # the class-count path of the Python version (20 VOC classes) against the benchmark program with --nc 20
  [ -f $O/dets_ref_yolo26s-voc_c0p25_map.json ] || bench $G13 ref_yolo26s-voc_c0p25 yolo26s-voc 0.25 --nc 20 --cat_plus1 1 || fail g1py_bench_voc
  bash $EX/python/detect.sh --source $T/val20 --model yolo26s-voc --threads 4 --conf 0.25 --output $O/ex1_py_voc --save_images 0 \
       --coco_json $O/ex1_py_voc.json > $O/logs/ex1_py_voc.log 2>&1 || fail g1_py_voc
  $CMP $O/dets_ref_yolo26s-voc_c0p25_map.json $O/ex1_py_voc.json --cut_ties 1 --label "ex1 Python yolo26s-voc vs bench_cpp_g13 --nc 20" || fail g1_pycmp_voc
  [ -f $O/ex1_cpp_c0p25/detections.json ] && { cmp $O/ex1_cpp_c0p25/detections.json $O/ex1_py_c0p25/detections.json \
      && echo "DETECTIONS_JSON C++ and Python byte-identical" || echo "DETECTIONS_JSON C++ and Python differ (see compare above)"; }
  echo "GATE_PASS g1_py"; restore g1_py ;;
g2)
  N=$(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 $T/test_clip.mp4)
  for impl in cpp python; do
    bash $EX/$impl/detect.sh --source $T/test_clip.mp4 --model yolo26s --threads 4 --output $O/ex2_$impl > $O/logs/ex2_$impl.log 2>&1 || fail g2_$impl
    grep "^INPUT\|^VIDEO\|^JSON\|^SUMMARY\|^ENGINE" $O/logs/ex2_$impl.log
    V=$(ls $O/ex2_$impl/*.mp4 | head -1)
    M=$(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 "$V")
    J=$(python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))['frames']))" $O/ex2_$impl/detections.json)
    echo "EX2 $impl input frames $N, output video frames $M, JSON frames $J"
    [ "$N" = "$M" ] && [ "$N" = "$J" ] || fail g2_count_$impl
  done
  echo "GATE_PASS g2"; restore g2 ;;
g3)
  bash $EX/cpp/detect.sh --source /dev/video0 --model yolo26s --threads 4 --seconds 15 > $O/logs/ex3_cpp.log 2>&1 || fail g3_cpp
  grep "^INPUT\|^SUMMARY\|^ENGINE" $O/logs/ex3_cpp.log
  bash $EX/python/detect.sh --source /dev/video0 --model yolo26s --threads 4 --seconds 15 > $O/logs/ex3_py.log 2>&1 || fail g3_py
  grep "^INPUT\|^WARNING\|^SUMMARY\|^ENGINE" $O/logs/ex3_py.log
  echo "GATE_PASS g3"; restore g3 ;;
g4)
  for impl in cpp python; do
    bash $EX/04_ip_camera/test_stream.sh http $T/test_clip.mp4 > $O/logs/ex4_server_$impl.log 2>&1 &
    sleep 2
    bash $EX/$impl/detect.sh --source http://127.0.0.1:8090/camera.mjpg --model yolo26s --threads 4 --seconds 12 --reconnect 0 \
         > $O/logs/ex4_$impl.log 2>&1; rc=$?
    pkill -f "ffmpeg.*8090" 2>/dev/null; wait 2>/dev/null
    grep "^INPUT\|^SUMMARY\|^ENGINE\|^FATAL\|^stopped" $O/logs/ex4_$impl.log
    [ $rc = 0 ] || fail g4_$impl
  done
  echo "GATE_PASS g4"; restore g4 ;;
g5)
  [ -f $O/dets_g13_s_c0p25_map.json ] || bench $G13 g13_s_c0p25 yolo26s 0.25 || fail g5_bench
  bash $EX/cpp/detect.sh --source $T/val20 --model yolo26s --threads 4 --classes person --output $O/ex5_person --save_images 0 \
       --coco_json $O/ex5_person.json > $O/logs/ex5_person.log 2>&1 || fail g5_classes
  $CMP $O/ex5_person.json $O/dets_g13_s_c0p25_map.json --filter_cat 1 --tol_score 0 --label "ex5 --classes person vs bench rows of category 1" || fail g5_cmp_classes
  bash $EX/cpp/detect.sh --source $T/val20 --model yolo26s --threads 1 --output $O/ex5_t1 --save_images 0 \
       --coco_json $O/ex5_t1.json > $O/logs/ex5_t1.log 2>&1 || fail g5_t1
  grep "^SUMMARY" $O/logs/ex5_t1.log
  $CMP $O/dets_g13_s_c0p25_map.json $O/ex5_t1.json --label "ex5 --threads 1 vs bench" || fail g5_cmp_t1
  echo "GATE_PASS g5"; restore g5 ;;
g6)
  ( cd $EX && python3 tests/snippet_06.py $T/val20 ) > $O/logs/ex6_snippet.log 2>&1 || fail g6_snippet
  grep -c "person at" $O/logs/ex6_snippet.log | sed 's/^/EX6 snippet lines "person at": /'
  python3 -c "import json,sys; print('EX6 bench person rows at conf 0.25:', sum(1 for r in json.load(open(sys.argv[1])) if r['category_id'] == 1))" \
      $O/dets_g13_s_c0p25_map.json 2>/dev/null
  echo "GATE_PASS g6"; restore g6 ;;
restore) restore manual ;;
*) echo "unknown step $step"; exit 2 ;;
esac
done
du -sh $O $T/val20 $T/test_clip.mp4 2>/dev/null; df -h / | tail -1
