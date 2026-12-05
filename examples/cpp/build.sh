#!/bin/bash
# build.sh -- Builds the C++ examples on the Kria: yolo26_detect (examples 1 to 5) and yolo26_bench (the benchmark program of example 8).
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: bash cpp/build.sh
set -e
cd "$(dirname "$0")"
mkdir -p build
FLAGS="-O3 -mcpu=cortex-a53 -std=c++17 -ffp-contract=off -Wall -Wno-deprecated-declarations -I../common -I/usr/include/opencv4 -I/usr/include/xrt"
LIBS="-lvart-runner -lxir -lunilog -lglog -lopencv_imgcodecs -lopencv_imgproc -lopencv_core -lxrt_core -lxrt_coreutil -ljpeg -lpthread -ldl"
echo "building build/yolo26_detect ..."
g++ $FLAGS -o build/yolo26_detect yolo26_detect.cpp $LIBS -lopencv_highgui -lopencv_videoio
echo "building build/yolo26_bench ..."
g++ $FLAGS -o build/yolo26_bench ../common/bench_cpp_g13.cpp $LIBS
md5sum build/yolo26_detect build/yolo26_bench yolo26_detect.cpp ../common/bench_cpp_l3.cpp ../common/bench_cpp_g13.cpp ../common/exp_lut.h \
  | tee build/build_md5.txt
echo BUILD_OK
