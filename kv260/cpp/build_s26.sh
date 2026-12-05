#!/bin/bash
# build_s26.sh -- Builds bench_cpp_s26 natively on the Kria.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: cd /home/ubuntu/yolo26_amd/cpp && bash ../kria_session/s26/build_s26.sh
set -e
cd /home/ubuntu/yolo26_amd/cpp
g++ -O3 -mcpu=cortex-a53 -std=c++17 -ffp-contract=off -Wall -Wno-deprecated-declarations \
    -I/usr/include/opencv4 -I/usr/include/xrt \
    -o bench_cpp_s26 bench_cpp_s26.cpp \
    -lvart-runner -lxir -lunilog -lglog \
    -lopencv_imgcodecs -lopencv_imgproc -lopencv_core \
    -lxrt_core -lxrt_coreutil -ljpeg -lpthread
md5sum bench_cpp_s26 bench_cpp_s26.cpp exp_lut.h | tee build_s26_md5.txt
echo BUILD_OK
