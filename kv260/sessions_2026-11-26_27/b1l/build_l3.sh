#!/bin/bash
# build_l3.sh -- Builds bench_cpp_l3 natively on the Kria.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: cd /home/ubuntu/yolo26_amd && bash kria_session/b1l/build_l3.sh
set -e
cd /home/ubuntu/yolo26_amd/kria_session/b1l
g++ -O3 -mcpu=cortex-a53 -std=c++17 -ffp-contract=off -Wall -Wno-deprecated-declarations \
    -I/usr/include/opencv4 -I/usr/include/xrt \
    -o bench_cpp_l3 bench_cpp_l3.cpp \
    -lvart-runner -lxir -lunilog -lglog \
    -lopencv_imgcodecs -lopencv_imgproc -lopencv_core \
    -lxrt_core -lxrt_coreutil -ljpeg -lpthread -ldl
md5sum bench_cpp_l3 bench_cpp_l3.cpp exp_lut.h | tee build_l3_md5.txt
echo BUILD_OK
