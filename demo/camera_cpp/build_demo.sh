#!/bin/bash
# build_demo.sh -- Builds the live camera demo camera_demo natively on the Kria.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: cd /home/ubuntu/yolo26_amd && bash demo/camera_cpp/build_demo.sh
set -e
cd /home/ubuntu/yolo26_amd/demo/camera_cpp
g++ -O3 -mcpu=cortex-a53 -std=c++17 -ffp-contract=off -Wall -Wno-deprecated-declarations \
    -I/usr/include/opencv4 -I/usr/include/xrt \
    -o camera_demo camera_demo.cpp \
    -lvart-runner -lxir -lunilog -lglog \
    -lopencv_highgui -lopencv_videoio -lopencv_imgcodecs -lopencv_imgproc -lopencv_core \
    -lxrt_core -lxrt_coreutil -ljpeg -lpthread -ldl
md5sum camera_demo camera_demo.cpp bench_cpp_g13.cpp exp_lut.h | tee build_demo_md5.txt
echo BUILD_OK
