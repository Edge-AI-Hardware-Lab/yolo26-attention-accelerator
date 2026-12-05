#!/bin/bash
# run_demo.sh -- Starts the live camera demo on the Kria's monitor: loads overlay B150, sets PL clock 0 to 100 MHz and runs camera_demo with the YOLO26s QAT xmodels.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: cd /home/ubuntu/yolo26_amd && sudo bash demo/camera_cpp/run_demo.sh [camera_demo options]
R=/home/ubuntu/yolo26_amd
cd $R || exit 2
export DISPLAY=${DISPLAY:-:0}
XA=$(ps -o args= -C Xorg | sed -n 's/.*-auth \([^ ]*\).*/\1/p' | head -1)
[ -n "$XA" ] && export XAUTHORITY=$XA
echo "DISPLAY $DISPLAY XAUTHORITY ${XAUTHORITY:-none}"
command -v xset > /dev/null && { xset s off -dpms 2>/dev/null; xset s reset 2>/dev/null; }   # keep the monitor awake
QX=xm/y26s_lky_qat_i512
exec bash harness/run_py.sh cpp/launch.py --bit integ/overlay/B150/dpu.bit --fclk0_mhz 100 -- $R/demo/camera_cpp/camera_demo \
     --segA ${QX}_SegA.xmodel --segB ${QX}_SegB.xmodel --segC ${QX}_SegC.xmodel --eng_mhz 150 "$@"
