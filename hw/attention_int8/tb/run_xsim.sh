#!/usr/bin/env bash
# run_xsim.sh -- Runs the system testbench with the Vivado 2023.1 xsim simulator.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: tb/run_xsim.sh [list=quick|full|real] [EB=10] [extra -testplusarg values, e.g. stall=2]
set -uo pipefail
cd "$(dirname "$0")/.."
LIST=${1:-quick}; EB=${2:-10}; shift $(( $# > 2 ? 2 : $# ))
source ${VIVADO_SETTINGS:-/tools/Xilinx/Vivado/2023.1/settings64.sh}
W=sim/xsim_${LIST}_eb${EB}
rm -rf $W; [ -e $W ] && { echo "STALE_DIR $W could not be removed"; exit 2; }
mkdir -p $W && cd $W
F=$(sed 's|^|../../|' ../../tb/files.f)
xvlog -sv ../../tb/tb_y26_attn.sv $F > xvlog.log 2>&1 || { echo "XVLOG_FAIL"; tail -5 xvlog.log; exit 2; }
xelab tb_y26_attn -generic_top "EB=$EB" -s snap -debug off > xelab.log 2>&1 || { echo "XELAB_FAIL"; tail -5 xelab.log; exit 2; }
ARGS="-testplusarg root=../../golden/vectors/eb$EB -testplusarg xroot=../../golden/vectors_kw/eb$EB -testplusarg list=$LIST"
for a in "$@"; do ARGS="$ARGS -testplusarg $a"; done
xsim snap -R $ARGS > run.log 2>&1; RC=$?
V=$(grep -E '^(PASS|FAIL)' run.log | head -1)
echo "VERDICT[xsim_${LIST}_eb${EB}] ${V:-NO_VERDICT_LINE} rc=$RC mismatch_lines=$(grep -c '^MISMATCH' run.log)"
case "$V" in PASS*) exit 0;; esac
exit 1
