#!/usr/bin/env bash
# run_synth.sh -- Runs one memory-capped Vivado 2023.1 out-of-context synthesis (and optional implementation) of y26_attn_top.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: syn/run_synth.sh <period_ns> <Q_PAR> <EB> <ram_style> <impl 0|1> [tag suffix] [io budget ns]
cd "$(dirname "$0")/.."
source ${VIVADO_SETTINGS:-/tools/Xilinx/Vivado/2023.1/settings64.sh}
T="q${2}_eb${3}_${4}_$(echo "$1" | tr . p)ns_impl${5}${6:-}"
mkdir -p syn/out
ulimit -v 125829120
# -tclargs must be the LAST option: everything after it goes to the Tcl script (first run: "-log" became argument 6)
vivado -mode batch -nojournal -log "syn/out/vivado_$T.log" -source syn/synth_ooc.tcl -tclargs "$1" "$2" "$3" "$4" "$5" ${6:+"$6"} ${7:+"$7"} > /dev/null 2>&1
echo "EXIT $?" >> "syn/out/vivado_$T.log"
