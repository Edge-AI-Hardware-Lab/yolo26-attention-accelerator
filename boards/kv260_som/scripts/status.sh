#!/usr/bin/env bash
# status.sh -- Prints the progress of one build of build.sh (liveness by pid file, the last status lines and the implementation or v++ log).
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: status.sh <variant>
V=${1:?variant}; I=$HOME/yolo26_amd/integ
P=$(cat $I/logs/$V.pid 2>/dev/null)
if [ -n "$P" ] && kill -0 "$P" 2>/dev/null; then echo "ALIVE pid=$P"; else echo "NOT_RUNNING pid=$P"; fi
tail -n 6 $I/logs/$V.status 2>/dev/null
R=$I/build_$V/boards/kv260_som/binary_container_1/link/vivado/vpl/prj/prj.runs
if [ -d $R/impl_1 ]; then
  echo "--- impl_1 runme.log ($(date -r $R/impl_1/runme.log '+%T') now $(date '+%T'))"
  grep -E "^Phase [0-9]+ |Intermediate Timing|WNS=|route_design completed|write_bitstream completed|^ERROR|Timing Summary" $R/impl_1/runme.log | tail -n 8 | cut -c1-220
else
  echo "--- v++ log"; tail -n 4 $I/logs/vpp_link_$V.log 2>/dev/null | cut -c1-220
  ls $R 2>/dev/null | wc -l | sed 's/^/synth runs: /'
fi
free -g | awk 'NR==2{print "mem avail GB: " $7}'; uptime | sed 's/.*load/load/'
