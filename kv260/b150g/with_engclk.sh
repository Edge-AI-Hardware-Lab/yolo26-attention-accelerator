#!/bin/bash
# with_engclk.sh -- Runs a program on overlay B150G with the engine clock on, off or cycled, after checking that the loaded bitstream is B150G.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: with_engclk.sh <on|off|cycle> <B150G dpu.bit md5> <program> [args...]
MODE=$1; WANT=$2; shift 2
E=/home/ubuntu/yolo26_amd/kria_session/b150g/engclk
M=$(echo "$@" | sed -n 's/.*--bit_md5 \([0-9a-f]*\).*/\1/p')
[ -n "$WANT" ] && [ "$M" = "$WANT" ] || { echo "ENGCLK_REFUSED loaded bit md5 '$M' is not the B150G md5 '$WANT'"; exit 3; }
case $MODE in
  on)    $E on  || exit 4 ;;
  off)   $E off || exit 4 ;;
  cycle) $E off || exit 4; sleep 2; $E read; $E on || exit 4 ;;
  *) echo "with_engclk.sh: mode on|off|cycle"; exit 2 ;;
esac
"$@"; RC=$?
A=$($E read); echo "$A" | sed 's/cmd=read/cmd=after_run/'
if [ "$MODE" = off ]; then
  echo "$A" | grep -q "eng_clk_off=1 .*state=STOPPED" && echo "ENGCLK_OFF_WHOLE_RUN" || { echo "ENGCLK_AFTER_RUN_NOT_STOPPED"; RC=5; }
  $E on || RC=4
else
  echo "$A" | grep -q "eng_clk_off=0 .*state=RUNNING" || { echo "ENGCLK_AFTER_RUN_NOT_RUNNING"; RC=4; }
fi
exit $RC
