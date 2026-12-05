#!/bin/bash
# idle_power_1s.sh -- Samples board power (INA260 on the SOM input rail) every 1 s with the overlay loaded and nothing running.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: idle_power_1s.sh <seconds> <label> <out csv>   (called through cpp/launch.py)
S=$1; LBL=$2; OUT=$3; shift 3
BIT_MD5=$(echo "$@" | sed -n 's/.*--bit_md5 \([0-9a-f]*\).*/\1/p')
FCLK=$(echo "$@" | sed -n 's/.*--fclk0_read \([0-9.]*\).*/\1/p')
N=/sys/class/hwmon/hwmon2
[ "$(cat $N/name)" = "ina260_u14" ] || { echo "IDLE_FAIL hwmon2 is $(cat $N/name)"; exit 1; }
sleep 5                                    # settle after the overlay load
T0=$(date +%s)
: > /dev/shm/idle_$$.txt
while [ $(( $(date +%s) - T0 )) -lt "$S" ]; do
  echo "$(cat $N/power1_input) $(cat $N/in1_input 2>/dev/null || echo 0)" >> /dev/shm/idle_$$.txt
  sleep 1
done
R=$(awk 'BEGIN{mn=1e18;mx=0} {s+=$1; v+=$2; n++; if($1<mn)mn=$1; if($1>mx)mx=$1} END{printf "%d %.4f %.4f %.4f %.4f", n, s/n/1e6, mn/1e6, mx/1e6, v/n/1e3}' /dev/shm/idle_$$.txt)
rm -f /dev/shm/idle_$$.txt
set -- $R
echo "IDLE_POWER label=$LBL secs=$S samples=$1 mean_W=$2 min_W=$3 max_W=$4 V=$5 fclk0=$FCLK bit_md5=$BIT_MD5 temp_mC=$(cat /sys/class/hwmon/hwmon0/temp1_input 2>/dev/null)"
[ -f "$OUT" ] || echo "date,label,secs,samples,mean_W,min_W,max_W,volts,fclk0_mhz,bit_md5" > "$OUT"
echo "$(date '+%F %T'),$LBL,$S,$1,$2,$3,$4,$5,$FCLK,$BIT_MD5" >> "$OUT"
