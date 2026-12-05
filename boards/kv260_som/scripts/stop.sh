#!/usr/bin/env bash
# stop.sh -- Stops one build of build.sh, selecting processes by pid file and by working directory, never by command text.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: stop.sh <variant>
V=${1:?variant}; I=$HOME/yolo26_amd/integ; D=/tmp/y26_integ_$USER/$V
P=$(cat "$I/logs/$V.pid" 2>/dev/null)
tree() { local c; for c in $(ps -o pid= --ppid "$1" 2>/dev/null); do tree "$c"; done; echo "$1"; }
L=""
[ -n "$P" ] && kill -0 "$P" 2>/dev/null && L=$(tree "$P")
for p in $(ps -u "$USER" -o pid=); do
  c=$(readlink "/proc/$p/cwd" 2>/dev/null)
  case "$c" in "$D"|"$D"/*) L="$L $p" ;; esac
done
L=$(echo $L | tr ' ' '\n' | sort -un | grep -vx "$$" | tr '\n' ' ')
[ -z "$L" ] && { echo "nothing to stop for $V"; exit 0; }
ps -o pid,etime,comm -p $(echo $L | tr ' ' ',') 2>/dev/null
kill $L 2>/dev/null
for i in 1 2 3 4 5 6; do sleep 5; A=""; for p in $L; do kill -0 "$p" 2>/dev/null && A="$A $p"; done; [ -z "$A" ] && break; done
[ -n "$A" ] && { echo "still alive after 30 s, sending KILL:$A"; kill -9 $A 2>/dev/null; }
echo "$(date '+%F %T') STOPPED by stop.sh (pids: $L)" | tee -a "$I/logs/$V.status"
