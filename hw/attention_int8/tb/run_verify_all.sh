#!/usr/bin/env bash
# run_verify_all.sh -- Runs tb/run_verify.sh for every RTL file except the generated table, several files in parallel.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: tb/run_verify_all.sh [workers=4]
set -uo pipefail
cd "$(dirname "$0")/.."
W=${1:-4}
mkdir -p sim logs
rm -f logs/verify_all.done
export Y26_SIM_TIMEOUT=${Y26_SIM_TIMEOUT:-1200}
grep -v exp_lut tb/files.f | xargs -P "$W" -I{} sh -c 'n=$(tb/count_mut.sh {}); echo "START {} mutants=$n $(date +%T)"; Y26_MUTANTS=$n tb/run_verify.sh {} > logs/verify_$(basename {} .v).summary 2>&1; echo "END {} $(date +%T)"'
grep -H "VERDICT\|mutants applied" sim/verify_y26_*.log
echo ALL_DONE > logs/verify_all.done
