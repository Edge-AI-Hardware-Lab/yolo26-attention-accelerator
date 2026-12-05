#!/bin/bash
# run_s26_E.sh -- Board run E: engine golden cases, then the stock overlay is restored.
# yolo26-attention-accelerator: Co-Design of Quantization-Aware YOLO26 Models with an INT8 Attention Accelerator for Real-Time Object Detection.
# usage: cd /home/ubuntu/yolo26_amd && sudo bash kria_session/s26/run_s26_E.sh
R=/home/ubuntu/yolo26_amd
cd $R || exit 2
S=kria_session/s26
rm -f $S/E_DONE
for i in $(seq 1 720); do
  [ -f $S/D_DONE ] && break
  [ -f $S/D_FAILED ] && { echo "PART_D_FAILED ($(cat $S/D_FAILED)): part E not run"; exit 1; }
  sleep 30
done
[ -f $S/D_DONE ] || { echo "PART_D not done after 6 h"; exit 1; }
O=$S/out_E_$(date +%Y%m%d_%H%M); mkdir -p $O/logs
echo "OUT $O"
md5sum $S/eng_cases.py > $O/md5.txt
V=integ/vectors_n256_s26/vectors_n256/eb10
bash harness/run_py.sh $S/eng_cases.py --cases $V/c000 $V/c001 $V/c002 $V/c003 integ/vectors/eb10/c023 integ/vectors/eb10/c022 \
  --reps 25 --out $O/eng_cases.csv --marker $O/eng_cases_stage.txt > $O/logs/eng_cases.log 2>&1 || echo "STEP_FAILED eng_cases"
grep "^ENGINE_CASE\|^ENG_CASES\|^STAGE clock\|rror" $O/logs/eng_cases.log | cut -c1-300
bash harness/run_py.sh integ/integ_bringup.py restore --tag s26E_restore --marker $O/stage_restore.txt \
     --summary $O/summary_restore.json > $O/logs/restore.log 2>&1
grep "^STAGE" $O/logs/restore.log | tail -n 2
echo "SESSION_E_DONE $(date '+%F %T') out=$O"
echo "$O" > $S/E_DONE
