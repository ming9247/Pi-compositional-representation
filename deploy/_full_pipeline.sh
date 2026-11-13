#!/bin/bash
# 云端无人值守：等 6 臂训练全部结束后，自动采样 6 臂并打 tar。
set -u
cd "$HOME/pi" || exit 1
echo "pipeline start $(date)"
n=0
while pgrep -f train_v2_fast >/dev/null 2>&1; do
  n=$((n+1))
  if [ $n -gt 360 ]; then echo "wait timeout 6h"; break; fi
  sleep 60
done
echo "TRAINING_PHASE_END $(date) after ${n}min"
# 汇总各臂结束状态
for d in pi_v2a_s0 pi_v2a_s1 pi_v2b_s0 pi_s0 dit_s0 mmdit_s0; do
  echo "== $d =="; tail -n 2 "runs/_full/$d/train.log" 2>/dev/null
done
echo "=== sampling ==="
bash deploy/_full_sample.sh
echo "PIPELINE_DONE $(date)"
