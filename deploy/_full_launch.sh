#!/bin/bash
# 正式 A 组训练：6 臂各 80k（2200 train 子集，显式 width，val 每 2k，ckpt 每 2k，MAXH=4h）
set -u
cd "$HOME/pi" || exit 1
export PYTHONUNBUFFERED=1
export SPLIT=runs/real/guofeng2430/split.json
mkdir -p runs/_full
echo "running_before=$(ps -eo cmd | grep train_v2_fast | grep -v grep | wc -l)"
launch () {
  local arm="$1"; local out="$2"; local w="$3"; local seed="$4"
  EXTRA="--width $w --seed $seed" MAXH=4.0 nohup bash deploy/cloud_run_arm.sh "$arm" 80000 "runs/_full/$out" 0 32 12 8 > "runs/_full/$out.nohup" 2>&1 &
  echo "started $out arm=$arm w=$w seed=$seed pid=$!"
}
launch pi_v2a pi_v2a_s0 560 0; sleep 4
launch pi_v2a pi_v2a_s1 560 1; sleep 4
launch pi_v2b pi_v2b_s0 608 0; sleep 4
launch pi      pi_s0     616 0; sleep 4
launch dit     dit_s0    576 0; sleep 4
launch mmdit   mmdit_s0  640 0; sleep 4
sleep 25
echo "=== gpu ==="; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
echo "=== tails ==="
for d in pi_v2a_s0 pi_v2a_s1 pi_v2b_s0 pi_s0 dit_s0 mmdit_s0; do echo "## $d"; tail -n 2 "runs/_full/$d/train.log" 2>/dev/null; done
echo "FULL_LAUNCH_DONE"
