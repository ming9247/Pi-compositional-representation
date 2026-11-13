#!/bin/bash
cd "$HOME/pi" || exit 1
for d in pi_v2a_s0 pi_v2a_s1 pi_v2b_s0 pi_s0 dit_s0 mmdit_s0; do
  echo "## $d"
  tail -n 1 "runs/_full/$d/train.log" 2>/dev/null
  tail -n 1 "runs/_full/$d/val_loss.csv" 2>/dev/null
done
echo "GPU:"; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
