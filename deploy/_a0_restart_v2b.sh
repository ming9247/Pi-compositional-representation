#!/bin/bash
# 重启 π_v2b（旧进程算子塌陷、loss 锁死 2.0），使用修复后的 arms_v2.py
set -u
cd "$HOME/pi" || exit 1
export PYTHONUNBUFFERED=1
pkill -9 -f 'train_v2_fast.py --arm pi_v2b' 2>/dev/null || true
sleep 2
mkdir -p runs/_a0
rm -rf runs/_a0/pi_v2b
export SPLIT=runs/real/guofeng2430/split.json
EXTRA="--width 608" nohup bash deploy/cloud_run_arm.sh pi_v2b 20000 runs/_a0/pi_v2b 0 32 12 8 > runs/_a0/pi_v2b.nohup 2>&1 &
echo "started pi_v2b pid=$!"
sleep 15
tail -n 4 runs/_a0/pi_v2b/train.log 2>/dev/null
echo "=== others ==="
echo PI; tail -n 1 runs/_a0/pi/train.log
echo V2A; tail -n 1 runs/_a0/pi_v2a/train.log
echo DIT; tail -n 1 runs/_a0/dit/train.log
echo MMDIT; tail -n 1 runs/_a0/mmdit/train.log
echo GPU; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
echo RESTART_V2B_DONE
