#!/bin/bash
# 远端 A0 并行启动（显式 width，跳过耗时的 CPU 参数搜索）
set -u
cd "$HOME/pi" || exit 1
export PYTHONUNBUFFERED=1
rm -f runs/real/guofeng2430/*.part* 2>/dev/null || true
mkdir -p runs/_a0
export SPLIT=runs/real/guofeng2430/split.json
echo "running_before=$(ps -eo cmd | grep train_v2_fast | grep -v grep | wc -l)"
launch () {
  local arm="$1"; local w="$2"; local out="runs/_a0/$arm"
  EXTRA="--width $w" nohup bash deploy/cloud_run_arm.sh "$arm" 20000 "$out" 0 32 12 8 > "$out.nohup" 2>&1 &
  echo "started $arm width=$w pid=$!"
}
launch pi 616; sleep 4
launch pi_v2a 560; sleep 4
launch pi_v2b 608; sleep 4
launch dit 576; sleep 4
launch mmdit 640; sleep 4
sleep 20
echo "=== gpu ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
echo "=== log tails ==="
for a in pi pi_v2a pi_v2b dit mmdit; do echo "## $a"; tail -n 3 "runs/_a0/$a/train.log" 2>/dev/null; done
echo "LAUNCH2_DONE"
