#!/usr/bin/env bash
# 训练结束自动收尾：等 DONE -> 采样+KID -> 打包 results -> RESULTS_READY -> grace -> close 机器
# 部署：setsid nohup bash runs/scale/bundle/finalize_scale.sh > runs/scale/cloud/finalize.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../../.."
ROOT="$(pwd)"
LOG=runs/scale/cloud/train.log
ID=2126262152618827776
C=2126262152618827776
echo "[fin] $(date) waiting for training DONE"
for i in $(seq 1 900); do
  if grep -q 'Scale] DONE' "$LOG" 2>/dev/null; then break; fi
  sleep 120
done
if ! grep -q 'Scale] DONE' "$LOG" 2>/dev/null; then echo "[fin] TRAIN_NOT_DONE_TIMEOUT"; exit 1; fi
echo "[fin] $(date) training DONE; sampling best ckpts"
bash runs/scale/bundle/sample_eval_scale.sh > runs/scale/cloud/finalize_sample.log 2>&1 || echo "[fin] sample warn"
echo "[fin] $(date) sampling snapshots + KID"
bash runs/scale/bundle/scale_snapshot_eval.sh > runs/scale/cloud/finalize_snapshot.log 2>&1 || echo "[fin] snap warn"
for a in pi_327m_s0 dit_314m_s0; do cp -f "runs/scale/cloud/$a/loss.csv" "runs/scale/cloud/$a/val_loss.csv" runs/scale/cloud/ 2>/dev/null; done
echo "[fin] $(date) packaging results"
tar czf runs/scale/cloud/results_scale.tar.gz -C runs/scale/cloud \
  samples blind kid_clip_by_step.json train.log finalize_sample.log finalize_snapshot.log loss.csv val_loss.csv 2>/dev/null || true
ls -la runs/scale/cloud/results_scale.tar.gz 2>/dev/null || true
echo "[fin] RESULTS_READY"
echo "[fin] $(date) grace ${GRACE:-2400}s then close mission $ID"
sleep "${GRACE:-2400}"
python3 scripts/cephalon_api.py --cfg secrets/cephalon.json close --id "$ID" > runs/scale/cloud/close_result.json 2>&1 || echo "[fin] close failed"
echo "[fin] $(date) close attempted"; cat runs/scale/cloud/close_result.json 2>/dev/null || true
