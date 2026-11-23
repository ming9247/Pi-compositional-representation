#!/usr/bin/env bash
# M3 云端采样 + 指标 + 盲评表模板（需 diffusers + VAE 权重）
# 用法: CKPT=runs/m3/cloud/pi_v2a_L_s0/model_best.pt bash sample_eval_m3.sh
set -euo pipefail
cd "$(dirname "$0")/.."
CKPT="${CKPT:-runs/m3/cloud/pi_v2a_L_s0/model_best.pt}"
OUT="${OUT:-runs/m3/cloud/samples}"

python scripts/sample_v3.py --ckpt "pi_v2a=$CKPT" \
  --caps_npz runs/m2/qb/caps16.npz --seeds 0,1,2,3 --steps 30 --cfg 3.0 \
  --save_latents --out "$OUT"
python scripts/m2_qb_metrics.py --dir "$OUT/pi_v2a"
python scripts/m2_qb_blindsheet.py --dir "$OUT/pi_v2a" --out runs/m3/cloud/blind
echo "[M3] sample+metrics+blind done -> $OUT  (blind: runs/m3/cloud/blind)"
