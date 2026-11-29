#!/usr/bin/env bash
# Scale-1 续跑：DiT 80k(lr1e-4) -> pi 80k(lr5e-5 重试，修 lr1e-4 发散)。结束 print [Scale] DONE 供 finalize 触发收尾。
set -euo pipefail
cd "$(dirname "$0")/../../.."
DATA=runs/real/qwen30k
STEPS="${STEPS:-80000}"; BATCH="${BATCH:-32}"; OUTROOT="${OUTROOT:-runs/scale/cloud}"
export PYTHONUNBUFFERED=1
mkdir -p "$OUTROOT"
# 保留 π 的 lr1e-4 best@28k，避免被重跑覆盖
cp -f "$OUTROOT/pi_327m_s0/model_best.pt" "$OUTROOT/pi_327m_lr1e4_best.pt" 2>/dev/null || true
cp -f "$OUTROOT/pi_327m_s0/val_loss.csv" "$OUTROOT/pi_327m_lr1e4_val_loss.csv" 2>/dev/null || true
common=(--patch 2 --data "$DATA/latents.npy" --text_npz "$DATA/text_emb.npz" --split_json "$DATA/split_v2.json" \
        --width 768 --depth 24 --heads 12 --pred v --text_mask --text_dropout 0.1 --ema_decay 0.9995 --grad_checkpoint)

echo "=== [Scale] DiT 314M smoke 200 ==="
python3 scripts/train_v2_fast.py --arm dit "${common[@]}" --lr 1e-4 --steps 200 --batch "$BATCH" --val_every 0 --log_every 50 --out "$OUTROOT/_smoke_dit"
echo "=== [Scale] DiT 314M train $STEPS (lr1e-4) ==="
python3 scripts/train_v2_fast.py --arm dit "${common[@]}" --lr 1e-4 --steps "$STEPS" --batch "$BATCH" \
  --val_every 2000 --val_max 64 --val_batch 16 --save_best --ckpt_every 20000 --snap_every 20000 \
  --log_every 500 --max_hours "${MAXH_DIT:-8}" --out "$OUTROOT/dit_314m_s0"

echo "=== [Scale] pi 327M smoke 200 (lr5e-5) ==="
python3 scripts/train_v2_fast.py --arm pi_v2a --v2_op_mode bounded --v2_geo_cap --v2_pos none "${common[@]}" \
  --lr 5e-5 --steps 200 --batch "$BATCH" --val_every 0 --log_every 50 --out "$OUTROOT/_smoke_pi55"
echo "=== [Scale] pi 327M train $STEPS (lr5e-5 retry) ==="
python3 scripts/train_v2_fast.py --arm pi_v2a --v2_op_mode bounded --v2_geo_cap --v2_pos none "${common[@]}" \
  --lr 5e-5 --steps "$STEPS" --batch "$BATCH" --val_every 2000 --val_max 64 --val_batch 16 --save_best \
  --ckpt_every 20000 --snap_every 20000 --log_every 500 --max_hours "${MAXH_PI:-11}" --out "$OUTROOT/pi_327m_s0"

echo "=== [Scale] DONE ==="
