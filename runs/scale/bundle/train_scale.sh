#!/usr/bin/env bash
# Scale-1 串行训练（docs/82 v1.0）：单卡 4090，先 π_v2a 327M 再 DiT 314M，各 80k 步。
# 快照：--snap_every 20000 存 model 格式 snap_{step}.pt（EMA，可直接 sample_v3 采样做 KID-vs-step）
# 续训：--ckpt_every 20000 存 ckpt.pt；被切则新 mission 用 RESUME_PI/RESUME_DIT 续
# 用法（服务器 /root/pi 或 /home/<user>/pi）：bash runs/scale/bundle/train_scale.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
DATA="${DATA:-runs/real/qwen30k}"
STEPS="${STEPS:-80000}"
BATCH="${BATCH:-32}"
OUTROOT="${OUTROOT:-runs/scale/cloud}"
mkdir -p "$OUTROOT"
export PYTHONUNBUFFERED=1

common_data=(--patch 2 --data "$DATA/latents.npy" --text_npz "$DATA/text_emb.npz" --split_json "$DATA/split_v2.json"
             --width 768 --depth 24 --heads 12 --pred v --text_mask --text_dropout 0.1 --ema_decay 0.9995 --grad_checkpoint)
pi_flags=(--arm pi_v2a --v2_op_mode bounded --v2_geo_cap --v2_pos none)
dit_flags=(--arm dit)

if [ "${SKIP_PI:-0}" != "1" ]; then
  echo "=== [Scale] pi 327M smoke 200 steps (b$BATCH) ==="
  python3 scripts/train_v2_fast.py "${pi_flags[@]}" "${common_data[@]}" \
    --steps 200 --batch "$BATCH" --val_every 0 --log_every 50 --out "$OUTROOT/_smoke_pi"
  echo "=== [Scale] pi 327M train $STEPS steps ==="
  python3 scripts/train_v2_fast.py "${pi_flags[@]}" "${common_data[@]}" \
    --steps "$STEPS" --batch "$BATCH" --val_every 2000 --val_max 64 --val_batch 16 --save_best \
    --ckpt_every 20000 --snap_every 20000 --log_every 500 --max_hours "${MAXH:-11}" ${RESUME_PI:+--resume "$RESUME_PI"} \
    --out "$OUTROOT/pi_327m_s0"
fi

if [ "${SKIP_DIT:-0}" != "1" ]; then
  echo "=== [Scale] DiT 314M smoke 200 steps (b$BATCH) ==="
  python3 scripts/train_v2_fast.py "${dit_flags[@]}" "${common_data[@]}" \
    --steps 200 --batch "$BATCH" --val_every 0 --log_every 50 --out "$OUTROOT/_smoke_dit"
  echo "=== [Scale] DiT 314M train $STEPS steps ==="
  python3 scripts/train_v2_fast.py "${dit_flags[@]}" "${common_data[@]}" \
    --steps "$STEPS" --batch "$BATCH" --val_every 2000 --val_max 64 --val_batch 16 --save_best \
    --ckpt_every 20000 --snap_every 20000 --log_every 500 --max_hours "${MAXH:-11}" ${RESUME_DIT:+--resume "$RESUME_DIT"} \
    --out "$OUTROOT/dit_314m_s0"
fi

echo "=== [Scale] DONE -> $OUTROOT/{pi_327m_s0,dit_314m_s0} ==="
