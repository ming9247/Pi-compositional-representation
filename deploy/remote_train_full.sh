#!/usr/bin/env bash
# π 单臂正式训练（60M，CLIP 文本 + con/gc 辅助，提速版）
set -uo pipefail
cd /home/RakSol/pi
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME=/home/RakSol/pi/.cache/hf
export HF_HUB_DISABLE_XET=1
export PYTHONUNBUFFERED=1
echo "[train_full] start $(date -u +%FT%TZ)"
python3 -u scripts/train_v2_fast.py --arm pi --data data/guofeng2430/latents.npy \
  --text_mode clip --captions_file data/guofeng2430/caps.json --aux con,gc \
  --steps "${STEPS:-150000}" --batch "${BATCH:-32}" --depth "${DEPTH:-10}" \
  --match_params_to "${TARGET:-60000000}" --ema_every "${EMA_EVERY:-10}" \
  --lr "${LR:-1e-4}" --log_every "${LOG_EVERY:-2000}" --max_hours 10 --out runs/pi_full
rc=$?
echo "[train_full] done rc=$rc $(date -u +%FT%TZ)"
