#!/usr/bin/env bash
# 提速版基准：去每步同步 + EMA降频（默认），60M π，text none
set -uo pipefail
cd /home/RakSol/pi
export PYTHONUNBUFFERED=1
echo "[bench_fast] start $(date -u +%FT%TZ) compile=${COMPILE:-0}"
EXTRA=""
if [ "${COMPILE:-0}" = "1" ]; then EXTRA="--compile"; fi
python3 -u scripts/train_v2_fast.py --arm pi --data data/guofeng2430/latents.npy --text_mode none \
  --steps 300 --batch 32 --depth 10 --match_params_to 60000000 \
  --ema_every 10 --log_every 50 $EXTRA --out runs/bench60_pi_fast
echo "[bench_fast] done $(date -u +%FT%TZ)"
