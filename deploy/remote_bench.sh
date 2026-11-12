#!/usr/bin/env bash
# 60M π 目标配置吞吐基准（text_mode none，无需 CLIP）
set -uo pipefail
cd /home/RakSol/pi
echo "[bench] start $(date -u +%FT%TZ)"
python3 scripts/train_v2.py --arm pi --data data/guofeng2430/latents.npy --text_mode none \
  --steps 200 --batch 32 --depth 10 --match_params_to 60000000 \
  --log_every 25 --out runs/bench60_pi
echo "[bench] done $(date -u +%FT%TZ)"
