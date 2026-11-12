#!/usr/bin/env bash
# CLIP 文本通路冒烟 + 带 clip+aux 的吞吐测量
set -uo pipefail
cd /home/RakSol/pi
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME=/home/RakSol/pi/.cache/hf
export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0
export PYTHONUNBUFFERED=1
echo "[smoke_clip] start $(date -u +%FT%TZ) HF_ENDPOINT=$HF_ENDPOINT"
python3 -u scripts/train_v2.py --arm pi --data data/guofeng2430/latents.npy --text_mode clip \
  --captions_file data/guofeng2430/caps.json --aux con,gc --steps 60 --batch 16 \
  --width 256 --depth 6 --log_every 20 --out runs/smoke_clip
rc=$?
echo "[smoke_clip] done rc=$rc $(date -u +%FT%TZ)"
