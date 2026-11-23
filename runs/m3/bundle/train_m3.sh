#!/usr/bin/env bash
# M3 云端训练启动模板（Arm-A: pi_v2a L 148M, qwen15k 12k, patch2 256²）
# 用法: GPU=5090|4090 STEPS=60000 bash train_m3.sh
set -euo pipefail
cd "$(dirname "$0")/.."

GPU="${GPU:-5090}"
STEPS="${STEPS:-60000}"
OUT="${OUT:-runs/m3/cloud/pi_v2a_L_s0}"
DATA="runs/real/qwen15k"
TEXT="$DATA/text_emb.npz"
SPLIT="$DATA/split_v2.json"

if [ "$GPU" = "5090" ]; then BATCH=64; else BATCH=32; fi

echo "[M3] smoke 200 steps (GPU=$GPU batch=$BATCH)"
python scripts/train_v2_fast.py --arm pi_v2a --patch 2 \
  --data "$DATA/latents.npy" --text_npz "$TEXT" --split_json "$SPLIT" \
  --width 512 --depth 24 --heads 8 --pred v --text_mask --text_dropout 0.1 \
  --v2_op_mode legacy --v2_pos none --steps 200 --batch "$BATCH" --val_every 0 \
  --log_every 50 --out runs/m3/cloud/_smoke

echo "[M3] main train $STEPS steps (GPU=$GPU batch=$BATCH)"
python scripts/train_v2_fast.py --arm pi_v2a --patch 2 \
  --data "$DATA/latents.npy" --text_npz "$TEXT" --split_json "$SPLIT" \
  --width 512 --depth 24 --heads 8 --pred v --text_mask --text_dropout 0.1 \
  --v2_op_mode legacy --v2_pos none --ema_decay 0.9995 \
  --steps "$STEPS" --batch "$BATCH" --val_every 2000 --val_max 64 --save_best \
  --log_every 500 --max_hours 16 --out "$OUT"
echo "[M3] DONE -> $OUT/model_best.pt"
