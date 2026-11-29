#!/usr/bin/env bash
# M3b 对照训练：标准 DiT（Arm-D1 w512d24 + Arm-D2 w576d20），与 M3 π 完全同配方。
# 用法（服务器 /root/pi）：bash runs/m3b/bundle/train_m3b.sh
#   环境变量：GPU=5090|4090（默认 5090）、STEPS=60000
set -euo pipefail
cd "$(dirname "$0")/../../.."        # runs/m3b/bundle -> <PI_ROOT>
GPU="${GPU:-5090}"; STEPS="${STEPS:-60000}"
DATA="runs/real/qwen15k"; TEXT="$DATA/text_emb.npz"; SPLIT="$DATA/split_v2.json"
# 与 M3 实跑一致：5090 上也用 batch=32（peak 12.5GB）
BATCH="${BATCH:-32}"

echo "[M3b] D1 smoke 200 步 (b$BATCH)"
python scripts/train_v2_fast.py --arm dit --patch 2 \
  --data "$DATA/latents.npy" --text_npz "$TEXT" --split_json "$SPLIT" \
  --width 512 --depth 24 --heads 8 --pred v --text_mask --text_dropout 0.1 \
  --steps 200 --batch "$BATCH" --val_every 0 --log_every 50 \
  --out runs/m3b/cloud/_smoke_d1

echo "[M3b] D1 训练 $STEPS 步 (dit w512 d24 h8 = 140.0M)"
python scripts/train_v2_fast.py --arm dit --patch 2 \
  --data "$DATA/latents.npy" --text_npz "$TEXT" --split_json "$SPLIT" \
  --width 512 --depth 24 --heads 8 --pred v --text_mask --text_dropout 0.1 \
  --ema_decay 0.9995 --steps "$STEPS" --batch "$BATCH" --val_every 2000 --val_max 64 \
  --save_best --log_every 500 --max_hours 8 \
  --out runs/m3b/cloud/dit_D1_w512d24_s0

echo "[M3b] D2 训练 $STEPS 步 (dit w576 d20 h8 = 147.9M)"
python scripts/train_v2_fast.py --arm dit --patch 2 \
  --data "$DATA/latents.npy" --text_npz "$TEXT" --split_json "$SPLIT" \
  --width 576 --depth 20 --heads 8 --pred v --text_mask --text_dropout 0.1 \
  --ema_decay 0.9995 --steps "$STEPS" --batch "$BATCH" --val_every 2000 --val_max 64 \
  --save_best --log_every 500 --max_hours 8 \
  --out runs/m3b/cloud/dit_D2_w576d20_s0

echo "[M3b] DONE -> runs/m3b/cloud/dit_D1_w512d24_s0 + dit_D2_w576d20_s0"
