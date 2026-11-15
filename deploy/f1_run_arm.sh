#!/bin/bash
# F1 单臂训练：在 ~/pi 下运行。
# 用法：bash deploy/f1_run_arm.sh <arm> <steps> <out> <init_seed> <data_seed> [shared_init_from]
set -u
cd "$HOME/pi" || exit 1
source deploy/runenv.sh 2>/dev/null || true
export HF_HOME="$HOME/pi/.cache/hf"
export HF_HUB_DISABLE_XET=1
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTHONUNBUFFERED=1

ARM=${1:-dit}
STEPS=${2:-20000}
OUT=${3:-runs/f1_setgen/c1/${ARM}_s0}
INIT_SEED=${4:-0}
DATA_SEED=${5:-20240101}
SHARED=${6:-}

mkdir -p "$OUT"
ARGS=(
  --arm "$ARM"
  --data runs/real/qwen15k/latents.npy
  --text_npz runs/real/qwen15k/text_emb.npz
  --split_json runs/real/qwen15k/split_f1_monitor.json
  --init_seed "$INIT_SEED"
  --data_seed "$DATA_SEED"
  --steps "$STEPS"
  --batch 32
  --lr 1e-4
  --width 560
  --depth 12
  --heads 8
  --text_dropout 0.1
  --val_every 1000
  --val_batch 32
  --save_best
  --max_hours 3.0
  --out "$OUT"
)
if [ -n "$SHARED" ]; then
  ARGS+=(--shared_init_from "$SHARED")
fi
echo "[f1_run_arm] arm=$ARM steps=$STEPS init_seed=$INIT_SEED data_seed=$DATA_SEED shared=$SHARED out=$OUT" | tee -a "$OUT/train.log"
python3 scripts/train_v2_fast.py "${ARGS[@]}" >> "$OUT/train.log" 2>&1
rc=$?
echo "TRAIN_DONE $ARM seed=$INIT_SEED exit=$rc" >> "$OUT/train.log"
exit "$rc"
