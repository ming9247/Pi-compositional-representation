#!/bin/bash
# 远端单臂训练启动脚本。用法（在 ~/pi 下）： bash deploy/cloud_run_arm.sh <arm> <steps> <out> [params] [batch] [depth] [heads]
# 可选环境变量：SPLIT=<split.json 路径>  EXTRA="<追加参数>"
set -u
cd "$HOME/pi" || exit 1
source deploy/runenv.sh 2>/dev/null || true
export HF_HOME="$HOME/pi/.cache/hf"
export HF_HUB_DISABLE_XET=1
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTHONUNBUFFERED=1
ARM=${1:-pi}; STEPS=${2:-80000}; OUT=${3:-runs/cloud/$ARM}
PARAMS=${4:-90000000}; BATCH=${5:-32}; DEPTH=${6:-12}; HEADS=${7:-8}
SPLIT=${SPLIT:-runs/real/guofeng2430/split.json}
EXTRA=${EXTRA:-}
mkdir -p "$OUT"
echo "[cloud_run_arm] arm=$ARM steps=$STEPS out=$OUT params=$PARAMS batch=$BATCH depth=$DEPTH heads=$HEADS split=$SPLIT extra=$EXTRA" | tee "$OUT/train.log"
python3 scripts/train_v2_fast.py \
  --arm "$ARM" \
  --data runs/real/guofeng2430/latents.npy \
  --text_npz runs/real/guofeng2430/text_emb.npz \
  --split_json "$SPLIT" \
  --match_params_to "$PARAMS" \
  --depth "$DEPTH" --heads "$HEADS" \
  --steps "$STEPS" --batch "$BATCH" --lr 1e-4 \
  --ckpt_every 2000 --val_every 2000 --log_every 100 \
  --max_hours ${MAXH:-2.6} \
  $EXTRA \
  --out "$OUT" >> "$OUT/train.log" 2>&1
echo "TRAIN_DONE $ARM exit=$?" >> "$OUT/train.log"
