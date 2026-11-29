#!/usr/bin/env bash
# Scale-1 全自动链：等 qwen30k 就绪 -> 校验 -> 自动选 BATCH(32 失败则 16) -> 串行训练 pi->dit
# 用法（服务器 PI_ROOT）：setsid nohup bash runs/scale/bundle/auto_scale.sh > runs/scale/cloud/auto.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../../.."
DATA="runs/real/qwen30k"
mkdir -p runs/scale/cloud
echo "[auto] $(date) waiting for $DATA/dedup_report.json"
for i in $(seq 1 150); do
  [ -f "$DATA/dedup_report.json" ] && break
  sleep 60
done
if [ ! -f "$DATA/dedup_report.json" ]; then echo "[auto] DATA_TIMEOUT"; exit 1; fi
echo "[auto] $(date) data ready; verifying"
python3 - "$DATA" <<'PY'
import json,sys,os
d=sys.argv[1]
man=json.load(open(os.path.join(d,'manifest.json')))
rep=json.load(open(os.path.join(d,'dedup_report.json')))
n=man.get('n'); sp=rep.get('split') or {}
print('[auto] manifest n=',n,'split=',sp,'psnr=',man.get('recon_psnr_mean'))
ok = (n==30000 and sp.get('train')==24000 and sp.get('val')==3000 and sp.get('test')==3000)
print('[auto] DATA_OK' if ok else '[auto] DATA_BAD')
sys.exit(0 if ok else 3)
PY
rc=$?
if [ $rc -ne 0 ]; then echo "[auto] DATA_CHECK_FAIL rc=$rc"; exit 3; fi

BATCH="${BATCH:-32}"
DATAARG=(--patch 2 --data "$DATA/latents.npy" --text_npz "$DATA/text_emb.npz" --split_json "$DATA/split_v2.json" --width 768 --depth 24 --heads 12 --pred v --text_mask --text_dropout 0.1 --ema_decay 0.9995 --grad_checkpoint)
echo "[auto] $(date) smoke pi b$BATCH"
if ! python3 scripts/train_v2_fast.py --arm pi_v2a --v2_op_mode bounded --v2_geo_cap --v2_pos none "${DATAARG[@]}" --steps 200 --batch "$BATCH" --val_every 0 --log_every 50 --out runs/scale/cloud/_smoke_pi; then
  echo "[auto] SMOKE_PI_B32_FAIL -> BATCH=16"
  BATCH=16
  python3 scripts/train_v2_fast.py --arm pi_v2a --v2_op_mode bounded --v2_geo_cap --v2_pos none "${DATAARG[@]}" --steps 200 --batch "$BATCH" --val_every 0 --log_every 50 --out runs/scale/cloud/_smoke_pi16 || { echo "[auto] SMOKE_PI_B16_FAIL"; exit 4; }
fi
echo "[auto] $(date) smoke dit b$BATCH"
python3 scripts/train_v2_fast.py --arm dit "${DATAARG[@]}" --steps 200 --batch "$BATCH" --val_every 0 --log_every 50 --out runs/scale/cloud/_smoke_dit || { echo "[auto] SMOKE_DIT_FAIL"; exit 5; }
echo "[auto] $(date) smoke passed; launching serial training BATCH=$BATCH STEPS=${STEPS:-80000} MAXH=${MAXH:-11}"
STEPS="${STEPS:-80000}" MAXH="${MAXH:-11}" BATCH="$BATCH" bash runs/scale/bundle/train_scale.sh
echo "[auto] $(date) TRAIN_DONE rc=$?"
