#!/bin/bash
# F1 C2 采样：32 caption × 4 seeds = 128 图/臂，40 步，CFG 1.0；输出 latents 供 R。
# 用法：bash deploy/f1_sample_c2.sh [setgen_ckpt] [dit_ckpt] [outdir]
set -u
cd "$HOME/pi" || exit 1
source deploy/runenv.sh 2>/dev/null || true
export PI_VAE_PATH="${PI_VAE_PATH:-$HOME/pi/models/vae/vae-ft-mse-840000-ema-pruned.safetensors}"
export PI_VAE_CFG="${PI_VAE_CFG:-$HOME/pi/configs/vae_sd15.json}"
export PYTHONUNBUFFERED=1

SETGEN=${1:-runs/f1_setgen/c1/setgen_s0/model_best.pt}
DIT=${2:-runs/f1_setgen/c1/dit_s0/model_best.pt}
OUT=${3:-runs/f1_setgen/c2/gen}
mkdir -p "$OUT"
echo "[f1_sample_c2] setgen=$SETGEN dit=$DIT out=$OUT" | tee "$OUT/sample.log"
python3 scripts/sample_v3.py \
  --ckpt "setgen=$SETGEN" --ckpt "dit=$DIT" \
  --caps_npz runs/upload/eval_caps_v2_emb.npz \
  --n 1 --seeds 0,1,2,3 --steps 40 --cfg 1.0 \
  --save_latents --out "$OUT" >> "$OUT/sample.log" 2>&1
rc=$?
echo "SAMPLE_DONE c2 exit=$rc" >> "$OUT/sample.log"
exit "$rc"
