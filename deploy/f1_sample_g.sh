#!/bin/bash
# F1 G 阶段采样：512 caption × 1 seed，40 步，CFG 由 select_cfg 结果传入。
# 用法：CFG=1.5 bash deploy/f1_sample_g.sh [setgen_ckpt] [dit_ckpt] [outdir]
set -u
cd "$HOME/pi" || exit 1
source deploy/runenv.sh 2>/dev/null || true
export PI_VAE_PATH="${PI_VAE_PATH:-$HOME/pi/models/vae/vae-ft-mse-840000-ema-pruned.safetensors}"
export PI_VAE_CFG="${PI_VAE_CFG:-$HOME/pi/configs/vae_sd15.json}"
export PYTHONUNBUFFERED=1

SETGEN=${1:-runs/f1_setgen/c1/setgen_s0/model_best.pt}
DIT=${2:-runs/f1_setgen/c1/dit_s0/model_best.pt}
OUT=${3:-runs/f1_setgen/gen512}
CFG=${CFG:-1.0}
mkdir -p "$OUT"
echo "[f1_sample_g] setgen=$SETGEN dit=$DIT out=$OUT cfg=$CFG" | tee "$OUT/sample.log"
python3 scripts/sample_v3.py \
  --ckpt "setgen=$SETGEN" --ckpt "dit=$DIT" \
  --caps_npz runs/upload/caps_c3_512_emb.npz \
  --n 1 --seeds 0 --steps 40 --cfg "$CFG" \
  --save_latents --out "$OUT" >> "$OUT/sample.log" 2>&1
rc=$?
echo "SAMPLE_DONE g exit=$rc" >> "$OUT/sample.log"
exit "$rc"
