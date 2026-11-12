#!/usr/bin/env bash
# 远端采样出图（远端已装 diffusers，本地无需回传 VAE）
set -uo pipefail
cd /home/RakSol/pi
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME=/home/RakSol/pi/.cache/hf
export HF_HUB_DISABLE_XET=1
export PI_VAE_HF="${PI_VAE_HF:-stabilityai/sd-vae-ft-mse}"
export PYTHONUNBUFFERED=1
CAP="${CAP:-一个白衣古风女子，站在桃花树下，柔和光线，高细节}"
python3 -u scripts/sample_v2.py --ckpt "${CKPT:-runs/pi_full/model.pt}" --n "${N:-16}" \
  --steps "${SSTEPS:-28}" --caption "$CAP" --cfg "${CFG:-2.5}" --out "${OUT:-runs/pi_full/samples}"
echo "[sample] done rc=$?"
