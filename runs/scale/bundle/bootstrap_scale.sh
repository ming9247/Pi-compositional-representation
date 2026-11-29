#!/usr/bin/env bash
# Scale-1 服务器端数据引导：从 ModelScope 原始镜像下载 part_aa + part_ab，
# 分别为 A/B 各建 15k（各自独立 images 目录，避免 extract_report 串用），再合并成 qwen30k。
# 用法（服务器 /root/pi，代码已解压）：
#   bash scripts/bootstrap_scale.sh
#   可选：SKIP_PIP=1（torch 已就绪） SKIP_BUILD_A=1（qwen15k 已存在） PI_VAE_HF=... PI_CLIP_LOCAL=...
set -euo pipefail
ROOT="${PI_ROOT:-/root/pi}"
PY="${PYTHON:-python3}"
cd "$ROOT"
BASE="https://www.modelscope.cn/datasets/DiffSynth-Studio/Qwen-Image-Self-Generated-Dataset/resolve/master"
TARDIR="$ROOT/data/qwen_image/tars"
METADIR="$ROOT/data/qwen_image/meta"
IMG_A="$ROOT/data/qwen_image/images_partA"
IMG_B="$ROOT/data/qwen_image/images_partB"
mkdir -p "$TARDIR" "$METADIR" "$IMG_A" "$IMG_B"

dl() { # dl <url> <out>
  local url="$1" out="$2"
  if [ -f "$out" ] && [ "$(stat -c%s "$out" 2>/dev/null || echo 0)" -gt 1000000 ]; then
    echo "[skip] $(basename "$out") exists ($(stat -c%s "$out") bytes)"; return 0
  fi
  echo "[dl] $url"
  if command -v curl >/dev/null 2>&1; then
    curl -L --retry 6 --retry-delay 3 -C - -o "$out" "$url"
  else
    python3 - "$url" "$out" <<'PY'
import sys,urllib.request
url,out=sys.argv[1],sys.argv[2]
urllib.request.urlretrieve(url,out)
PY
  fi
}

if [ "${SKIP_PIP:-0}" != "1" ]; then
  echo "[pip] installing deps (torch cu128 for sm_120/4090)"
  $PY -m pip install -U pip
  $PY -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128 || \
    echo "WARN: torch cu128 install failed; check base image torch"
  $PY -m pip install diffusers transformers safetensors accelerate pillow numpy
fi

dl "$BASE/image_captions.jsonl" "$METADIR/image_captions.jsonl"
dl "$BASE/tars/diffusion_db.tar.part_aa" "$TARDIR/diffusion_db.tar.part_aa"
dl "$BASE/tars/diffusion_db.tar.part_ab" "$TARDIR/diffusion_db.tar.part_ab"

export PI_VAE_HF="${PI_VAE_HF:-stabilityai/sd-vae-ft-mse}"
export PI_CLIP_LOCAL="${PI_CLIP_LOCAL:-}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

if [ "${SKIP_BUILD_A:-0}" != "1" ]; then
  echo "[build] qwen15k <- part_aa"
  $PY scripts/prep_qwen_dataset.py \
    --tar "$TARDIR/diffusion_db.tar.part_aa" --captions "$METADIR/image_captions.jsonl" \
    --images "$IMG_A" --out "$ROOT/runs/real/qwen15k" --n 15000 --batch 16
fi

echo "[build] qwen30k_b <- part_ab"
$PY scripts/prep_qwen_dataset.py \
  --tar "$TARDIR/diffusion_db.tar.part_ab" --captions "$METADIR/image_captions.jsonl" \
  --images "$IMG_B" --out "$ROOT/runs/real/qwen30k_b" --n 15000 --batch 16

echo "[merge] qwen30k = qwen15k(A) + qwen30k_b(B)"
$PY scripts/build_qwen30k.py --a "$ROOT/runs/real/qwen15k" --b "$ROOT/runs/real/qwen30k_b" --out "$ROOT/runs/real/qwen30k"

echo "[done] qwen30k at $ROOT/runs/real/qwen30k"
