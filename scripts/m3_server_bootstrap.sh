#!/usr/bin/env bash
# M3 服务器端引导：在云端 SSH 机器上装依赖 + 从 ModelScope 原始镜像下载训练集并构建 qwen15k。
# 用法（服务器上，代码已解压到 /root/pi 且已放置本脚本）：
#   PI_ROOT=/root/pi bash scripts/m3_server_bootstrap.sh
#   # 可选：SKIP_PIP=1 跳过装依赖；PI_VAE_HF / PI_CLIP_LOCAL 覆盖模型源
set -euo pipefail
ROOT="${PI_ROOT:-/root/pi}"
PY="${PYTHON:-python3}"
cd "$ROOT"
BASE="https://www.modelscope.cn/datasets/DiffSynth-Studio/Qwen-Image-Self-Generated-Dataset/resolve/master"
TARDIR="$ROOT/data/qwen_image/tars"
METADIR="$ROOT/data/qwen_image/meta"
IMGDIR="$ROOT/data/qwen_image/images"
mkdir -p "$TARDIR" "$METADIR" "$IMGDIR"

dl() { # dl <url> <out>
  local url="$1" out="$2"
  if [ -f "$out" ] && [ "$(stat -c%s "$out" 2>/dev/null || echo 0)" -gt 1000 ]; then
    echo "[skip] $(basename "$out") exists"; return 0
  fi
  echo "[dl] $url"
  if command -v curl >/dev/null 2>&1; then
    curl -L --retry 6 --retry-delay 3 -C - -o "$out" "$url"
  else
    python - "$url" "$out" <<'PY'
import sys,urllib.request
url,out=sys.argv[1],sys.argv[2]
urllib.request.urlretrieve(url,out)
PY
  fi
}

if [ "${SKIP_PIP:-0}" != "1" ]; then
  echo "[pip] installing deps (torch cu128 for sm_120 / 5090)"
  $PY -m pip install -U pip
  $PY -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128 || \
    echo "WARN: torch cu128 install failed; check base image torch"
  $PY -m pip install diffusers transformers safetensors accelerate pillow numpy
fi

dl "$BASE/image_captions.jsonl" "$METADIR/image_captions.jsonl"
dl "$BASE/tars/diffusion_db.tar.part_aa" "$TARDIR/diffusion_db.tar.part_aa"

export PI_VAE_HF="${PI_VAE_HF:-stabilityai/sd-vae-ft-mse}"
export PI_CLIP_LOCAL="${PI_CLIP_LOCAL:-}"   # 空 => 用 HF openai/clip-vit-large-patch14
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

echo "[build] qwen15k from part_aa"
$PY scripts/prep_qwen_dataset.py \
  --tar "$TARDIR/diffusion_db.tar.part_aa" \
  --captions "$METADIR/image_captions.jsonl" \
  --images "$IMGDIR" \
  --out "$ROOT/runs/real/qwen15k" \
  --n 15000 --batch 16

echo "[done] qwen15k built at $ROOT/runs/real/qwen15k"
