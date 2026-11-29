#!/usr/bin/env bash
# 快速重建 qwen30k：VAE 已缓存/复用（A 已有 latents → --skip_vae）；CLIP 只取需要文件；VAE 编码用大批量。
set -uo pipefail
cd "$(dirname "$0")/../../.."
ROOT="$(pwd)"
PY=python3
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DISABLE_XET=1
export PI_VAE_HF="${PI_VAE_HF:-stabilityai/sd-vae-ft-mse}"
export PI_CLIP_LOCAL="${PI_CLIP_LOCAL:-}"     # 空 => 用 HF 仓库 id openai/clip-vit-large-patch14（勿用 Windows 默认路径）
TARDIR=data/qwen_image/tars; METADIR=data/qwen_image/meta
BATCH="${BATCH:-64}"
echo "[fast] $(date) prefetch CLIP (needed files only, plain https)"
$PY - <<'PY' || echo "[fast] CLIP prefetch failed; prep will fetch needed files"
from huggingface_hub import snapshot_download
snapshot_download('openai/clip-vit-large-patch14', allow_patterns=['*.json', '*.txt', '*.safetensors'])
print('[fast] clip cached (needed)')
PY
echo "[fast] $(date) build qwen15k (A) batch $BATCH (skip_vae reuse latents)"
$PY scripts/prep_qwen_dataset.py --tar "$TARDIR/diffusion_db.tar.part_aa" --captions "$METADIR/image_captions.jsonl" \
  --images "$ROOT/data/qwen_image/images_partA" --out "$ROOT/runs/real/qwen15k" --n 15000 --batch "$BATCH" --skip_vae || exit 11
echo "[fast] $(date) build qwen30k_b (B) batch $BATCH"
$PY scripts/prep_qwen_dataset.py --tar "$TARDIR/diffusion_db.tar.part_ab" --captions "$METADIR/image_captions.jsonl" \
  --images "$ROOT/data/qwen_image/images_partB" --out "$ROOT/runs/real/qwen30k_b" --n 15000 --batch "$BATCH" || exit 12
echo "[fast] $(date) merge qwen30k"
$PY scripts/build_qwen30k.py --a "$ROOT/runs/real/qwen15k" --b "$ROOT/runs/real/qwen30k_b" --out "$ROOT/runs/real/qwen30k" || exit 13
echo "[fast] $(date) DONE qwen30k"
