#!/usr/bin/env bash
# 从 part_aa+part_ab 拼接的完整 tar 中，跳过前 SKIP 张（A 已用），取下一批 15k 建 qwen30k_b，再合并 qwen30k。
set -uo pipefail
cd "$(dirname "$0")/../../.."
ROOT="$(pwd)"
PY=python3
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DISABLE_XET=1
export PI_VAE_HF="${PI_VAE_HF:-stabilityai/sd-vae-ft-mse}"
export PI_CLIP_LOCAL="${PI_CLIP_LOCAL:-}"
TARDIR=data/qwen_image/tars; METADIR=data/qwen_image/meta
FULL="$TARDIR/diffusion_db.full.tar"
BATCH="${BATCH:-64}"; SKIP="${SKIP:-15450}"
rm -rf "$ROOT/data/qwen_image/images_partB"
if [ ! -f "$FULL" ]; then
  echo "[b] $(date) concat part_aa+part_ab -> full.tar"
  cat "$TARDIR/diffusion_db.tar.part_aa" "$TARDIR/diffusion_db.tar.part_ab" > "$FULL"
fi
ls -la "$FULL"
echo "[b] $(date) build qwen30k_b (skip first $SKIP images) batch $BATCH"
$PY scripts/prep_qwen_dataset.py --tar "$FULL" --skip_n_images "$SKIP" --captions "$METADIR/image_captions.jsonl" \
  --images "$ROOT/data/qwen_image/images_partB" --out "$ROOT/runs/real/qwen30k_b" --n 15000 --batch "$BATCH" || exit 12
echo "[b] $(date) merge qwen30k"
$PY scripts/build_qwen30k.py --a "$ROOT/runs/real/qwen15k" --b "$ROOT/runs/real/qwen30k_b" --out "$ROOT/runs/real/qwen30k" || exit 13
echo "[b] $(date) DONE qwen30k"
