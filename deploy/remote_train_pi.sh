#!/usr/bin/env bash
# π 单臂首轮：CLIP 冒烟 → 15 万步 60M（参数对齐）→ 采样 → 打包。
set -euo pipefail
ROOT="${ROOT:-/root/pi}"
DATA="${DATA:-$ROOT/data/guofeng2430}"
OUT="${OUT:-$ROOT/runs}"
source "$ROOT/activate.sh" || true
PY="${PY:-python3}"
cd "$ROOT"

echo "======== 0) CLIP 文本通路 100 步冒烟 ========"
"$PY" scripts/train_v2.py --arm pi --data "$DATA/latents.npy" --text_mode clip \
  --captions_file "$DATA/caps.json" --aux con,gc --steps 100 --batch 16 \
  --width 256 --depth 6 --log_every 20 --out "$OUT/smoke_clip"

echo "======== 1) π 主训练（60M 对齐，${STEPS:-150000} 步） ========"
"$PY" scripts/train_v2.py --arm pi --data "$DATA/latents.npy" --text_mode clip \
  --captions_file "$DATA/caps.json" --aux con,gc --steps "${STEPS:-150000}" --batch 32 \
  --depth 10 --match_params_to "${TARGET:-60000000}" --log_every 2000 --max_hours 10 \
  --out "$OUT/pi_full"

echo "======== 2) 采样出图 ========"
"$PY" scripts/sample_v2.py --ckpt "$OUT/pi_full/model.pt" --n 16 --steps 50 \
  --caption "一个白衣古风女子，站在桃花树下，柔和光线，高细节" --cfg 2.5 \
  --out "$OUT/pi_full/samples" || echo "sample failed (可后补)"

echo "======== 3) 打包结果 ========"
tar czf "$OUT/results.tgz" -C "$OUT" smoke_clip pi_full 2>/dev/null || true
ls -lh "$OUT/results.tgz" || true
echo "DONE train_pi"
