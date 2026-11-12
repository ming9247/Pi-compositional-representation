#!/usr/bin/env bash
# 云端训练主脚本：π 60M（参数对齐）× 文本 CLIP × con+gc，另附 DiT/MMDiT 对照与采样。
# 用法： ROOT=/root/pi DATA=$ROOT/data/guofeng2430 bash remote_train.sh
set -euo pipefail
ROOT="${ROOT:-/root/pi}"
DATA="${DATA:-$ROOT/data/guofeng2430}"
OUT="${OUT:-$ROOT/runs}"
PY="$ROOT/venv/bin/python"
source "$ROOT/activate.sh" || true
mkdir -p "$OUT"
cd "$ROOT"

echo "================ 0) CLIP 文本通路 100 步冒烟 ================"
"$PY" scripts/train_v2.py --arm pi --data "$DATA/latents.npy" --text_mode clip \
  --captions_file "$DATA/caps.json" --aux con,gc --steps 100 --batch 16 \
  --width 256 --depth 6 --log_every 20 --out "$OUT/smoke_clip"
# 若上面报错，说明 CLIP 权重下载/路径有问题，先修好再继续。

TARGET=${TARGET:-60000000}
STEPS=${STEPS:-300000}
echo "================ 1) π 主实验（参数对齐 ${TARGET}，${STEPS} 步） ================"
"$PY" scripts/train_v2.py --arm pi --data "$DATA/latents.npy" --text_mode clip \
  --captions_file "$DATA/caps.json" --aux con,gc --steps "$STEPS" --batch 32 \
  --depth 10 --match_params_to "$TARGET" --log_every 2000 --max_hours 10 \
  --out "$OUT/pi_full"

echo "================ 2) 对照 DiT / MMDiT（同参数/同数据/同文本） ================"
"$PY" scripts/train_v2.py --arm dit   --data "$DATA/latents.npy" --text_mode clip \
  --captions_file "$DATA/caps.json" --steps "$STEPS" --batch 32 --depth 10 \
  --match_params_to "$TARGET" --log_every 2000 --max_hours 10 --out "$OUT/dit_full"
"$PY" scripts/train_v2.py --arm mmdit --data "$DATA/latents.npy" --text_mode clip \
  --captions_file "$DATA/caps.json" --steps "$STEPS" --batch 32 --depth 10 \
  --match_params_to "$TARGET" --log_every 2000 --max_hours 10 --out "$OUT/mmdit_full"

echo "================ 3) 采样出图（CFG） ================"
for arm in pi dit mmdit; do
  "$PY" scripts/sample_v2.py --ckpt "$OUT/${arm}_full/model.pt" --n 16 --steps 50 \
    --caption "一个白衣古风女子，站在桃花树下，柔光，高细节" --cfg 2.5 \
    --out "$OUT/${arm}_full/samples" || echo "sample $arm failed (若 clip 未就绪可忽略)"
done

echo "ALL DONE. 结果在 $OUT。回传： bash remote_fetch.sh"
