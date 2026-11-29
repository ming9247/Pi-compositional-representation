#!/usr/bin/env bash
# Scale-1 快照采样 + KID/CLIP（docs/82 §5）：对 snap_{20,40,60,80}k.pt 各 16cap×4seed×30步 采样，
# 再用 eval_kid_clip 对 qwen30k 留出 val 分布算 KID-CLIP / CLIP-score / 多样性。
# 用法（服务器 /root/pi）：bash runs/scale/bundle/scale_snapshot_eval.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
ROOT="${OUTROOT:-runs/scale/cloud}"
OUT="${OUT:-runs/scale/cloud/snap_samples}"
DATA="${DATA:-runs/real/qwen30k}"
STEPS="${SNAPS:-40000 60000 80000}"
CLIPDIR="${CLIPDIR:-openai/clip-vit-large-patch14}"
mkdir -p "$OUT"

for arm in pi_327m dit_314m; do
  for st in $STEPS; do
    ck="$ROOT/$arm/snap_${st}.pt"
    if [ ! -f "$ck" ]; then echo "[skip] $ck"; continue; fi
    d="$OUT/${arm}_${st}"
    echo "=== [snap-sample] $arm @${st} ==="
    python3 scripts/sample_v3.py --ckpt "$arm=$ck" --caps_npz runs/m2/qb/caps16.npz \
      --seeds 0,1,2,3 --steps 30 --cfg 3.0 --save_latents --out "$d"
  done
done

# KID/CLIP per snapshot（gen 目录 = OUT/<arm>_<st>/<arm>）
GENARGS=()
for arm in pi_327m dit_314m; do
  for st in $STEPS; do
    g="$OUT/${arm}_${st}/$arm"
    [ -d "$g" ] && GENARGS+=(--gen "$arm@$st=$g")
  done
done
if [ "${#GENARGS[@]}" -gt 0 ]; then
  echo "=== [KID] vs qwen30k val ==="
  python3 scripts/eval_kid_clip.py "${GENARGS[@]}" \
    --val_latents "$DATA/latents.npy" --split_json "$DATA/split_v2.json" \
    --clip_dir "$CLIPDIR" --out "$ROOT/kid_clip_by_step.json" || echo "WARN kid failed"
  cat "$ROOT/kid_clip_by_step.json" 2>/dev/null || true
fi
echo "=== [snapshot eval done] $OUT ==="
