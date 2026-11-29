#!/usr/bin/env bash
# Scale-1 采样 + 指标 + 盲评拼图（docs/82 §5）：两臂 model_best.pt，16cap×4seed×30步 cfg3.0。
# 用法（服务器 /root/pi）：bash runs/scale/bundle/sample_eval_scale.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT="${OUT:-runs/scale/cloud/samples}"
CAPS="${CAPS:-runs/m2/qb/caps16.npz}"
ROOT="${OUTROOT:-runs/scale/cloud}"

for spec in "pi_327m=$ROOT/pi_327m_s0/model_best.pt" "dit_314m=$ROOT/dit_314m_s0/model_best.pt"; do
  name="${spec%%=*}"; ck="${spec#*=}"
  if [ ! -f "$ck" ]; then echo "[skip] $name (no ckpt: $ck)"; continue; fi
  echo "=== [sample] $name ($ck) ==="
  python3 scripts/sample_v3.py --ckpt "$name=$ck" \
    --caps_npz "$CAPS" --seeds 0,1,2,3 --steps 30 --cfg 3.0 --save_latents --out "$OUT"
  python3 scripts/m2_qb_metrics.py --dir "$OUT/$name" || echo "WARN metrics $name"
  python3 scripts/m2_qb_blindsheet.py --dir "$OUT/$name" --out "$ROOT/blind/$name" || echo "WARN blind $name"
done
echo "=== [sample+metrics+blind done] $OUT ==="
