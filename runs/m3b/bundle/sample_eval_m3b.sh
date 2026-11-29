#!/usr/bin/env bash
# M3b 采样 + 指标（两臂 DiT），需 diffusers + VAE 权重（同 M3）。
# 用法（服务器 /root/pi）：bash runs/m3b/bundle/sample_eval_m3b.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT="${OUT:-runs/m3b/cloud/samples}"
D1="runs/m3b/cloud/dit_D1_w512d24_s0/model_best.pt"
D2="runs/m3b/cloud/dit_D2_w576d20_s0/model_best.pt"

for spec in "dit_D1=$D1" "dit_D2=$D2"; do
  name="${spec%%=*}"; ck="${spec#*=}"
  echo "[M3b] sample $name  ($ck)"
  python scripts/sample_v3.py --ckpt "$name=$ck" \
    --caps_npz runs/m2/qb/caps16.npz --seeds 0,1,2,3 --steps 30 --cfg 3.0 \
    --save_latents --out "$OUT"
  python scripts/m2_qb_metrics.py --dir "$OUT/$name"
  python scripts/m2_qb_blindsheet.py --dir "$OUT/$name" --out "runs/m3b/cloud/blind/$name"
done
echo "[M3b] sample+metrics+blindsheet done -> $OUT"
