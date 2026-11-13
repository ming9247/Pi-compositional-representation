#!/bin/bash
# 云端采样：6 臂 × 6 caption × 4 seed，40 步；用预计算文本嵌入(caps_npz) + 上传的 VAE。
# 产物 tar 到 runs/_full_gen.tgz 供回传本地评测。
set -u
cd "$HOME/pi" || exit 1
export PYTHONUNBUFFERED=1
export PI_VAE_PATH="$HOME/pi/.cache/vae.safetensors"
export PI_VAE_CFG="$HOME/pi/configs/vae_sd15.json"
echo "=== ensure diffusers ==="
python3 -c "import diffusers" 2>/dev/null || python3 -m pip install -q "diffusers==0.29.1" safetensors 2>&1 | tail -3
python3 -c "import diffusers;print('diffusers',diffusers.__version__)"
ls -la "$PI_VAE_PATH" runs/eval/gen_text.npz 2>/dev/null
CK=""
for out in pi_v2a_s0 pi_v2a_s1 pi_v2b_s0 pi_s0 dit_s0 mmdit_s0; do
  CK="$CK --ckpt $out=runs/_full/$out/model.pt"
done
echo "=== sample ==="
python3 scripts/sample_v3.py $CK --caps_npz runs/eval/gen_text.npz --n 1 --seeds 0,1,2,3 --steps 40 --out runs/_full_gen
echo "=== tar ==="
tar czf runs/_full_gen.tgz -C runs/_full_gen .
ls -la runs/_full_gen.tgz
echo "SAMPLE_DONE"
