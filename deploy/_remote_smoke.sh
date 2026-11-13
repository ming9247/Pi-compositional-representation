#!/bin/bash
# 远端 A0 冒烟：验证环境 + 跑 20 步小训练，看 val-loss/日志是否正常
set -u
cd "$HOME/pi" || exit 1
export PYTHONUNBUFFERED=1
echo "=== data files ==="
ls -la runs/real/guofeng2430/
echo "=== source runenv + torch ==="
source deploy/runenv.sh 2>/dev/null || true
python3 -c 'import torch;print("torch",torch.__version__,"cuda",torch.cuda.is_available(),"dev",torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")'
echo "=== import arms ==="
python3 -c 'import pi.models.arms_v2 as A;print("arms",list(A._ARMS))'
echo "=== 20-step smoke pi_v2a ==="
rm -rf runs/_a0/smoke
python3 scripts/train_v2_fast.py \
  --arm pi_v2a \
  --data runs/real/guofeng2430/latents.npy \
  --text_npz runs/real/guofeng2430/text_emb.npz \
  --split_json runs/real/guofeng2430/split.json \
  --width 192 --depth 4 --heads 4 \
  --steps 20 --batch 8 --log_every 10 --val_every 10 --val_batch 32 \
  --out runs/_a0/smoke 2>&1 | tail -30
echo "=== smoke val csv ==="
cat runs/_a0/smoke/val_loss.csv 2>/dev/null
echo "SMOKE_DONE"
