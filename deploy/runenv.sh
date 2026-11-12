# 5090(sm_120) 训练/采样统一环境：source 本文件后再跑 python，torch.compile 才可用
# 用法： source /home/RakSol/pi/deploy/runenv.sh
DL="/usr/local/lib/python3.10/dist-packages"
LP="$DL/cusparselt/lib"
for d in "$DL"/nvidia/*/lib "$HOME"/.local/lib/python3.10/site-packages/nvidia/*/lib; do
  [ -d "$d" ] && LP="$LP:$d"
done
export LD_LIBRARY_PATH="$LP:${LD_LIBRARY_PATH:-}"
export HF_HOME="$HOME/pi/.cache/hf"
export HF_HUB_DISABLE_XET=1
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTHONUNBUFFERED=1
# torch.compile 提速在 torch 2.7.1+cu128 / triton 3.3.1 下验证可用（约 1.8x）
