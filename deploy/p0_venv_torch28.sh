#!/usr/bin/env bash
set -uo pipefail
cd /home/RakSol/pi
VENV=/home/RakSol/tv
python3 -m venv "$VENV"
source "$VENV/bin/activate"
pip install -U pip -q 2>&1 | tail -2
echo "[venv] try tsinghua pytorch-wheels cu128 ..."
pip install -q torch==2.8.0 --index-url https://mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/cu128 2>&1 | tail -4
if ! python -c "import torch" 2>/dev/null; then
  echo "[venv] tsinghua failed/partial, fallback download.pytorch.org ..."
  pip install -q torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128 2>&1 | tail -4
fi
echo "[venv] versions:"
python -c "import torch,triton;print('torch',torch.__version__,'cuda',torch.version.cuda,'triton',triton.__version__)" 2>&1 | tail -3
echo "===== compile test on venv torch ====="
python -u deploy/p0_compile_test.py 2>&1 | tail -25
echo "[venv] done"
