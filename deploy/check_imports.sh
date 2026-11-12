#!/usr/bin/env bash
set -uo pipefail
cd /home/RakSol/pi
source deploy/runenv.sh
python3 - <<'PY'
import torch, diffusers, transformers, safetensors
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("diffusers", diffusers.__version__)
print("transformers", transformers.__version__)
print("safetensors", safetensors.__version__)
PY
echo "[imports] rc=$?"
