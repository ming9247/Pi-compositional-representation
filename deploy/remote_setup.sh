#!/usr/bin/env bash
# 云端环境（尽量复用实例自带 torch，避免重装 2.5GB）。
# 用法： bash remote_setup.sh [ROOT]
set -euo pipefail
ROOT="${1:-/root/pi}"
mkdir -p "$ROOT"; cd "$ROOT"

if python3 -c "import torch" >/dev/null 2>&1; then
  PY="python3"
  echo "[setup] 复用系统 python: $(python3 -V 2>&1) | torch $(python3 -c 'import torch;print(torch.__version__)' 2>/dev/null)"
  python3 -m pip install -q --upgrade diffusers transformers safetensors accelerate huggingface_hub || \
    python3 -m pip install -q --break-system-packages --upgrade diffusers transformers safetensors accelerate huggingface_hub
else
  echo "[setup] 未检测到 torch，跳过（请确认镜像内置 torch，否则手动装 torch cu128）"
fi

cat > "$ROOT/activate.sh" <<EOF
export PY="$(command -v python3)"
export PI_VAE_HF="\${PI_VAE_HF:-stabilityai/sd-vae-ft-mse}"
export PI_VAE_PATH="$ROOT/models/vae/vae-ft-mse-840000-ema-pruned.safetensors"
export HF_ENDPOINT="\${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="$ROOT/.cache/hf"
EOF
source "$ROOT/activate.sh"
echo "[setup] 自检："
python3 - <<'PY'
import torch, diffusers, transformers, safetensors
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print("diffusers", diffusers.__version__, "transformers", transformers.__version__)
PY
echo "DONE setup"
