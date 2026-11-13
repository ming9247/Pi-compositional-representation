#!/bin/bash
set -u
cd "$HOME/pi" || exit 1
if python3 -c "import diffusers" 2>/dev/null; then
  echo "HAVE diffusers $(python3 -c 'import diffusers;print(diffusers.__version__)')"
else
  echo "installing diffusers..."
  python3 -m pip install -q "diffusers==0.29.1" safetensors 2>&1 | tail -3
  python3 -c "import diffusers;print('installed',diffusers.__version__)"
fi
python3 -c "import transformers;print('transformers',transformers.__version__)" 2>/dev/null || echo "no transformers (采样用 caps_npz 不需)"
