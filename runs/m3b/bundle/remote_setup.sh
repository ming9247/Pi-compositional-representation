#!/usr/bin/env bash
# 远程一次性环境脚本：解压代码 + 装 diffusers/transformers（训练本身只需 torch，但数据构建/采样需要）。
set -uo pipefail
cd /home/6rEPEJ/pi
echo "[setup] extract code_bundle"
python3 -c "import zipfile; zipfile.ZipFile('code_bundle.zip').extractall('.')" && echo EXTRACT_OK
ls -d pi scripts configs 2>/dev/null
echo "[setup] pip install diffusers/transformers/accelerate/safetensors"
python3 -m pip install --no-input -q -i https://pypi.tuna.tsinghua.edu.cn/simple \
  diffusers transformers accelerate safetensors pillow numpy || echo PIP_WARN
python3 -c "import diffusers, transformers; print('diffusers', diffusers.__version__, 'transformers', transformers.__version__)" || echo IMPORT_FAIL
echo SETUP_DONE
