# 5090/4090 训练/采样统一环境：source 本文件后再跑 python
# 用法： source ~/pi/deploy/runenv.sh
LP=""
for base in "/usr/local/lib/python3.10/dist-packages" "$HOME/.local/lib/python3.10/site-packages"; do
  for d in "$base"/nvidia/*/lib "$base"/torch/lib "$base"/cusparselt/lib; do
    [ -d "$d" ] && LP="$LP:$d"
  done
done
export LD_LIBRARY_PATH="${LP#:}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HOME="$HOME/pi/.cache/hf"
export HF_HUB_DISABLE_XET=1
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTHONUNBUFFERED=1
