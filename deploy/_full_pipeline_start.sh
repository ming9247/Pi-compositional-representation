#!/bin/bash
# 后台启动无人值守 pipeline（等训练→采样），立即返回。
set -u
cd "$HOME/pi" || exit 1
nohup bash deploy/_full_pipeline.sh > runs/_full_pipeline.log 2>&1 &
echo "pipeline pid=$!"
sleep 2
head -n 3 runs/_full_pipeline.log 2>/dev/null
