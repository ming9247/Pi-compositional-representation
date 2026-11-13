#!/bin/bash
# 阻塞等待云端无人值守 pipeline 完成（训练→采样），最多 ~75min，每 30s 检查。
cd "$HOME/pi" || exit 1
for i in $(seq 1 150); do
  if grep -q "PIPELINE_DONE" runs/_full_pipeline.log 2>/dev/null; then
    echo "PIPELINE_DONE_FOUND"
    tail -n 12 runs/_full_pipeline.log
    ls -la runs/_full_gen.tgz 2>/dev/null
    exit 0
  fi
  # 每 10 次打印一次进度
  if [ $((i % 10)) -eq 0 ]; then
    echo "[$((i*30))s] training_left=$(pgrep -f train_v2_fast | wc -l) log=$(tail -n 1 runs/_full_pipeline.log 2>/dev/null)"
  fi
  sleep 30
done
echo "WAIT_TIMEOUT"
tail -n 20 runs/_full_pipeline.log 2>/dev/null
