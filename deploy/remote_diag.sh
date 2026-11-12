#!/usr/bin/env bash
echo "=== cache files ==="
find /home/RakSol/pi/.cache/hf -maxdepth 5 -type f 2>/dev/null | head -40
echo "=== size now / 6s later ==="
du -sb /home/RakSol/pi/.cache/hf 2>/dev/null
sleep 6
du -sb /home/RakSol/pi/.cache/hf 2>/dev/null
echo "=== proc 1419 io ==="
cat /proc/1419/io 2>/dev/null
echo "=== hf_xet ==="
python3 -c 'import hf_xet; print("hf_xet", hf_xet.__version__)' 2>&1 | tail -1
echo "=== reachability hf-mirror ==="
curl -s -o /dev/null -w "%{http_code} %{time_total}s\n" --max-time 15 https://hf-mirror.com 2>&1 | tail -1
