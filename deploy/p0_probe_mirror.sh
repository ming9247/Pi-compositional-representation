#!/usr/bin/env bash
set -uo pipefail
echo "=== pip index: download.pytorch.org/whl/cu128 ==="
timeout 60 python3 -m pip index versions torch --index-url https://download.pytorch.org/whl/cu128 2>&1 | head -6
echo "=== pip index: tsinghua pytorch-wheels/cu128 ==="
timeout 60 python3 -m pip index versions torch --index-url https://mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/cu128 2>&1 | head -6
echo "=== pip index: aliyun pytorch-wheels/cu128 ==="
timeout 60 python3 -m pip index versions torch --index-url https://mirrors.aliyun.com/pytorch-wheels/cu128 2>&1 | head -6
echo "=== speed test download.pytorch (HEAD first 8MB) ==="
timeout 40 python3 - <<'PY'
import urllib.request, time
urls=[
 "https://download.pytorch.org/whl/cu128/torch-2.7.0%2Bcu128-cp310-cp310-linux_x86_64.whl",
 "https://mirrors.aliyun.com/pytorch-wheels/cu128/torch-2.7.0%2Bcu128-cp310-cp310-linux_x86_64.whl",
]
for u in urls:
    try:
        req=urllib.request.Request(u, method="GET", headers={"Range":"bytes=0-8388607"})
        t=time.time(); r=urllib.request.urlopen(req, timeout=30); data=r.read(); dt=time.time()-t
        print(u.split('/')[2], "OK", len(data), "bytes in %.2fs = %.2f MB/s"%(dt, len(data)/1e6/max(dt,1e-3)))
    except Exception as e:
        print(u.split('/')[2], "FAIL", repr(e)[:100])
PY
