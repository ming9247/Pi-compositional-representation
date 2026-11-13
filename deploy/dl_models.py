"""下载正式 A 组各臂 model.pt 到本地 runs/_full/<run>/model.pt（跳过已存在）。
用法：python deploy/dl_models.py [run1 run2 ...]
"""
import os
import sys
import time
sys.path.insert(0, r"D:\Pi\deploy")
import cloud_ctrl as CC

RUNS = sys.argv[1:] or ["pi_v2a_s1", "pi_v2b_s0", "pi_s0", "dit_s0", "mmdit_s0"]
s = CC._load_sessions()[0]
c = CC._client(s); f = c.open_sftp()
for run in RUNS:
    dst_dir = os.path.join(r"D:\Pi\runs\_full", run); os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, "model.pt")
    if os.path.exists(dst) and os.path.getsize(dst) > 1e8:
        print(f"[{run}] exists {os.path.getsize(dst)/1e6:.0f}MB, skip"); continue
    t = time.time()
    try:
        f.get(f"pi/runs/_full/{run}/model.pt", dst)
        sz = os.path.getsize(dst); dt = time.time() - t
        print(f"[{run}] {sz/1e6:.0f}MB {dt:.1f}s {sz/1e6/dt:.2f}MB/s")
    except Exception as e:
        print(f"[{run}] ERR {e!r}")
f.close(); c.close()
print("DONE dl_models")
