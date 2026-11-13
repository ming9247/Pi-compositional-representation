"""抓取 A0 各臂的轻量结果文件（val_loss.csv / loss.csv / train.log）到本地 runs/_a0/<arm>/。
用法：python deploy/fetch_a0.py
"""
import os
import sys
sys.path.insert(0, r"D:\Pi\deploy")
import cloud_ctrl as CC

ARMS = ["pi", "pi_v2a", "pi_v2b", "dit", "mmdit"]
LOCAL_ROOT = r"D:\Pi\runs\_a0"
s = CC._load_sessions()[0]
c = CC._client(s)
sftp = c.open_sftp()
for arm in ARMS:
    remote_dir = f"pi/runs/_a0/{arm}"
    dst = os.path.join(LOCAL_ROOT, arm)
    os.makedirs(dst, exist_ok=True)
    for fn in ("val_loss.csv", "loss.csv", "train.log"):
        try:
            sftp.get(f"{remote_dir}/{fn}", os.path.join(dst, fn))
            print(f"[{arm}] got {fn} {os.path.getsize(os.path.join(dst,fn))} bytes")
        except Exception as e:
            print(f"[{arm}] MISS {fn}: {e!r}")
sftp.close(); c.close()
print("DONE fetch_a0")
