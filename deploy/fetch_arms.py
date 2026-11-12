"""从云端同一台机器拉取三臂的 model.pt / loss.csv / train.log 到本地 runs/cloud/<arm>/。
用 .venv python 运行（paramiko）。
"""
import os
import sys

sys.path.insert(0, r"D:\Pi\deploy")
import cloud_ctrl as CC

ARMS = ["pi", "dit", "mmdit"]
LOCAL_ROOT = r"D:\Pi\runs\cloud"

s = CC._load_sessions()[0]
c = CC._client(s)
sftp = c.open_sftp()
for arm in ARMS:
    remote_dir = "pi/runs/cloud/%s" % arm
    dst = os.path.join(LOCAL_ROOT, arm)
    os.makedirs(dst, exist_ok=True)
    for fn in ("model.pt", "loss.csv", "train.log"):
        try:
            sftp.get("%s/%s" % (remote_dir, fn), os.path.join(dst, fn))
            sz = os.path.getsize(os.path.join(dst, fn))
            print("[%s] got %-10s %d bytes" % (arm, fn, sz))
        except Exception as e:
            print("[%s] MISS %-10s %r" % (arm, fn, e))
sftp.close()
c.close()
print("DONE fetch")
