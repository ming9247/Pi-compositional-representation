"""抓取正式 A 组轻量产物：6 臂 val_loss/loss/train.log + 采样 tar（PNG）。
用法：python deploy/fetch_full.py
"""
import os
import sys
sys.path.insert(0, r"D:\Pi\deploy")
import cloud_ctrl as CC

RUNS = ["pi_v2a_s0", "pi_v2a_s1", "pi_v2b_s0", "pi_s0", "dit_s0", "mmdit_s0"]
LOCAL = r"D:\Pi\runs\_full"
os.makedirs(LOCAL, exist_ok=True)
s = CC._load_sessions()[0]
c = CC._client(s); sftp = c.open_sftp()
for run in RUNS:
    dst = os.path.join(LOCAL, run); os.makedirs(dst, exist_ok=True)
    for fn in ("val_loss.csv", "loss.csv", "train.log"):
        try:
            sftp.get(f"pi/runs/_full/{run}/{fn}", os.path.join(dst, fn))
            print(f"[{run}] {fn} {os.path.getsize(os.path.join(dst,fn))}")
        except Exception as e:
            print(f"[{run}] MISS {fn} {e!r}")
# gen tar
try:
    sftp.get("pi/runs/_full_gen.tgz", os.path.join(LOCAL, "gen.tgz"))
    print("gen.tgz", os.path.getsize(os.path.join(LOCAL, "gen.tgz")))
except Exception as e:
    print("MISS gen.tgz", repr(e))
sftp.close(); c.close()
print("DONE fetch_full")
