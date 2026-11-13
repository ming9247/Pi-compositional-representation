"""把本地 shell 脚本上传到云端 ~/pi/_run_remote.sh 并用 bash 执行，回传输出（带 SSH 连接重试）。
用法：python deploy/remote_run_script.py <local_sh> [timeout_sec]
"""
import os
import sys
import time
sys.path.insert(0, r"D:\Pi\deploy")
import cloud_ctrl as CC

local = sys.argv[1]
timeout = int(sys.argv[2]) if len(sys.argv) > 2 else 1800
s = CC._load_sessions()[0]

c = None
for k in range(8):
    try:
        c = CC._client(s)
        break
    except Exception as e:
        print(f"  [ssh retry {k+1}] {e!r}", flush=True)
        time.sleep(15)
if c is None:
    raise SystemExit("SSH connect failed after retries")
sftp = c.open_sftp()
sftp.put(local, "pi/_run_remote.sh")
sftp.close()
rc, out = CC._run(c, "cd ~/pi && bash _run_remote.sh", timeout=timeout)
print(f"[rc={rc}]\n{out}")
c.close()
