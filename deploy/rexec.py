"""在云端会话上执行一条 shell 命令（paramiko）。用法：python deploy/rexec.py "<cmd>" ["<cmd2>"]"""
import sys
sys.path.insert(0, r"D:\Pi\deploy")
import cloud_ctrl as CC

s = CC._load_sessions()[0]
c = CC._client(s)
cmds = sys.argv[1:] or ["echo hello"]
for cmd in cmds:
    rc, out = CC._run(c, cmd, timeout=1800)
    print(f"\n$ {cmd}\n[rc={rc}]\n{out}")
c.close()
