"""M3 远程 SSH 助手（paramiko）：连接 5090，探测环境 / 上传代码 / 执行命令。

用法:
  python scripts/m3_remote.py probe
  python scripts/m3_remote.py put <local> <remote>
  python scripts/m3_remote.py run "<shell cmd>"
连接信息从 runs/cloud/cephalon_state.json 最近一条 5090 取，或用环境变量 M3_HOST/M3_PORT/M3_USER/M3_PASS 覆盖。
"""
import json
import os
import sys
import time

import paramiko

STATE = r"D:\Pi\runs\cloud\cephalon_state.json"


def conn_info():
    h = os.environ.get("M3_HOST")
    if h:
        return h, int(os.environ.get("M3_PORT", "22")), os.environ["M3_USER"], os.environ["M3_PASS"]
    # 从 state 取最后一条有 supplying urls 的（这里直接用已知值兜底）
    return ("wp08.unicorn.org.cn", 39523, "cme5g3", "ewhhLw07fT")


def client():
    h, p, u, pw = conn_info()
    last = None
    for k in range(5):
        try:
            c = paramiko.SSHClient()
            c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            c.connect(h, port=p, username=u, password=pw, timeout=30,
                      banner_timeout=30, auth_timeout=30)
            return c
        except Exception as e:
            last = e
            time.sleep(4 + 4 * k)
    raise last


def run(c, cmd, timeout=120):
    stdin, stdout, stderr = c.exec_command(cmd, timeout=timeout, get_pty=False)
    out = stdout.read().decode("utf-8", "replace")
    err = stderr.read().decode("utf-8", "replace")
    rc = stdout.channel.recv_exit_status()
    return rc, out, err


def main():
    action = sys.argv[1]
    c = client()
    if action == "probe":
        cmds = [
            "uname -a; nproc; free -g | head -2; df -h /root 2>/dev/null || df -h /",
            "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv",
            "which python3; python3 -V; python3 -c 'import torch;print(\"torch\",torch.__version__,\"cuda\",torch.cuda.is_available())' 2>&1 | tail -3",
            "python3 -c 'import diffusers;print(\"diffusers\",diffusers.__version__)' 2>&1 | tail -1",
            "whoami; pwd; ls -la /root 2>/dev/null | head",
        ]
        for cmd in cmds:
            rc, out, err = run(c, cmd)
            print(f"$ {cmd}\n[rc={rc}]\n{out}{('-ERR-'+err) if err.strip() else ''}\n")
    elif action == "get":
        remote, local = sys.argv[2], sys.argv[3]
        os.makedirs(os.path.dirname(local), exist_ok=True)
        sftp = c.open_sftp()
        sftp.get(remote, local)
        print("downloaded", remote, "->", local, os.path.getsize(local), "bytes")
        sftp.close()
    elif action == "put":
        local, remote = sys.argv[2], sys.argv[3]
        sftp = c.open_sftp()
        sftp.put(local, remote)
        print("uploaded", local, "->", remote, os.path.getsize(local), "bytes")
        sftp.close()
    elif action == "runbg":
        cmd = sys.argv[2]
        c.exec_command(cmd, timeout=10)
        time.sleep(2)
        print("launched (bg)")
    elif action == "run":
        cmd = sys.argv[2]
        rc, out, err = run(c, cmd, timeout=int(os.environ.get("M3_TIMEOUT", "300")))
        print(f"[rc={rc}]")
        print(out)
        if err.strip():
            print("--- stderr ---")
            print(err)
    c.close()


if __name__ == "__main__":
    main()
