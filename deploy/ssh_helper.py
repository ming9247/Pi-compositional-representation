"""通用 SSH 助手：连远端执行命令 / 上传下载。

用法（.venv python，已装 paramiko）：
  python ssh_helper.py probe
  python ssh_helper.py run "cmd1" "cmd2" ...
  python ssh_helper.py put <local> <remote>
  python ssh_helper.py get <remote> <local>

连接参数优先从环境变量读取：CS_HOST CS_PORT CS_USER CS_PW
否则回退到 secrets/cephalon.json 同目录的 ssh_session.json（下次写）。
"""
from __future__ import annotations
import json, os, sys, time
import paramiko

SESS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ssh_session.json")


def load_conn():
    host = os.environ.get("CS_HOST")
    if host:
        return dict(host=host, port=int(os.environ.get("CS_PORT", "22")),
                    user=os.environ.get("CS_USER", "root"),
                    pw=os.environ.get("CS_PW", ""))
    with open(SESS, encoding="utf-8") as f:
        d = json.load(f)
    return dict(host=d["host"], port=int(d["port"]), user=d["user"], pw=d.get("password", ""))


def connect(conn):
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(hostname=conn["host"], port=conn["port"], username=conn["user"],
              password=conn["pw"] or None, timeout=25, banner_timeout=25, auth_timeout=25)
    return c


def run(c, cmd, timeout=120):
    tr = c.get_transport()
    ch = tr.open_session()
    ch.exec_command(cmd)
    ch.settimeout(timeout)
    out = ch.makefile("rb")
    buf = []
    t0 = time.time()
    while True:
        line = out.readline()
        if not line:
            break
        buf.append(line.decode(errors="replace"))
        if time.time() - t0 > timeout:
            buf.append("[local read timeout - leaving remote running]\n")
            break
    rc = ch.recv_exit_status()
    return rc, "".join(buf)


def main():
    conn = load_conn()
    cmd = sys.argv[1] if len(sys.argv) > 1 else "probe"
    if cmd == "probe":
        c = connect(conn)
        steps = [
            "whoami; echo HOME=$HOME; pwd; id",
            "touch $HOME/_wtest && echo WRITE_OK && rm -f $HOME/_wtest",
            "python3 -V; which python3",
            "python3 -c \"import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')\"",
            "python3 -c \"import diffusers;print('diffusers',diffusers.__version__)\"",
            "python3 -c \"import transformers;print('transformers',transformers.__version__)\"",
            "pip3 --version",
            "nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader",
        ]
        for s in steps:
            rc, o = run(c, s, timeout=90)
            print(f"$ {s}\n  rc={rc} {o.strip()}".replace("\n", "\n  "))
        c.close()
        return
    if cmd == "run":
        c = connect(conn)
        for s in sys.argv[2:]:
            rc, o = run(c, s)
            print(f"$ {s}\n{o}\n[rc={rc}]")
        c.close()
        return
    if cmd == "put":
        c = connect(conn)
        sftp = c.open_sftp()
        sftp.put(sys.argv[2], sys.argv[3])
        print("uploaded", sys.argv[2], "->", sys.argv[3])
        sftp.close(); c.close(); return
    if cmd == "get":
        c = connect(conn)
        sftp = c.open_sftp()
        sftp.get(sys.argv[2], sys.argv[3])
        print("downloaded", sys.argv[2], "->", sys.argv[3])
        sftp.close(); c.close(); return
    print("unknown cmd")


if __name__ == "__main__":
    main()
