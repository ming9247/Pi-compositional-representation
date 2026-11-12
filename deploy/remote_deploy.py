"""一键云端部署（paramiko，密码/密钥 SSH）：上传代码+latent → 装环境 → 训练 π → 回传结果。

在本机用 .venv python 运行（已装 paramiko）：
  D:\\Pi\\.venv\\Scripts\\python.exe D:\\Pi\\deploy\\remote_deploy.py ^
    --host 1.2.3.4 --port 22 --user root --password ****  (或 --key C:\\path\\id_rsa)

它会打印每一步远端输出；训练是长任务。
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import paramiko


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--port", type=int, default=22)
    ap.add_argument("--user", default="root")
    ap.add_argument("--password", default="")
    ap.add_argument("--key", default="")
    ap.add_argument("--local_root", default=r"D:\Pi")
    ap.add_argument("--remote_root", default="/root/pi")
    ap.add_argument("--steps", type=int, default=150000)
    ap.add_argument("--target", type=int, default=60000000)
    ap.add_argument("--upload_vae", action="store_true", help="如需上传本地 VAE 而非云端下载")
    ap.add_argument("--skip_train", action="store_true")
    args = ap.parse_args()

    R = args.remote_root
    lr = args.local_root
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    print(f"connecting {args.user}@{args.host}:{args.port} ...")
    ssh.connect(hostname=args.host, port=args.port, username=args.user,
                password=args.password or None, key_filename=args.key or None,
                timeout=30, banner_timeout=30, auth_timeout=30)
    sftp = ssh.open_sftp()

    def run(cmd, timeout=None):
        print(f"\n$ {cmd}", flush=True)
        tr = ssh.get_transport()
        ch = tr.open_session()
        ch.exec_command(cmd)
        out = ch.makefile("rb")
        t0 = time.time()
        while True:
            line = out.readline()
            if not line:
                break
            sys.stdout.write(line.decode(errors="replace"))
            sys.stdout.flush()
            if timeout and time.time() - t0 > timeout:
                print("[local timeout - leaving remote running]")
                break
        rc = ch.recv_exit_status()
        print(f"[rc={rc}]", flush=True)
        return rc

    def put(local, remote):
        print(f"upload {local} -> {remote}", flush=True)
        sftp.put(local, remote)

    run(f"mkdir -p {R}/data/guofeng2430 {R}/models/vae {R}/runs")
    put(os.path.join(lr, "deploy", "code_bundle.zip"), f"{R}/code_bundle.zip")
    d = os.path.join(lr, "runs", "real", "guofeng2430")
    for f in ("latents.npy", "manifest.json", "caps.json"):
        put(os.path.join(d, f), f"{R}/data/guofeng2430/{f}")
    if args.upload_vae:
        put(r"D:\ComfyUI-aki-v1.4\ComfyUI-aki-v1.4\models\vae\vae-ft-mse-840000-ema-pruned.safetensors",
            f"{R}/models/vae/vae-ft-mse-840000-ema-pruned.safetensors")

    run(f"cd {R} && unzip -o code_bundle.zip")
    run(f"bash {R}/deploy/remote_setup.sh {R}", timeout=1800)

    if not args.skip_train:
        run(f"ROOT={R} DATA={R}/data/guofeng2430 OUT={R}/runs STEPS={args.steps} "
            f"TARGET={args.target} bash {R}/deploy/remote_train_pi.sh", timeout=6 * 3600)

    # 回传
    local_out = os.path.join(lr, "runs", "cloud")
    os.makedirs(local_out, exist_ok=True)
    try:
        sftp.stat(f"{R}/runs/results.tgz")
        print("download results.tgz ...")
        sftp.get(f"{R}/runs/results.tgz", os.path.join(local_out, "results.tgz"))
        print("saved", os.path.join(local_out, "results.tgz"))
    except IOError:
        print("WARN: 未找到 results.tgz")

    sftp.close()
    ssh.close()
    print("\nDONE remote_deploy")


if __name__ == "__main__":
    main()
