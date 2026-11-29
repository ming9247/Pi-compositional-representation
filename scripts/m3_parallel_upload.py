"""并行分片 SFTP 上传（带重试+大小校验再合并）。
用法: python scripts/m3_parallel_upload.py <local> <remote> [threads]
"""
import os
import sys
import threading
import time

import paramiko

HOST, PORT, USER, PASS = "wp08.unicorn.org.cn", 39523, "cme5g3", "ewhhLw07fT"
# 允许用环境变量覆盖（M3b 每台机器连接信息不同）
if os.environ.get("M3_HOST"):
    HOST = os.environ["M3_HOST"]
    PORT = int(os.environ.get("M3_PORT", "22"))
    USER = os.environ["M3_USER"]
    PASS = os.environ["M3_PASS"]


def client(tries=5):
    last = None
    for k in range(tries):
        try:
            c = paramiko.SSHClient()
            c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            c.connect(HOST, port=PORT, username=USER, password=PASS,
                      timeout=40, banner_timeout=40, auth_timeout=40)
            return c
        except Exception as e:
            last = e
            time.sleep(3 + 3 * k)
    raise last


def upload_part(local_part, remote_part, idx, total, done, lock):
    for attempt in range(5):
        try:
            cl = client()
            sftp = cl.open_sftp()
            t0 = time.time()
            sftp.put(local_part, remote_part)
            sftp.close(); cl.close()
            with lock:
                done[0] += 1
                print(f"  part {idx} ok {os.path.getsize(local_part)/1e6:.0f}MB "
                      f"{time.time()-t0:.0f}s ({done[0]}/{total})", flush=True)
            return True
        except Exception as e:
            print(f"  part {idx} retry {attempt+1}: {type(e).__name__}", flush=True)
            time.sleep(3 + 2 * attempt)
    return False


def main():
    local, remote = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    size = os.path.getsize(local)
    part = (size + n - 1) // n
    tmpdir = os.path.join(os.path.dirname(local), "_pu_tmp")
    os.makedirs(tmpdir, exist_ok=True)
    rdir, rbase = os.path.dirname(remote), os.path.basename(remote)

    # clean remote old parts+target
    cl = client(); cl.exec_command(f"rm -f {remote} {remote}.part*"); time.sleep(1); cl.close()

    parts = []
    with open(local, "rb") as f:
        for i in range(n):
            p = os.path.join(tmpdir, f"part_{i:02d}")
            remain = min(part, size - i * part)
            if remain <= 0:
                break
            with open(p, "wb") as g:
                g.write(f.read(remain))
            parts.append((i, p))
    print(f"split {size} bytes -> {len(parts)} parts", flush=True)

    done = [0]; lock = threading.Lock(); ok = [True]
    t0 = time.time()
    def run(i, p):
        r = upload_part(p, f"{remote}.part{i:02d}", i, len(parts), done, lock)
        if not r:
            ok[0] = False
    ths = [threading.Thread(target=run, args=ip) for ip in parts]
    for t in ths: t.start()
    for t in ths: t.join()
    if not ok[0]:
        print("UPLOAD_FAILED (some part)", flush=True)
        return 1
    print(f"all parts uploaded {time.time()-t0:.0f}s = {size/(time.time()-t0)/1e6:.1f} MB/s", flush=True)

    cl = client()
    cmd = (f"cd {rdir} && cat {rbase}.part* > {rbase} && rm -f {rbase}.part* && stat -c%s {rbase}")
    stdin, stdout, stderr = cl.exec_command(cmd, timeout=600)
    out = stdout.read().decode().strip(); cl.close()
    got = int(out.splitlines()[-1]) if out.splitlines() else -1
    print(f"server size {got} vs local {size}", flush=True)
    if got != size:
        print("SIZE_MISMATCH", flush=True)
        return 2
    for _i, p in parts:
        os.remove(p)
    os.rmdir(tmpdir)
    print("UPLOAD_OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
