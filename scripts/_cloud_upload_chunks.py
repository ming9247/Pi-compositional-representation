"""Upload a large local file to a Jupyter instance in chunks (base64 contents API)."""
from __future__ import annotations

import argparse
import base64
import hashlib
import os
import sys
import time

sys.path.insert(0, r"D:\Pi")
from deploy.jupyter_client import Jupyter


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--password", default="cephalon")
    ap.add_argument("--local", required=True)
    ap.add_argument("--remote", required=True, help="absolute remote path, e.g. /pi/data.npy")
    ap.add_argument("--chunk-mb", type=int, default=64)
    args = ap.parse_args()

    j = Jupyter(args.url, password=args.password)
    size = os.path.getsize(args.local)
    chunk = args.chunk_mb << 20
    n = (size + chunk - 1) // chunk
    remote = args.remote.lstrip("/")
    remote_dir = os.path.dirname(remote)
    j.mkdir(remote_dir)
    j.mkdir(remote_dir + "/chunks")
    print(f"upload {args.local} ({size/1e9:.3f} GB) -> /{remote} in {n} chunks", flush=True)
    t0 = time.time()
    names = []
    with open(args.local, "rb") as f:
        for i in range(n):
            data = f.read(chunk)
            name = f"chunk_{i:04d}.bin"
            b64 = base64.b64encode(data).decode()
            j.api("PUT", f"/api/contents/{remote_dir}/chunks/{name}",
                  {"type": "file", "format": "base64", "content": b64})
            names.append(name)
            done = i + 1
            el = time.time() - t0
            speed = size * done / n / el / 1e6
            print(f"  {done}/{n}  {el:.0f}s  {speed:.1f} MB/s", flush=True)
    cmd = (f"cd /{remote_dir}/chunks && cat " + " ".join(names) +
           f" > /{remote} && md5sum /{remote} && ls -l /{remote}")
    out, _ = j.kernel_exec(cmd, timeout=300)
    print(out)
    print("local md5", md5_file(args.local))
    print("total sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
