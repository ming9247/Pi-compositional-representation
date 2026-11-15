"""F1 Phase C 云端上传：bundle + qwen15k/text_emb.npz。

前置：deploy/cloud_ctrl.py wait 已写入 runs/cloud/cloud_sessions.json。
用法：D:\\Pi\\.venv\\Scripts\\python.exe deploy\\f1_upload.py
"""
from __future__ import annotations

import hashlib
import os
import posixpath
import sys
import time

sys.path.insert(0, r"D:\Pi")
import deploy.cloud_ctrl as CC  # noqa: E402

ROOT = r"D:\Pi"
BUNDLE = os.path.join(ROOT, "runs", "upload", "f1_bundle.tgz")
TEXT = os.path.join(ROOT, "runs", "real", "qwen15k", "text_emb.npz")


def local_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def remote_md5(c, path: str) -> str:
    rc, out = CC._run(c, f"md5sum '{path}' | awk '{{print $1}}'", timeout=300)
    return out.strip().splitlines()[-1] if out.strip() else ""


def main():
    sessions = CC._load_sessions()
    if not sessions:
        raise SystemExit("no cloud session; run cloud_ctrl.py wait first")
    s = sessions[0]
    print(f"[upload] mission={s['mid']} {s['host']}:{s['port']} user={s['user']}")
    c = CC._client(s)
    sftp = c.open_sftp()
    home = sftp.normalize(".")
    remote_root = posixpath.join(home, "pi")
    _mkdirs(sftp, remote_root)
    # bundle 先解包，目录里已含 runs/models/configs
    remote_bundle = posixpath.join(home, "f1_bundle.tgz")
    _put_progress(sftp, BUNDLE, remote_bundle, "bundle")
    rc, out = CC._run(c, f"mkdir -p '{remote_root}' && tar xzf '{remote_bundle}' -C '{remote_root}' && echo EXTRACTED && ls '{remote_root}' | head", timeout=600)
    print(f"[extract] rc={rc}\n{out.strip()[:1000]}")
    for d in ("runs/real/qwen15k", "runs/upload", "runs/f1_setgen/c1", "models/vae"):
        _mkdirs(sftp, posixpath.join(remote_root, d))
    # text embeddings
    remote_text = posixpath.join(remote_root, "runs/real/qwen15k/text_emb.npz")
    put = True
    try:
        st = sftp.stat(remote_text)
        if st.st_size == os.path.getsize(TEXT):
            print(f"[skip] remote text_emb already exists with same size ({st.st_size})")
            put = False
    except OSError:
        pass
    if put:
        _put_progress(sftp, TEXT, remote_text, "text_emb")
    print("[verify] local md5", local_md5(BUNDLE), "remote bundle", remote_md5(c, remote_bundle))
    print("[verify] local md5", local_md5(TEXT), "remote text", remote_md5(c, remote_text))
    sftp.close()
    c.close()
    print("UPLOAD OK")


def _mkdirs(sftp, path):
    """递归创建远端目录（SFTP mkdir 不自动建父目录）。"""
    parts = [p for p in path.strip("/").split("/") if p]
    cur = "/" if path.startswith("/") else ""
    for p in parts:
        cur = posixpath.join(cur, p) if cur else p
        try:
            sftp.stat(cur)
        except OSError:
            sftp.mkdir(cur)


def _put_progress(sftp, local, remote, tag):
    total = os.path.getsize(local)
    t0 = time.time()
    last = [-1]

    def cb(done, _total):
        pct = int(done * 100 / total)
        if pct >= last[0] + 5 or done >= total:
            last[0] = pct
            el = max(time.time() - t0, 1e-9)
            print(f"  [{tag}] {pct:3d}% {done/1e9:.2f}/{total/1e9:.2f} GB  {done/el/1e6:.1f} MB/s", flush=True)

    print(f"[upload] {tag}: {local} -> {remote} ({total/1e9:.2f} GB)")
    sftp.put(local, remote, callback=cb)
    print(f"[upload] {tag} done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
