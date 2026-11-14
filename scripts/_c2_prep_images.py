"""C2 Go/No-Go 数据准备：把 qwen15k 的 1024² 源图切成 256² uint8 缓存。

输出 runs/c2_go_no_go/images_256.npy，形状 (15000,256,256,3) uint8，
行序与 runs/real/qwen15k/manifest.json 的 paths 完全一致。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from PIL import Image

sys.path.insert(0, r"D:\Pi")


def load_one(args):
    idx, path, size = args
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    im = im.crop((left, top, left + s, top + s)).resize((size, size), Image.BICUBIC)
    return idx, np.asarray(im, dtype=np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=r"D:\Pi\runs\real\qwen15k\manifest.json")
    ap.add_argument("--out", default=r"D:\Pi\runs\c2_go_no_go\images_256.npy")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    man = json.load(open(args.manifest, encoding="utf-8"))
    paths = list(man["paths"])
    if args.limit:
        paths = paths[: args.limit]
    n = len(paths)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out = np.lib.format.open_memmap(args.out, mode="w+", dtype=np.uint8, shape=(n, args.size, args.size, 3))
    print(f"[prep] n={n} -> {args.out}", flush=True)
    t0 = time.time()
    tasks = [(i, p, args.size) for i, p in enumerate(paths)]
    done = 0
    with Pool(args.workers) as pool:
        for idx, arr in pool.imap_unordered(load_one, tasks, chunksize=16):
            out[idx] = arr
            done += 1
            if done % 500 == 0:
                el = time.time() - t0
                print(f"  {done}/{n}  {done/el:.1f} img/s  eta {(n-done)/max(done/el,1e-6)/60:.1f} min", flush=True)
    out.flush()
    del out
    print(f"[prep] done {n} in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
