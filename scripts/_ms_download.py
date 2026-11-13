"""ModelScope 大文件多线程 Range 下载器（断点续传）。

用途：从 ModelScope dataset resolve URL 拉取大 tar / jsonl。
- 默认 16 连接 × 8MB chunk，Range 并发；
- `.chunks.json` 记录已完成 chunk（按字节区间），重跑只补缺失；
- 先 truncate 预分配，最终大小与 Content-Length 对齐。

用法：
    python scripts/_ms_download.py --url <url> --out <path> [--connections 16] [--chunk-mb 8]
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests


def head_info(url: str) -> tuple[int, bool]:
    r = requests.head(url, allow_redirects=True, timeout=60)
    r.raise_for_status()
    size = int(r.headers.get("Content-Length") or 0)
    return size, r.headers.get("Accept-Ranges", "").lower() == "bytes"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--connections", type=int, default=16)
    ap.add_argument("--chunk-mb", type=int, default=8)
    ap.add_argument("--retries", type=int, default=6)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    size, ranges = head_info(args.url)
    if size <= 0:
        raise SystemExit("HEAD 未返回 Content-Length，无法分块")
    if not ranges:
        raise SystemExit("服务器不支持 Range")

    chunk = args.chunk_mb * 1024 * 1024
    n_chunks = (size + chunk - 1) // chunk
    state_path = args.out + ".chunks.json"
    done: set[int] = set()
    if os.path.exists(state_path):
        try:
            done = {int(x) for x in json.load(open(state_path, encoding="utf-8"))}
        except Exception:
            done = set()

    # 校验已有文件大小；不一致则重建
    if os.path.exists(args.out) and os.path.getsize(args.out) == size and len(done) == n_chunks:
        print(f"[skip] {args.out} 已完整 ({size/1e9:.3f} GB)")
        return
    if os.path.exists(args.out) and os.path.getsize(args.out) != size:
        print(f"[reset] 现有文件大小 {os.path.getsize(args.out)} != {size}，重建")
        done = set()
        os.remove(args.out)
    if not os.path.exists(args.out):
        with open(args.out, "wb") as f:
            f.truncate(size)

    lock = threading.Lock()
    stop = threading.Event()
    downloaded = [0]
    t0 = time.time()
    last_print = [time.time()]

    def save_state() -> None:
        with lock:
            tmp = state_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(sorted(done), f)
            os.replace(tmp, state_path)

    def fetch(idx: int) -> None:
        start = idx * chunk
        end = min(size, start + chunk) - 1
        headers = {"Range": f"bytes={start}-{end}"}
        last_err = None
        for attempt in range(args.retries):
            if stop.is_set():
                return
            try:
                r = requests.get(args.url, headers=headers, timeout=180)
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code}")
                data = r.content
                if len(data) != end - start + 1:
                    raise RuntimeError(f"长度 {len(data)} != {end-start+1}")
                with lock:
                    with open(args.out, "r+b") as f:
                        f.seek(start)
                        f.write(data)
                    done.add(idx)
                    downloaded[0] += len(data)
                return
            except Exception as e:  # noqa: BLE001
                last_err = e
                time.sleep(min(2 ** attempt, 20))
        with lock:
            errors.append(f"chunk {idx}: {last_err}")

    errors: list[str] = []
    pending = [i for i in range(n_chunks) if i not in done]
    print(f"[start] size={size/1e9:.3f} GB chunks={n_chunks} done={len(done)} pending={len(pending)} "
          f"conn={args.connections} chunk={args.chunk_mb}MB", flush=True)

    with ThreadPoolExecutor(max_workers=args.connections) as ex:
        futs = {ex.submit(fetch, i): i for i in pending}
        try:
            for _ in as_completed(futs):
                if time.time() - last_print[0] > 20:
                    el = time.time() - t0
                    cur = downloaded[0]
                    print(f"[prog] {len(done)}/{n_chunks} chunks  {cur/1e9:.2f} GB  "
                          f"{cur/1e6/max(el,1):.1f} MB/s", flush=True)
                    last_print[0] = time.time()
                    save_state()
        except KeyboardInterrupt:
            stop.set()
            save_state()
            raise

    save_state()
    if errors:
        print("[ERR]", *errors[:10], sep="\n  ")
        raise SystemExit(f"{len(errors)} chunks failed; rerun to resume")
    if len(done) != n_chunks:
        raise SystemExit(f"仍缺 {n_chunks-len(done)} chunks")
    if os.path.getsize(args.out) != size:
        raise SystemExit("最终大小不匹配")
    print(f"[done] {args.out} {size/1e9:.3f} GB in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
