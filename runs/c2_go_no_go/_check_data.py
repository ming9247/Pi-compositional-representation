"""Data cache verification for C2 Go/No-Go (task-1).

Checks:
  1) images_256.npy shape/dtype/file size.
  2) 5 random indices: recompute 256x256 uint8 from manifest paths, compare exact.
  3) split_v2.json train/val/test index range & disjointness.
Writes runs/c2_go_no_go/data_check.json
"""
from __future__ import annotations

import json
import os
import random

import numpy as np
from PIL import Image

ROOT = r"D:\Pi"
NPY = os.path.join(ROOT, "runs", "c2_go_no_go", "images_256.npy")
MANIFEST = os.path.join(ROOT, "runs", "real", "qwen15k", "manifest.json")
SPLIT = os.path.join(ROOT, "runs", "real", "qwen15k", "split_v2.json")
OUT = os.path.join(ROOT, "runs", "c2_go_no_go", "data_check.json")


def load_one(path: str, size: int = 256) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    im = im.crop((left, top, left + s, top + s)).resize((size, size), Image.BICUBIC)
    return np.asarray(im, dtype=np.uint8)


def main() -> None:
    man = json.load(open(MANIFEST, encoding="utf-8"))
    paths = list(man["paths"])
    arr = np.lib.format.open_memmap(NPY, mode="r")
    shape = list(arr.shape)
    dtype = str(arr.dtype)

    report = {
        "npy_path": NPY,
        "shape": shape,
        "dtype": dtype,
        "expected_shape": [15000, 256, 256, 3],
        "file_size_bytes": os.path.getsize(NPY),
        "file_size_gib": round(os.path.getsize(NPY) / (1024 ** 3), 4),
        "manifest_n": man["n"],
        "manifest_paths": len(paths),
        "shape_ok": shape == [15000, 256, 256, 3],
        "dtype_ok": dtype == "uint8",
    }

    rng = random.Random(0)
    sample_idx = sorted(rng.sample(range(len(paths)), 5))
    sample = []
    for i in sample_idx:
        cached = np.asarray(arr[i])
        rebuilt = load_one(paths[i])
        d = np.abs(cached.astype(np.int16) - rebuilt.astype(np.int16))
        sample.append({
            "index": int(i),
            "path": paths[i],
            "max_abs_diff": int(d.max()),
            "mean_abs_diff": float(d.mean()),
            "pixel_exact_equal": bool(np.array_equal(cached, rebuilt)),
            "cached_shape": list(cached.shape),
            "rebuilt_shape": list(rebuilt.shape),
        })
    report["random_sample"] = sample
    report["random_sample_max_abs_diff"] = max(s["max_abs_diff"] for s in sample)
    report["all_pixel_exact_equal"] = all(s["pixel_exact_equal"] for s in sample)

    sp = json.load(open(SPLIT, encoding="utf-8"))
    split_info = {}
    all_ok = True
    all_idx: list[int] = []
    for name in ("train", "val", "test"):
        ix = [int(x) for x in sp[name]]
        lo, hi = min(ix), max(ix)
        in_range = lo >= 0 and hi < 15000
        all_ok &= in_range
        split_info[name] = {
            "count": len(ix),
            "min": lo,
            "max": hi,
            "all_in_0_15000": in_range,
            "unique": len(set(ix)) == len(ix),
        }
        all_idx.extend(ix)
    split_info["total"] = len(all_idx)
    split_info["all_unique_across_splits"] = len(set(all_idx)) == len(all_idx)
    split_info["covers_0_14999_exactly"] = sorted(set(all_idx)) == list(range(15000))
    report["split"] = split_info
    report["split_all_in_range"] = all_ok

    # global stats (sample a subset to avoid loading 2.95GB fully twice)
    stats_idx = [int(x) for x in rng.sample(range(len(paths)), 500)]
    sub = np.asarray(arr[stats_idx], dtype=np.float32) / 255.0
    report["pixel_stats_500_sample"] = {
        "mean": float(sub.mean()),
        "std": float(sub.std()),
        "min": float(sub.min()),
        "max": float(sub.max()),
    }

    ok = report["shape_ok"] and report["dtype_ok"] and report["all_pixel_exact_equal"] and all_ok
    report["ok"] = bool(ok)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"[check] OK={ok}")


if __name__ == "__main__":
    main()
