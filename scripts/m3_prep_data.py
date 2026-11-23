"""M3 数据准备：校验 qwen15k 并对齐/生成 checksums 与 data_prep_report。

只读不训练；产出 runs/m3/data_prep_report.json 与 runs/m3/bundle/checksums.sha256。
"""
import hashlib
import json
import os
import time

import numpy as np

QW = r"D:\Pi\runs\real\qwen15k"
OUT = r"D:\Pi\runs\m3"
os.makedirs(OUT, exist_ok=True)
os.makedirs(os.path.join(OUT, "bundle"), exist_ok=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest().upper(), os.path.getsize(p)


def main():
    L = np.load(os.path.join(QW, "latents.npy"), mmap_mode="r")
    z = np.load(os.path.join(QW, "text_emb.npz"))
    caps = json.load(open(os.path.join(QW, "caps_v2.json"), encoding="utf-8"))
    sp = json.load(open(os.path.join(QW, "split_v2.json"), encoding="utf-8"))
    man = json.load(open(os.path.join(QW, "manifest.json"), encoding="utf-8"))
    tr, va, te = sp["train"], sp["val"], sp["test"]
    allidx = set(tr) | set(va) | set(te)
    cs = set(caps[i] for i in tr)
    cv = set(caps[i] for i in va)
    ct = set(caps[i] for i in te)

    chk = []
    for fn in ["latents.npy", "text_emb.npz", "caps_v2.json", "split_v2.json", "manifest.json"]:
        p = os.path.join(QW, fn)
        t = time.time()
        s, sz = sha256(p)
        chk.append({"file": "runs/real/qwen15k/" + fn, "bytes": sz, "sha256": s})
        print(f"hashed {fn} {time.time()-t:.1f}s")

    rep = {
        "date": "2026-11-23",
        "dataset": "qwen15k",
        "root": "runs/real/qwen15k",
        "latents": {"shape": list(L.shape), "dtype": str(L.dtype)},
        "text_emb": {"emb": list(z["emb"].shape), "mask": list(z["mask"].shape),
                     "null_emb": list(z["null_emb"].shape)},
        "caps": len(caps),
        "split": {"train": len(tr), "val": len(va), "test": len(te)},
        "cover_indices": len(allidx),
        "idx_min": int(min(allidx)), "idx_max": int(max(allidx)),
        "split_index_overlap": {"train_val": len(set(tr) & set(va)),
                                "train_test": len(set(tr) & set(te)),
                                "val_test": len(set(va) & set(te))},
        "split_caption_overlap": {"train_val": len(cs & cv),
                                  "train_test": len(cs & ct),
                                  "val_test": len(cv & ct)},
        "scaling_factor": man["scaling_factor"],
        "manifest_n": man["n"],
        "aligned_ok": bool(L.shape[0] == 15000 and z["emb"].shape[0] == 15000
                           and len(caps) == 15000 and len(allidx) == 15000),
        "checksums": chk,
        "note": "latents=raw*sf; training standardizes internally; decode lat/sf",
    }
    json.dump(rep, open(os.path.join(OUT, "data_prep_report.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    with open(os.path.join(OUT, "bundle", "checksums.sha256"), "w", encoding="utf-8") as f:
        for c in chk:
            f.write(f"{c['sha256']}  {c['file']}  ({c['bytes']} bytes)\n")
    print("WROTE report + checksums; aligned_ok =", rep["aligned_ok"])


if __name__ == "__main__":
    main()
