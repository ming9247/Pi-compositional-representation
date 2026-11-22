"""M2-Q-B 准备：从 qwen15k 选 16 条真实 caption，导出离线采样用的 caps_npz。

产物 runs/m2/qb/caps16.npz 含 keys: caps / emb / mask / null_emb / null_mask
（与 scripts/sample_v3.py --caps_npz 完全对齐；emb/mask 取自 runs/real/qwen15k/text_emb.npz，
 caption 取自同序的 caps_v2.json；null_* 用于 CFG，无需在线 CLIP）。
"""
import json
import os

import numpy as np

ROOT = r"D:\Pi"
QW = os.path.join(ROOT, "runs", "real", "qwen15k")
OUT = os.path.join(ROOT, "runs", "m2", "qb")
os.makedirs(OUT, exist_ok=True)

split = json.load(open(os.path.join(QW, "split_v2.json"), encoding="utf-8"))
caps_all = json.load(open(os.path.join(QW, "caps_v2.json"), encoding="utf-8"))
z = np.load(os.path.join(QW, "text_emb.npz"), allow_pickle=True)

test = list(split["test"])
pos = np.linspace(0, len(test) - 1, 16).round().astype(int).tolist()
idx = [test[p] for p in pos]

caps = [caps_all[i] for i in idx]
emb = z["emb"][idx]          # (16,77,768) fp16
mask = z["mask"][idx]        # (16,77) bool

np.savez_compressed(
    os.path.join(OUT, "caps16.npz"),
    caps=np.array(caps, dtype=object),
    emb=emb, mask=mask,
    null_emb=z["null_emb"], null_mask=z["null_mask"],
)
json.dump({"indices": idx, "captions": caps},
          open(os.path.join(OUT, "caps16.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("saved", os.path.join(OUT, "caps16.npz"), "n=", len(caps),
      "emb", emb.shape, "null", z["null_emb"].shape)
for i, c in zip(idx, caps):
    print(f"  [{i}] {c}")
