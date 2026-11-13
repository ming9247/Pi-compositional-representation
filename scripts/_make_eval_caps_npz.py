"""把 eval_caps_v2.json 的 32 条 caption 转成 sample_v3 可用的 caps_npz（含 null 条件）。"""
import json, sys
import numpy as np

D = r"D:\Pi\runs\real\guofeng1529"
caps_all = json.load(open(D + r"\caps_v2.json", encoding="utf-8"))
eval_caps = json.load(open(D + r"\eval_caps_v2.json", encoding="utf-8"))
z = np.load(D + r"\text_emb.npz")
idx = []
for c in eval_caps:
    try:
        idx.append(caps_all.index(c))
    except ValueError:
        idx.append(0)
idx = np.array(idx)
out = {
    "caps": np.array(eval_caps, dtype=object),
    "emb": z["emb"][idx],
    "mask": z["mask"][idx],
    "null_emb": z["null_emb"],
    "null_pooled": z["null_pooled"],
    "null_mask": z["null_mask"],
}
np.savez(r"D:\Pi\runs\_phase0\eval_caps32.npz", **out)
print("saved", len(eval_caps), "caps; first:", eval_caps[0][:80])
