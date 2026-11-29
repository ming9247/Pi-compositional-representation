import json
import os

import numpy as np

for name in ["qwen15k", "qwen30k_b", "qwen30k"]:
    p = f"runs/real/{name}/latents.npy"
    if not os.path.exists(p):
        print(name, "MISSING", p)
        continue
    L = np.load(p, mmap_mode="r")
    a = np.asarray(L[:2000], dtype=np.float64)
    print(name, "shape", L.shape, "dtype", L.dtype,
          "mean", np.round(a.mean(axis=(0, 2, 3)), 4).tolist(),
          "std", np.round(a.std(axis=(0, 2, 3)), 4).tolist(),
          "min", round(float(a.min()), 3), "max", round(float(a.max()), 3),
          "nan", bool(np.isnan(a).any()))
    mp = f"runs/real/{name}/manifest.json"
    if os.path.exists(mp):
        m = json.load(open(mp))
        print("   manifest std", m.get("latent_channel_std"),
              "mean", m.get("latent_channel_mean"), "sf", m.get("scaling_factor"))
