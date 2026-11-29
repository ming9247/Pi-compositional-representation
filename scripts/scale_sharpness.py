"""量化 π vs DiT 采样图的清晰度/高频能量（区分‘模糊/重影’= 高频不足 vs 尖锐）。
Laplacian 方差（越大越锐）+ FFT 高频能量占比。按 portrait/非 portrait 分组。"""
import json
import os

import numpy as np
from PIL import Image
from scipy.ndimage import laplace

BASE = r"D:\Pi\runs\scale\cloud\extracted\samples"
PORTRAIT_KW = ("man", "woman", "portrait", "face", "girl", "boy", "person", "people",
               "lady", "guy", "male", "female", "child")


def load(arm):
    M = json.load(open(os.path.join(BASE, arm, "meta.json")))
    return M


def gray(path):
    im = Image.open(path).convert("L")
    return np.asarray(im, dtype=np.float64) / 255.0


def sharp_hf(g):
    lap = laplace(g)
    sharp = float(lap.var())
    F = np.abs(np.fft.fftshift(np.fft.fft2(g)))
    h, w = g.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt((yy - h / 2) ** 2 + (xx - w / 2) ** 2) / (min(h, w) / 2)
    hf = float(F[r > 0.5].sum() / (F.sum() + 1e-9))
    return sharp, hf


def is_portrait(c):
    t = c.lower(); return any(k in t for k in PORTRAIT_KW)


out = {}
for arm in ["pi_327m", "dit_314m"]:
    M = load(arm)
    rows = []
    for r in M:
        g = gray(os.path.join(BASE, arm, r["file"]))
        s, hf = sharp_hf(g)
        rows.append((s, hf, is_portrait(r["caption"])))
    sharp = np.array([x[0] for x in rows]); hf = np.array([x[1] for x in rows]); por = np.array([x[2] for x in rows])
    out[arm] = {
        "sharp_median": float(np.median(sharp)), "hf_median": float(np.median(hf)),
        "sharp_portrait_median": float(np.median(sharp[por])), "sharp_nonportrait_median": float(np.median(sharp[~por])),
        "hf_portrait_median": float(np.median(hf[por])), "hf_nonportrait_median": float(np.median(hf[~por])),
    }
print("== sharpness (Laplacian var ↑ sharper) / hf energy ratio ==")
for a, v in out.items():
    print(a, {k: round(x, 5) for k, x in v.items()})
json.dump(out, open(r"D:\Pi\runs\scale\cloud\sharpness_pi_vs_dit.json", "w"), indent=2)
print("saved sharpness_pi_vs_dit.json")
