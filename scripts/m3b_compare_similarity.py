"""π vs DiT(D1) 生成相似度：同 caption 同 seed 配对，latent 空间 + 像素空间；
并与跨 seed / 跨 caption 基线对比，量化"重合度"。输出相似度 JSON + 「π|DiT|差异」叠图。
"""
import json, os
import numpy as np
from PIL import Image

ROOT = r"D:\Pi\runs\m3b\cloud"
PI = r"D:\Pi\runs\m3\cloud\samples\pi_v2a"
DIT = os.path.join(ROOT, "samples", "dit_D1")
CMP = os.path.join(ROOT, "compare")
os.makedirs(CMP, exist_ok=True)


def load_lat(d):
    Z = np.load(os.path.join(d, "latents.npy"))
    lm = json.load(open(os.path.join(d, "latents_meta.json"), encoding="utf-8"))
    meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
    fmap = {m["file"]: (int(m["cap_idx"]), int(m["seed"])) for m in meta}
    out = {}
    for i, r in enumerate(lm):
        out[fmap[r["file"]]] = Z[i].astype(np.float32)
    return out


def load_img(d):
    meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
    out = {}
    for m in meta:
        p = os.path.join(d, m["file"])
        a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
        out[(int(m["cap_idx"]), int(m["seed"]))] = a
    return out


def cos(a, b):
    a = a.ravel().astype(np.float64); b = b.ravel().astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def rms(a, b):
    return float(np.sqrt(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)))


def pearson(a, b):
    a = a.ravel().astype(np.float64); b = b.ravel().astype(np.float64)
    a = a - a.mean(); b = b - b.mean()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main():
    lp, ld = load_lat(PI), load_lat(DIT)
    ip, idd = load_img(PI), load_img(DIT)
    caps = list(range(16)); seeds = [0, 1, 2, 3]

    # 配对（同 cap 同 seed）
    lat_cos, lat_rms, img_cos, img_pear = [], [], [], []
    per_cap = {}
    for c in caps:
        lc, ic = [], []
        for s in seeds:
            k = (c, s)
            lc.append(cos(lp[k], ld[k])); ic.append(cos(ip[k], idd[k]))
            lat_cos.append(cos(lp[k], ld[k])); lat_rms.append(rms(lp[k], ld[k]))
            img_cos.append(cos(ip[k], idd[k])); img_pear.append(pearson(ip[k], idd[k]))
        per_cap[c] = {"lat_cos_med": float(np.median(lc)), "img_cos_med": float(np.median(ic))}

    # 基线1：跨 seed（同 cap，π(s) vs DiT(s+1)）
    base_seed_lat, base_seed_img, base_seed_pear = [], [], []
    for c in caps:
        for s in seeds:
            k1 = (c, s); k2 = (c, (s + 1) % 4)
            base_seed_lat.append(cos(lp[k1], ld[k2])); base_seed_img.append(cos(ip[k1], idd[k2]))
            base_seed_pear.append(pearson(ip[k1], idd[k2]))

    # 基线2：跨 caption（π(c,s) vs DiT(c+1,s)）
    base_cap_lat, base_cap_img, base_cap_pear = [], [], []
    for c in caps:
        for s in seeds:
            k1 = (c, s); k2 = ((c + 1) % 16, s)
            base_cap_lat.append(cos(lp[k1], ld[k2])); base_cap_img.append(cos(ip[k1], idd[k2]))
            base_cap_pear.append(pearson(ip[k1], idd[k2]))

    res = {
        "paired_same_cap_same_seed": {
            "latent_cos_cos_median": float(np.median(lat_cos)),
            "latent_cos_mean": float(np.mean(lat_cos)),
            "latent_rms_median": float(np.median(lat_rms)),
            "image_cos_median": float(np.median(img_cos)),
            "image_pearson_median": float(np.median(img_pear)),
            "n": len(lat_cos),
        },
        "baseline_cross_seed": {
            "latent_cos_median": float(np.median(base_seed_lat)),
            "image_cos_median": float(np.median(base_seed_img)),
            "image_pearson_median": float(np.median(base_seed_pear)),
        },
        "baseline_cross_caption": {
            "latent_cos_median": float(np.median(base_cap_lat)),
            "image_cos_median": float(np.median(base_cap_img)),
            "image_pearson_median": float(np.median(base_cap_pear)),
        },
        "per_caption": per_cap,
    }
    json.dump(res, open(os.path.join(CMP, "similarity.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # 叠图：16 行 × [π s0 | DiT s0 | 差异×3]
    W = 256; H = 256; gap = 6; pad = 4
    canvas = Image.new("RGB", (3 * W + 2 * gap + 2 * pad, 16 * (H + gap) + pad), (255, 255, 255))
    for c in caps:
        a = ip[(c, 0)]; b = idd[(c, 0)]
        diff = np.abs(a - b).mean(axis=2)
        d3 = np.clip(diff * 3.0, 0, 1)
        dimg = np.stack([d3, d3 * 0.4, d3 * 0.4], axis=2)  # 红度显示差异
        y = pad + c * (H + gap)
        canvas.paste(Image.fromarray((a * 255).astype(np.uint8)), (pad, y))
        canvas.paste(Image.fromarray((b * 255).astype(np.uint8)), (pad + W + gap, y))
        canvas.paste(Image.fromarray((d3[..., None].repeat(3, 2) * 255).astype(np.uint8)), (pad + 2 * (W + gap), y))
    canvas.save(os.path.join(CMP, "overlap_pairs.png"))

    print(json.dumps(res, ensure_ascii=False, indent=2))
    print("saved", os.path.join(CMP, "overlap_pairs.png"))
    print("列: [π seed0 | DiT seed0 | |π-DiT|×3]")


if __name__ == "__main__":
    main()
