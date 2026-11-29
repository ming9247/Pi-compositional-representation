"""像素级 π vs DiT 配对重合度 + 人像对比图。"""
import json
import os

import numpy as np
from PIL import Image

BASE = r"D:\Pi\runs\scale\cloud\extracted\samples"
OUT = r"D:\Pi\runs\scale\cloud"
PORTRAIT_KW = ("man", "woman", "portrait", "face", "girl", "boy", "person", "people",
               "lady", "guy", "male", "female", "child")


def load_meta(arm):
    M = json.load(open(os.path.join(BASE, arm, "meta.json")))
    return {(r["cap_idx"], int(r["seed"])): r["file"] for r in M}, {r["cap_idx"]: r["caption"] for r in M}


pM, caps = load_meta("pi_327m")
dM, _ = load_meta("dit_314m")


def img(arm, f, size=128):
    im = Image.open(os.path.join(BASE, arm, f)).convert("RGB").resize((size, size), Image.BICUBIC)
    return np.asarray(im, dtype=np.float64) / 255.0


def cos(a, b):
    a = a.reshape(-1); b = b.reshape(-1)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def pear(a, b):
    a = a.reshape(-1); b = b.reshape(-1)
    a = a - a.mean(); b = b - b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def is_portrait(c):
    t = c.lower(); return any(k in t for k in PORTRAIT_KW)


caps_list = sorted(caps); seeds = [0, 1, 2, 3]
per = {}
cos_all, pea_all = [], []
for c in caps_list:
    cc, pp = [], []
    for s in seeds:
        a = img("pi_327m", pM[(c, s)]); b = img("dit_314m", dM[(c, s)])
        cc.append(cos(a, b)); pp.append(pear(a, b))
    per[c] = (float(np.median(cc)), float(np.median(pp)))
    cos_all += cc; pea_all += pp

portr = [per[c][0] for c in caps_list if is_portrait(caps[c])]
nonp = [per[c][0] for c in caps_list if not is_portrait(caps[c])]
summary = {
    "pixel_cos_paired_median": float(np.median(cos_all)),
    "pixel_pearson_paired_median": float(np.median(pea_all)),
    "pixel_cos_portrait_median": float(np.median(portr)),
    "pixel_cos_nonportrait_median": float(np.median(nonp)),
}
print("== PIXEL =="); [print(k, v) for k, v in summary.items()]
print("\nper-caption pixel cos/pearson (低=差异大):")
for c in sorted(caps_list, key=lambda c: per[c][0]):
    tag = "PORTRAIT" if is_portrait(caps[c]) else ""
    print(f"c{c:02d} cos={per[c][0]:.4f} pear={per[c][1]:.4f} {tag:9s} {caps[c][:60]}")

# 人像对比图：挑低分的 3 个人像 + 高分 1 个人像做对照，seed0
sel = [12, 8, 9, 3]
cols = ["pi_327m", "dit_314m", "diff"]
cell = 200
fig = Image.new("RGB", (cell * len(cols), cell * len(sel)), (255, 255, 255))
for r, c in enumerate(sel):
    a = Image.open(os.path.join(BASE, "pi_327m", pM[(c, 0)])).convert("RGB").resize((cell, cell), Image.BICUBIC)
    b = Image.open(os.path.join(BASE, "dit_314m", dM[(c, 0)])).convert("RGB").resize((cell, cell), Image.BICUBIC)
    an = np.asarray(a, float); bn = np.asarray(b, float)
    diff = np.abs(an - bn)
    diff = np.clip(diff * 2.0, 0, 255).astype(np.uint8)
    fig.paste(a, (0, r * cell)); fig.paste(b, (cell, r * cell)); fig.paste(Image.fromarray(diff), (2 * cell, r * cell))
fig.save(os.path.join(OUT, "portrait_compare_pi_vs_dit.png"))
json.dump({"summary": summary, "per_caption": {f"c{c:02d}": per[c] for c in caps_list}},
          open(os.path.join(OUT, "pixel_overlap_pi_vs_dit.json"), "w"), ensure_ascii=False, indent=2)
print("\nsaved portrait_compare_pi_vs_dit.png + pixel_overlap json")
