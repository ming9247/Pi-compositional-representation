"""π_327m vs DiT_314m 采样 latent 重合度对比（对齐 cap+seed）。
指标：flat latent 余弦 + token-mean 余弦；配对(同cap同seed) vs 基线(同cap换seed / 同seed换cap)。
并按 portrait/非 portrait 分组（对应“人像重影”观察）。
"""
import json
import os

import numpy as np

BASE = r"D:\Pi\runs\scale\cloud\extracted\samples"
PORTRAIT_KW = ("man", "woman", "portrait", "face", "girl", "boy", "person", "people",
               "lady", "guy", "male", "female", "child")


def cos(a, b):
    a = a.reshape(-1); b = b.reshape(-1)
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    return float(a @ b / (na * nb + 1e-12))


def med(xs):
    return float(np.median(xs)) if xs else None


def load(arm):
    d = os.path.join(BASE, arm)
    L = np.load(os.path.join(d, "latents.npy")).astype(np.float64)  # (64,256,16)
    M = json.load(open(os.path.join(d, "meta.json")))
    idx = {}
    for i, r in enumerate(M):
        idx[(r["cap_idx"], int(r["seed"]))] = i
    caps = {r["cap_idx"]: r["caption"] for r in M}
    return L, idx, caps


pL, pI, caps = load("pi_327m")
dL, dI, _ = load("dit_314m")
caps_list = sorted(caps)
seeds = [0, 1, 2, 3]


def flat(arm_lat, i):
    return arm_lat[i]


def tokmean(v):  # (256,16)->(16,)
    return v.mean(axis=0)


# ---- paired π vs DiT ----
paired_flat, paired_tm = [], []
per_cap = {}
for c in caps_list:
    cs_f, cs_t = [], []
    for s in seeds:
        a = pL[pI[(c, s)]]; b = dL[dI[(c, s)]]
        cs_f.append(cos(a, b)); cs_t.append(cos(tokmean(a), tokmean(b)))
    paired_flat += cs_f; paired_tm += cs_t
    per_cap[c] = med(cs_f)

# ---- baseline: cross-seed same cap (within each arm) ----
def cross_seed(L, I):
    out = []
    for c in caps_list:
        for i in range(len(seeds)):
            for j in range(i + 1, len(seeds)):
                out.append(cos(L[I[(c, seeds[i])]], L[I[(c, seeds[j])]]))
    return out

# ---- baseline: cross-cap same seed (within each arm) ----
def cross_cap(L, I):
    out = []
    for s in seeds:
        for i in range(len(caps_list)):
            for j in range(i + 1, len(caps_list)):
                out.append(cos(L[I[(caps_list[i], s)]], L[I[(caps_list[j], s)]]))
    return out

res = {
    "n_pairs": len(paired_flat),
    "paired_pi_vs_dit_flat_median": med(paired_flat),
    "paired_pi_vs_dit_tokenmean_median": med(paired_tm),
    "baseline_pi_cross_seed_median": med(cross_seed(pL, pI)),
    "baseline_dit_cross_seed_median": med(cross_seed(dL, dI)),
    "baseline_pi_cross_cap_median": med(cross_cap(pL, pI)),
    "baseline_dit_cross_cap_median": med(cross_cap(dL, dI)),
}

# ---- portrait grouping ----
def is_portrait(cap):
    t = cap.lower()
    return any(k in t for k in PORTRAIT_KW)

portr = [per_cap[c] for c in caps_list if is_portrait(caps[c])]
nonp = [per_cap[c] for c in caps_list if not is_portrait(caps[c])]
res["n_portrait_caps"] = len(portr)
res["paired_portrait_median"] = med(portr)
res["paired_nonportrait_median"] = med(nonp)

print("== SUMMARY ==")
for k, v in res.items():
    print(f"{k}: {v}")

print("\n== per-caption paired flat cosine (低=两臂差异大；对应“重影/分歧”) ==")
rows = sorted(caps_list, key=lambda c: per_cap[c])
for c in rows:
    tag = "PORTRAIT" if is_portrait(caps[c]) else ""
    print(f"c{c:02d} {per_cap[c]:.4f} {tag:9s} {caps[c][:70]}")

json.dump({"summary": res, "per_caption": {f"c{c:02d}": per_cap[c] for c in caps_list},
           "per_caption_portrait": {f"c{c:02d}": is_portrait(caps[c]) for c in caps_list}},
          open(r"D:\Pi\runs\scale\cloud\latent_overlap_pi_vs_dit.json", "w"), ensure_ascii=False, indent=2)
print("\nsaved latent_overlap_pi_vs_dit.json")
