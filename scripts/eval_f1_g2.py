"""G2 优势轴（docs/51 §0.3）：caption bootstrap 95% CI。

两个轴（均用 C2 的 128 图/臂 = 32 caption × 4 seed）：
  ① 同 caption 换 seed 的 latent RMS：ratio S/G ≥1.10，caption bootstrap 95% CI 排除 1.0
  ② R_S/R_G ≥1.10 且 same-caption seed RMS_S ≥0.90×same-caption seed RMS_G，
     caption bootstrap 95% CI 排除 1.0
两轴用 Holm 校正（α=0.05，单侧）。

用法：
  python3 scripts/eval_f1_g2.py --gen setgen=DIR --gen dit=DIR --n_boot 1000 --out ...
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np


def _pairwise_rms_matrix(x):
    d = x.shape[1]
    sq = np.einsum("ij,ij->i", x, x)
    dist2 = sq[:, None] + sq[None, :] - 2.0 * (x @ x.T)
    np.maximum(dist2, 0.0, out=dist2)
    rms = np.sqrt(dist2 / float(d))
    iu = np.triu_indices(len(x), 1)
    return rms[iu]


def arm_stats(arm_dir):
    lat = np.load(os.path.join(arm_dir, "latents.npy")).astype(np.float32)
    meta = json.load(open(os.path.join(arm_dir, "meta.json"), encoding="utf-8"))
    if len(meta) != len(lat):
        raise SystemExit(f"{arm_dir}: meta {len(meta)} != latents {len(lat)}")
    caps = [m["caption"] for m in meta]
    seeds = [int(m["seed"]) for m in meta]
    by_cap = {}
    for i, c in enumerate(caps):
        by_cap.setdefault(c, []).append(i)
    by_seed = {}
    for i, s in enumerate(seeds):
        by_seed.setdefault(s, []).append(i)

    # ① 每 caption 内换 seed 的 RMS 均值
    seed_rms_per_cap = {}
    for c, idxs in by_cap.items():
        vals = []
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                va, vb = lat[idxs[a]], lat[idxs[b]]
                vals.append(float(np.sqrt(np.mean((va - vb) ** 2))))
        seed_rms_per_cap[c] = float(np.mean(vals)) if vals else float("nan")

    # ② 每 caption 内跨 caption（同 seed）的 RMS 均值
    cross_rms_per_cap = {}
    for c, idxs in by_cap.items():
        vals = []
        for s in seeds:
            si = [i for i in by_seed.get(s, []) if i not in set(idxs)]
            for i in idxs:
                for j in si:
                    vals.append(float(np.sqrt(np.mean((lat[i] - lat[j]) ** 2))))
        cross_rms_per_cap[c] = float(np.mean(vals)) if vals else float("nan")

    all_caps = sorted(by_cap)
    return {
        "n_images": len(lat),
        "n_captions": len(by_cap),
        "seeds": sorted(by_seed),
        "seed_rms_per_cap": seed_rms_per_cap,
        "cross_rms_per_cap": cross_rms_per_cap,
        "same_caption_seed_rms_median": float(np.median([seed_rms_per_cap[c] for c in all_caps])),
        "cross_caption_rms_median": float(np.median([cross_rms_per_cap[c] for c in all_caps])),
        "caption_order": all_caps,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", action="append", required=True, help="setgen=DIR / dit=DIR")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20240101)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dirs = {}
    for spec in args.gen:
        if "=" not in spec:
            raise SystemExit(f"--gen 需要 arm=DIR: {spec!r}")
        arm, d = spec.split("=", 1)
        dirs[arm.strip()] = d.strip()
    if "setgen" not in dirs or "dit" not in dirs:
        raise SystemExit("需要同时提供 setgen=DIR 与 dit=DIR")

    S = arm_stats(dirs["setgen"])
    G = arm_stats(dirs["dit"])
    caps = [c for c in S["caption_order"] if c in G["seed_rms_per_cap"] and c in G["cross_rms_per_cap"]]
    if not caps:
        raise SystemExit("两臂没有共同 caption 分组")

    seed_ratio = {c: S["seed_rms_per_cap"][c] / G["seed_rms_per_cap"][c] for c in caps}
    r_ratio = {c: (S["cross_rms_per_cap"][c] / G["cross_rms_per_cap"][c]) for c in caps}
    R_S = S["cross_caption_rms_median"] / S["same_caption_seed_rms_median"]
    R_G = G["cross_caption_rms_median"] / G["same_caption_seed_rms_median"]
    guard = S["same_caption_seed_rms_median"] >= 0.90 * G["same_caption_seed_rms_median"]

    rng = np.random.default_rng(args.seed)
    n = len(caps)
    sr = np.asarray([seed_ratio[c] for c in caps], dtype=np.float64)
    rr = np.asarray([r_ratio[c] for c in caps], dtype=np.float64)
    boot_sr = np.empty(args.n_boot, dtype=np.float64)
    boot_rr = np.empty(args.n_boot, dtype=np.float64)
    for b in range(args.n_boot):
        idx = rng.integers(0, n, size=n)
        boot_sr[b] = np.median(sr[idx])
        boot_rr[b] = np.median(rr[idx])

    def ci(arr):
        return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]

    axis1 = {
        "name": "same-caption seed RMS ratio S/G",
        "point_median": float(np.median(sr)),
        "ci95": ci(boot_sr),
        "threshold": 1.10,
        "excludes_1.0": bool(boot_sr[2.5] > 1.0),
        "pass": bool(np.median(sr) >= 1.10 and boot_sr[2.5] > 1.0),
    }
    axis2 = {
        "name": "R_S/R_G (per-caption cross/same RMS ratio)",
        "point_median": float(np.median(rr)),
        "ci95": ci(boot_rr),
        "threshold": 1.10,
        "excludes_1.0": bool(boot_rr[2.5] > 1.0),
        "seed_rms_guard": {
            "same_caption_seed_rms_median_S": S["same_caption_seed_rms_median"],
            "same_caption_seed_rms_median_G": G["same_caption_seed_rms_median"],
            "required_S_ge_0.90x_G": guard,
        },
        "R_S": R_S,
        "R_G": R_G,
        "pass": bool(np.median(rr) >= 1.10 and boot_rr[2.5] > 1.0 and guard),
    }

    # Holm 校正（两轴，单侧 α=0.05）：对 CI 下界 >1.0 做 Bonferroni/Holm 调整
    boot_sr_p = np.empty(args.n_boot, dtype=np.float64)
    boot_rr_p = np.empty(args.n_boot, dtype=np.float64)
    rng2 = np.random.default_rng(args.seed + 1)
    for b in range(args.n_boot):
        idx = rng2.integers(0, n, size=n)
        boot_sr_p[b] = (np.median(sr[idx]) <= 1.0)
        boot_rr_p[b] = (np.median(rr[idx]) <= 1.0)
    p1 = float(boot_sr_p.mean())
    p2 = float(boot_rr_p.mean())
    order = sorted([(p1, "axis1"), (p2, "axis2")])
    holm = {}
    for k, (p, name) in enumerate(order):
        holm[name] = {"p_one_sided": p, "holm_threshold": 0.05 / (len(order) - k),
                      "holm_reject": bool(p <= 0.05 / (len(order) - k))}
    axis1["holm"] = holm["axis1"]
    axis2["holm"] = holm["axis2"]
    axis1["pass"] = bool(axis1["pass"] and holm["axis1"]["holm_reject"])
    axis2["pass"] = bool(axis2["pass"] and holm["axis2"]["holm_reject"])

    g2_pass = bool(axis1["pass"] and axis2["pass"])
    out = {
        "schema_version": "f1_g2_v1",
        "n_captions": n,
        "n_boot": args.n_boot,
        "bootstrap_unit": "caption (paired: 同一 caption 的两臂重采样索引一致)",
        "axis1": axis1,
        "axis2": axis2,
        "g2_pass": g2_pass,
        "per_arm": {"setgen": {k: v for k, v in S.items() if k != "caption_order"},
                    "dit": {k: v for k, v in G.items() if k != "caption_order"}},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps({"axis1": {k: axis1[k] for k in ("point_median", "ci95", "pass")},
                      "axis2": {k: axis2[k] for k in ("point_median", "ci95", "pass")},
                      "g2_pass": g2_pass}, ensure_ascii=False, indent=2))
    print("saved", args.out)


if __name__ == "__main__":
    main()
