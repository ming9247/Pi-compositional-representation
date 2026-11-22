"""M2-Q-B 指标：从 sample_v3 --save_latents 产物算 R 与 seed 多样性。

R = median(跨 caption latent RMS) / median(同 caption 换 seed latent RMS)
（docs/53/_b0_quality_floor 口径；仅记录、不作可辨认度判据）。
另报 same-caption seed RMS（多样性守卫，越大越不塌）。
用法: python scripts/m2_qb_metrics.py --dir runs/m2/qb/samples/pi_v2a
"""
import argparse
import json
import os

import numpy as np


def rms(a, b):
    return float(np.sqrt(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    Z = np.load(os.path.join(args.dir, "latents.npy"))
    lat_meta = json.load(open(os.path.join(args.dir, "latents_meta.json"), encoding="utf-8"))
    meta = json.load(open(os.path.join(args.dir, "meta.json"), encoding="utf-8"))
    fmap = {m["file"]: int(m["cap_idx"]) for m in meta}
    # 按 cap_idx 分组（latents.npy 第 i 行对应 lat_meta[i]['file']）
    groups = {}
    for i, m in enumerate(lat_meta):
        groups.setdefault(fmap[m["file"]], []).append(Z[i])
    caps = sorted(groups)
    same = []
    for c in caps:
        arr = groups[c]
        for i in range(len(arr)):
            for j in range(i + 1, len(arr)):
                same.append(rms(arr[i], arr[j]))
    cross = []
    for a in range(len(caps) - 1):
        A, B = groups[caps[a]], groups[caps[a + 1]]
        for i in range(min(len(A), len(B))):
            cross.append(rms(A[i], B[i]))
    same_m = float(np.median(same)) if same else float("nan")
    cross_m = float(np.median(cross)) if cross else float("nan")
    R = cross_m / same_m if same_m else float("nan")
    res = {"dir": args.dir, "n": int(Z.shape[0]), "shape": list(Z.shape),
           "n_caps": len(caps), "n_seeds_per_cap": [len(groups[c]) for c in caps][:3],
           "same_caption_seed_rms_median": round(same_m, 4),
           "cross_caption_rms_median": round(cross_m, 4),
           "R": round(float(R), 4)}
    print(json.dumps(res, ensure_ascii=False, indent=2))
    out = args.out or os.path.join(args.dir, "metrics.json")
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("JSON ->", out)


if __name__ == "__main__":
    main()
