"""B0 quality-floor metrics for qwen15k 20k checkpoints.

Reads sample_v3 --save_latents outputs for two arms (each 32 captions x 4 seeds)
and computes:
  R = median(cross-caption latent RMS) / median(same-caption seed RMS)
Also writes percentiles and PASS/GRAY/FAIL per the docs/47 gate.
"""
from __future__ import annotations
import argparse, json, os
import numpy as np


def stats(values):
    if not values:
        return {"n": 0}
    a = np.asarray(values, dtype=np.float64)
    return {
        "n": int(a.size),
        "min": float(a.min()),
        "p10": float(np.percentile(a, 10)),
        "median": float(np.median(a)),
        "mean": float(a.mean()),
        "p90": float(np.percentile(a, 90)),
        "max": float(a.max()),
    }


def pairwise_rms(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, np.float32) - np.asarray(b, np.float32)) ** 2)))


def arm_metrics(arm_dir):
    lat = np.load(os.path.join(arm_dir, "latents.npy")).astype(np.float32)
    meta = json.load(open(os.path.join(arm_dir, "meta.json"), encoding="utf-8"))
    if len(meta) != len(lat):
        raise SystemExit(f"{arm_dir}: meta {len(meta)} != latents {len(lat)}")
    caps = [m["caption"] for m in meta]
    seeds = [int(m["seed"]) for m in meta]
    grouped = {}
    for i, cap in enumerate(caps):
        grouped.setdefault(cap, []).append(i)
    same = []
    for idxs in grouped.values():
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                same.append(pairwise_rms(lat[idxs[i]], lat[idxs[j]]))
    # cross-caption, same seed: keep only captions with one sample per seed value
    by_seed = {}
    for i, s in enumerate(seeds):
        by_seed.setdefault(s, []).append(i)
    cross = []
    for s, idxs in by_seed.items():
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                cross.append(pairwise_rms(lat[idxs[i]], lat[idxs[j]]))
    same_stats, cross_stats = stats(same), stats(cross)
    ratio = float(cross_stats["median"] / same_stats["median"]) if same_stats.get("median") else None
    if ratio is None:
        verdict = "ERROR"
    elif ratio >= 0.50:
        verdict = "PASS"
    elif ratio >= 0.30:
        verdict = "GRAY"
    else:
        verdict = "FAIL"
    return {
        "arm_dir": os.path.abspath(arm_dir),
        "n_images": int(len(lat)),
        "n_captions": int(len(grouped)),
        "seeds": sorted(by_seed.keys()),
        "same_caption_seed_rms": same_stats,
        "cross_caption_rms": cross_stats,
        "R": ratio,
        "b0_verdict": verdict,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pi-dir", required=True)
    ap.add_argument("--dit-dir", required=True)
    ap.add_argument("--out", default=r"runs\_review47\b0_quality_floor.json")
    args = ap.parse_args()
    out = {"pi": arm_metrics(args.pi_dir), "dit": arm_metrics(args.dit_dir)}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    lines = ["# B0 quality-floor metrics", "", "| arm | R (cross-caption / same-caption seed) | same-caption seed RMS median | cross-caption RMS median | verdict |", "|---|---:|---:|---:|---|"]
    for arm in ("pi", "dit"):
        d = out[arm]
        lines.append(f"| {arm} | {d['R']:.4f} | {d['same_caption_seed_rms']['median']:.4f} | {d['cross_caption_rms']['median']:.4f} | **{d['b0_verdict']}** |")
    lines += ["", "- PASS: R >= 0.50 and blind visual >=50% recognizable (manual check required).", "- GRAY: 0.30 <= R < 0.50.", "- FAIL: R < 0.30 or >50% visually unrecognizable.", ""]
    open(args.out.replace(".json", ".md"), "w", encoding="utf-8").write("\n".join(lines))
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
