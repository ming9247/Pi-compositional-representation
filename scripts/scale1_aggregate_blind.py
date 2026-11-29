"""Scale-1 盲评汇总：读多个评审导出的 JSON（m3b 合并页格式），按臂统计 per-caption 可辨率
（每 cap 任一 seed 判"是"=可辨），给 Wilson CI、评审间 Fleiss κ（粗）、DiT−π 配对 caption-bootstrap CI，
并按 docs/82 判据（per-caption 可辨 ≥50%）给每臂 USABLE/NOT 与总体结论。

用法:
  python scripts/scale1_aggregate_blind.py --rev R1=a.json --rev R2=b.json ... --out runs/scale/cloud/blind/scale1_verdict.json
"""
import argparse
import json
import math
import os

import numpy as np

CAPS = list(range(16))


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - m), min(1.0, c + m)]


def fleiss_kappa(mat):
    # mat: (n_subjects, n_raters) of 0/1
    mat = np.asarray(mat, float)
    n, k = mat.shape
    if k < 2 or n == 0:
        return None
    # categories=2
    counts = np.stack([mat.sum(1), (1 - mat).sum(1)], axis=1)  # (n,2)
    p_j = counts.sum(0) / (n * k)
    P_i = ((counts ** 2).sum(1) - k) / (k * (k - 1))
    P_bar = P_i.mean()
    Pe = (p_j ** 2).sum()
    if abs(1 - Pe) < 1e-9:
        return 1.0
    return float((P_bar - Pe) / (1 - Pe))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rev", action="append", required=True, help="name=导出json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # per reviewer: arm -> {cap: 0/1 (any seed yes)}
    rev_cap = {}
    for spec in args.rev:
        name, path = spec.split("=", 1)
        d = json.load(open(path, encoding="utf-8"))
        rev = d.get("reviewer", name) or name
        arms = {}
        for a in d.get("answers", []):
            arm = a["arm"]; c = int(a["cap_idx"]); y = bool(a.get("yes"))
            arms.setdefault(arm, {cc: 0 for cc in CAPS})
            if y and c in arms[arm]:
                arms[arm][c] = 1
        rev_cap[name] = arms

    reviewers = list(rev_cap.keys())
    all_arms = sorted({a for arms in rev_cap.values() for a in arms})
    out = {"n_reviewers": len(reviewers), "reviewers": reviewers, "arms": {}}
    for arm in all_arms:
        users = [r for r in reviewers if arm in rev_cap[r]]
        # caption × reviewer matrix
        mat = [[rev_cap[r][arm].get(c, 0) for r in users] for c in CAPS]
        mat = np.array(mat)  # (16, nrev)
        cap_votes = mat.sum(1)  # yes per cap across raters
        n_rev = len(users)
        per_caption_rate_pooled = float(cap_votes.sum() / (n_rev * len(CAPS)))
        pooled_w = wilson(int(cap_votes.sum()), n_rev * len(CAPS))
        per_rev = {r: float(sum(rev_cap[r][arm][c] for c in CAPS) / 16) for r in users}
        rater_mean = float(np.mean(list(per_rev.values()))) if per_rev else 0.0
        kappa = fleiss_kappa(mat)
        usable = per_caption_rate_pooled >= 0.5
        out["arms"][arm] = {
            "n_reviewers": n_rev,
            "per_caption_rate_pooled": per_caption_rate_pooled,
            "per_caption_wilson": pooled_w,
            "per_reviewer_rate": per_rev,
            "rater_mean_rate": rater_mean,
            "fleiss_kappa": kappa,
            "static_usable_threshold_50pct": bool(usable),
            "cap_votes": [{"cap_idx": c, "yes_votes": int(cap_votes[i]), "n_rev": n_rev} for i, c in enumerate(CAPS)],
        }

    # paired DiT - pi caption bootstrap (matched reviewers)
    if "pi_327m" in all_arms and "dit_314m" in all_arms:
        users = [r for r in reviewers if "pi_327m" in rev_cap[r] and "dit_314m" in rev_cap[r]]
        if users:
            P = np.array([[rev_cap[r]["pi_327m"].get(c, 0) for r in users] for c in CAPS])
            D = np.array([[rev_cap[r]["dit_314m"].get(c, 0) for r in users] for c in CAPS])
            delta = (D.sum() - P.sum()) / (len(users) * 16)
            rng = np.random.default_rng(20261128); ds = []
            for _ in range(5000):
                idx = rng.integers(0, 16, 16)
                ds.append((D[idx].sum() - P[idx].sum()) / (len(users) * 16))
            out["paired_dit_minus_pi"] = {"delta": float(delta),
                                          "ci95": [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))],
                                          "n_reviewers": len(users)}

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"reviewers={len(reviewers)} arms={all_arms}")
    for a, r in out["arms"].items():
        print(f"[{a}] per-caption {r['per_caption_rate_pooled']*100:.1f}% "
              f"({r['per_caption_wilson'][0]*100:.1f}-{r['per_caption_wilson'][1]*100:.1f}%) "
              f"rater_mean {r['rater_mean_rate']*100:.1f}% kappa={r['fleiss_kappa']} "
              f"=> {'USABLE' if r['static_usable_threshold_50pct'] else 'NOT-USABLE'}")
    if "paired_dit_minus_pi" in out:
        p = out["paired_dit_minus_pi"]
        print(f"paired DiT-pi Δ={p['delta']*100:+.1f}pp CI[{p['ci95'][0]*100:+.1f},{p['ci95'][1]*100:+.1f}]")
    print("->", args.out)


if __name__ == "__main__":
    main()
