"""M3b 汇总：π(M3 5人票) vs DiT(新盲评) 配对比较。

A 档口径：π 侧沿用 M3 的 human_review_5raters.json（含每位评审 per-caption 票，可从 cap_votes 还原）；
DiT 侧读每名评审从 m3b 盲评页导出的 JSON（含 answers:[{cap_idx,seed,yes}]）。

配对发生在"评审"层：同一评审对 π/Dit 各有一个 per-caption 可辨认率。
用法:
  python scripts/m3b_aggregate_blind.py \
    --pi runs/m3/cloud/blind/human_review_5raters.json \
    --dit 荷鲁斯=runs/m3b/cloud/blind/reviews/horus.json \
          echo=runs/m3b/cloud/blind/reviews/echo.json ... \
    --out runs/m3b/cloud/blind/human_review_pi_vs_dit.json
可选 --map "ditname=piname" 处理名字不一致。
"""
import argparse
import json
import math
import os
import sys

import numpy as np

CAPS = list(range(16))


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - m), min(1.0, c + m)]


def load_pi(path):
    d = json.load(open(path, encoding="utf-8"))
    revs = [r["reviewer"] for r in d["per_reviewer"]]
    mat = {r: {c: 0 for c in CAPS} for r in revs}
    for cv in d["cap_votes"]:
        c = int(cv["cap_idx"])
        for who in cv["reviewers_yes"]:
            if who in mat and c in CAPS:
                mat[who][c] = 1
    per_img = {r["reviewer"]: (r["per_image_yes"], r["per_image_n"]) for r in d["per_reviewer"]}
    return d, revs, mat, per_img


def load_dit(specs):
    mat, per_img, names = {}, {}, []
    for spec in specs:
        name, path = spec.split("=", 1)
        d = json.load(open(path, encoding="utf-8"))
        rev = d.get("reviewer") or name
        m = {c: 0 for c in CAPS}
        yes_img = tot_img = 0
        for a in d.get("answers", []):
            c = int(a["cap_idx"])
            y = bool(a.get("yes"))
            tot_img += 1
            if y:
                yes_img += 1
                if c in m:
                    m[c] = 1
        mat[name] = m
        per_img[name] = (yes_img, tot_img)
        names.append(name)
    return names, mat, per_img


def match(pi_revs, dit_names, mapping):
    # dit_name -> pi_name
    out = {}
    for dn in dit_names:
        if dn in mapping:
            out[dn] = mapping[dn]
            continue
        cand = [pr for pr in pi_revs if dn == pr or dn in pr or pr in dn]
        if len(cand) == 1:
            out[dn] = cand[0]
        else:
            out[dn] = None
    return out


def arm_rate(mat, revs, caps):
    """pooled: sum of per-caption(any) over reviewers×caps / (n_rev*n_caps)."""
    yes = sum(mat[r][c] for r in revs for c in caps)
    return yes, len(revs) * len(caps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pi", required=True)
    ap.add_argument("--dit", nargs="+", required=True)
    ap.add_argument("--map", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=5000)
    args = ap.parse_args()

    mapping = {}
    for s in args.map:
        a, b = s.split("=", 1)
        mapping[a.strip()] = b.strip()

    d_pi, pi_revs, pi_mat, pi_img = load_pi(args.pi)
    dit_names, dit_mat, dit_img = load_dit(args.dit)
    m = match(pi_revs, dit_names, mapping)

    matched = [(dn, pn) for dn, pn in m.items() if pn]
    unmatched = [dn for dn, pn in m.items() if not pn]

    def dget(mat_arm, name, c):
        return mat_arm[name][c]

    # per reviewer
    per_reviewer = []
    for dn, pn in matched:
        pi_yes = sum(pi_mat[pn][c] for c in CAPS)
        dit_yes = sum(dit_mat[dn][c] for c in CAPS)
        per_reviewer.append({
            "dit_reviewer": dn, "pi_reviewer": pn,
            "pi_cap_yes": pi_yes, "pi_cap_rate": pi_yes / len(CAPS),
            "dit_cap_yes": dit_yes, "dit_cap_rate": dit_yes / len(CAPS),
            "delta_cap_rate": (dit_yes - pi_yes) / len(CAPS),
            "pi_img": pi_img[pn], "dit_img": dit_img[dn],
        })

    n_rev = len(matched)
    pi_yes_all = sum(pi_mat[pn][c] for _, pn in matched for c in CAPS)
    dit_yes_all = sum(dit_mat[dn][c] for dn, _ in matched for c in CAPS)
    denom = n_rev * len(CAPS)
    pi_rate = pi_yes_all / denom if denom else float("nan")
    dit_rate = dit_yes_all / denom if denom else float("nan")
    delta = dit_rate - pi_rate

    # caption-level bootstrap over the 16 captions (resample caps, keep matched reviewers)
    rng = np.random.default_rng(20261125)
    deltas = []
    if n_rev > 0:
        for _ in range(args.boot):
            caps = list(rng.integers(0, len(CAPS), size=len(CAPS)))
            py = sum(pi_mat[pn][CAPS[c]] for _, pn in matched for c in caps)
            dy = sum(dit_mat[dn][CAPS[c]] for dn, _ in matched for c in caps)
            deltas.append((dy - py) / (n_rev * len(CAPS)))
    if deltas:
        lo, hi = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
    else:
        lo = hi = float("nan")

    # cap votes each arm
    cap_votes = []
    for c in CAPS:
        cap_votes.append({
            "cap_idx": c,
            "pi_votes": sum(pi_mat[pn][c] for _, pn in matched),
            "dit_votes": sum(dit_mat[dn][c] for dn, _ in matched),
            "n_rev": n_rev,
        })

    # verdict per prereg rule (§6.4)
    def verdict():
        if n_rev == 0:
            return "INCONCLUSIVE", "无匹配评审"
        same_dir = sum(1 for r in per_reviewer if r["delta_cap_rate"] > 0)
        if not math.isnan(lo) and lo > 0 and delta >= 0.15 and same_dir >= math.ceil(0.6 * n_rev):
            return "ADVANTAGE(weak)", f"Δ={delta:+.3f}, CI>0, {same_dir}/{n_rev} 同向"
        if not math.isnan(hi) and hi < 0 and delta <= -0.15:
            return "DISADVANTAGE", f"Δ={delta:.3f}, CI<0"
        if (not math.isnan(lo) and not math.isnan(hi) and lo <= 0 <= hi) or abs(delta) < 0.15:
            return "NO-ADVANTAGE", f"Δ={delta:+.3f}, |Δ|<0.15 或 CI 含 0"
        return "INCONCLUSIVE", f"Δ={delta:+.3f}"

    v, why = verdict()

    out = {
        "mode": "A档 π(M3)->DiT(新)",
        "n_reviewers_matched": n_rev,
        "reviewers_dit": dit_names,
        "reviewers_pi": pi_revs,
        "mapping": m,
        "unmatched_dit": unmatched,
        "pooled": {
            "pi_per_caption_rate": pi_rate, "pi_yes": pi_yes_all, "pi_n": denom,
            "pi_wilson": wilson(pi_yes_all, denom),
            "dit_per_caption_rate": dit_rate, "dit_yes": dit_yes_all, "dit_n": denom,
            "dit_wilson": wilson(dit_yes_all, denom),
            "delta": delta, "delta_ci95": [lo, hi],
        },
        "per_reviewer": per_reviewer,
        "cap_votes": cap_votes,
        "verdict": v,
        "verdict_reason": why,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print(f"matched reviewers: {n_rev}  unmatched(DiT): {unmatched}")
    print(f"π  per-caption pooled = {pi_rate*100:.1f}% ({pi_yes_all}/{denom})  Wilson {[round(x,3) for x in wilson(pi_yes_all,denom)]}")
    print(f"DiT per-caption pooled = {dit_rate*100:.1f}% ({dit_yes_all}/{denom})  Wilson {[round(x,3) for x in wilson(dit_yes_all,denom)]}")
    print(f"Δ(DiT-π) = {delta*100:+.1f}pp  boot95%CI [{lo*100:+.1f}, {hi*100:+.1f}]pp")
    for r in per_reviewer:
        print(f"  {r['dit_reviewer']:<18} π {r['pi_cap_yes']:>2}/16 ({r['pi_cap_rate']*100:4.1f}%)  DiT {r['dit_cap_yes']:>2}/16 ({r['dit_cap_rate']*100:4.1f}%)  Δ {r['delta_cap_rate']*100:+.1f}pp")
    print(f"VERDICT: {v}  ({why})")
    print("->", args.out)


if __name__ == "__main__":
    main()
