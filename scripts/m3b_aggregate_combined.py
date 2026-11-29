"""M3b 合并盲评汇总：读合并页导出的 JSON（answers 含 arm），按臂拆分，
分别与 π(M3 5 人票) 做配对比较；并给 D1-vs-D2。

用法:
  python scripts/m3b_aggregate_combined.py \
    --pi runs/m3/cloud/blind/human_review_5raters.json \
    --rev 荷鲁斯=runs/m3b/cloud/blind/reviews/horus.json \
    --rev echo=runs/m3b/cloud/blind/reviews/echo.json ... \
    --out runs/m3b/cloud/blind/human_review_pi_vs_dit.json
"""
import argparse, json, math, os
import numpy as np

CAPS = list(range(16))


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n; den = 1 + z * z / n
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
    return revs, mat


def load_rev(path):
    d = json.load(open(path, encoding="utf-8"))
    rev = d.get("reviewer", "reviewer")
    arms = {}
    for a in d.get("answers", []):
        arm = a["arm"]; c = int(a["cap_idx"]); y = bool(a.get("yes"))
        arms.setdefault(arm, {c: 0 for c in CAPS})
        if y and c in arms[arm]:
            arms[arm][c] = 1
    return rev, arms


def match(pi_revs, name):
    cand = [pr for pr in pi_revs if name == pr or name in pr or pr in name]
    return cand[0] if len(cand) == 1 else None


def verdict(delta, lo, hi, per_rev_deltas):
    n = len(per_rev_deltas)
    same_dir = sum(1 for x in per_rev_deltas if x > 0)
    if not math.isnan(lo) and lo > 0 and delta >= 0.15 and same_dir >= math.ceil(0.6 * n):
        return "ADVANTAGE(weak)", f"Δ={delta:+.3f}, CI>0, {same_dir}/{n} 同向"
    if not math.isnan(hi) and hi < 0 and delta <= -0.15:
        return "DISADVANTAGE", f"Δ={delta:.3f}, CI<0"
    if (not math.isnan(lo) and not math.isnan(hi) and lo <= 0 <= hi) or abs(delta) < 0.15:
        return "NO-ADVANTAGE", f"Δ={delta:+.3f}, |Δ|<0.15 或 CI 含 0"
    return "INCONCLUSIVE", f"Δ={delta:+.3f}"


def compare_arm(arm, matched, pi_mat, rev_arms, boot=5000):
    # matched: list of (rev_name, pi_name) that HAVE this arm
    pn = [(r, p) for (r, p) in matched if arm in rev_arms[r]]
    if not pn:
        return None
    n_rev = len(pn)
    pi_yes = sum(pi_mat[p][c] for _, p in pn for c in CAPS)
    dit_yes = sum(rev_arms[r][arm][c] for r, _ in pn for c in CAPS)
    denom = n_rev * len(CAPS)
    pr = pi_yes / denom; dr = dit_yes / denom; delta = dr - pr
    rng = np.random.default_rng(20261126)
    ds = []
    for _ in range(boot):
        caps = list(rng.integers(0, len(CAPS), size=len(CAPS)))
        py = sum(pi_mat[p][CAPS[c]] for _, p in pn for c in caps)
        dy = sum(rev_arms[r][arm][CAPS[c]] for r, _ in pn for c in caps)
        ds.append((dy - py) / (n_rev * len(CAPS)))
    lo, hi = float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))
    per_rev = []
    for r, p in pn:
        py = sum(pi_mat[p][c] for c in CAPS); dy = sum(rev_arms[r][arm][c] for c in CAPS)
        per_rev.append({"rev": r, "pi": p, "pi_yes": py, "dit_yes": dy,
                        "pi_rate": py / 16, "dit_rate": dy / 16, "delta": (dy - py) / 16})
    v, why = verdict(delta, lo, hi, [x["delta"] for x in per_rev])
    cap_votes = [{"cap_idx": c,
                  "pi_votes": sum(pi_mat[p][c] for _, p in pn),
                  "dit_votes": sum(rev_arms[r][arm][c] for r, _ in pn),
                  "n_rev": n_rev} for c in CAPS]
    return {"arm": arm, "n_rev": n_rev,
            "pooled": {"pi_rate": pr, "pi_yes": pi_yes, "pi_n": denom, "pi_wilson": wilson(pi_yes, denom),
                       "dit_rate": dr, "dit_yes": dit_yes, "dit_n": denom, "dit_wilson": wilson(dit_yes, denom),
                       "delta": delta, "delta_ci95": [lo, hi]},
            "per_reviewer": per_rev, "cap_votes": cap_votes, "verdict": v, "verdict_reason": why}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pi", required=True)
    ap.add_argument("--rev", action="append", required=True, help="name=导出json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pi_revs, pi_mat = load_pi(args.pi)
    rev_arms = {}; names = {}
    for spec in args.rev:
        name, path = spec.split("=", 1)
        rev, arms = load_rev(path)
        rev_arms[name] = arms; names[name] = rev

    matched = []
    unmatched = []
    for name in rev_arms:
        pn = match(pi_revs, name if name else names[name])
        if pn:
            matched.append((name, pn))
        else:
            unmatched.append(name)

    all_arms = sorted({a for arms in rev_arms.values() for a in arms})
    results = {}
    for a in all_arms:
        results[a] = compare_arm(a, matched, pi_mat, rev_arms)

    # D1 vs D2 paired (if both present)
    d1d2 = None
    if len(all_arms) >= 2:
        a0, a1 = all_arms[0], all_arms[1]
        pn = [r for r, _ in matched if a0 in rev_arms[r] and a1 in rev_arms[r]]
        if pn:
            rng = np.random.default_rng(20261126); ds = []
            def rate(arm):
                yy = sum(rev_arms[r][arm][c] for r in pn for c in CAPS); return yy / (len(pn) * 16)
            delta = rate(a1) - rate(a0)
            for _ in range(5000):
                caps = list(rng.integers(0, 16, size=16))
                ya = sum(rev_arms[r][a0][CAPS[c]] for r in pn for c in caps)
                yb = sum(rev_arms[r][a1][CAPS[c]] for r in pn for c in caps)
                ds.append((yb - ya) / (len(pn) * 16))
            d1d2 = {"a": a0, "b": a1, "delta_rate_b_minus_a": delta,
                    "ci95": [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))]}

    out = {"n_matched": len(matched), "matched": matched, "unmatched": unmatched,
           "arms": results, "pairwise": d1d2}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print(f"matched reviewers (vs π): {len(matched)}  unmatched: {unmatched}")
    for a in all_arms:
        r = results[a]; p = r["pooled"]
        print(f"\n[{a}] n_rev={r['n_rev']}")
        print(f"  π   per-caption {p['pi_rate']*100:.1f}% ({p['pi_yes']}/{p['pi_n']}) Wilson {[round(x,3) for x in p['pi_wilson']]}")
        print(f"  DiT per-caption {p['dit_rate']*100:.1f}% ({p['dit_yes']}/{p['dit_n']}) Wilson {[round(x,3) for x in p['dit_wilson']]}")
        print(f"  Δ(DiT-π) {p['delta']*100:+.1f}pp  95%CI [{p['delta_ci95'][0]*100:+.1f},{p['delta_ci95'][1]*100:+.1f}]pp")
        for rv in r["per_reviewer"]:
            print(f"    {rv['rev']:<16} π {rv['pi_yes']:>2}/16  DiT {rv['dit_yes']:>2}/16  Δ {rv['delta']*100:+.1f}pp")
        print(f"  VERDICT: {r['verdict']} ({r['verdict_reason']})")
    if d1d2:
        print(f"\n[{d1d2['a']} vs {d1d2['b']}] Δ={d1d2['delta_rate_b_minus_a']*100:+.1f}pp CI [{d1d2['ci95'][0]*100:+.1f},{d1d2['ci95'][1]*100:+.1f}]pp")
    print("\n->", args.out)


if __name__ == "__main__":
    main()
