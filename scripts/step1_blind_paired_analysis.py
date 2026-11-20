"""Step 1 blind-review WITHIN-REVIEWER paired analysis (supplementary, non-gating).

Protocol docs/55 §5.2 registers an ABSOLUTE gate (each reviewer >=50% on the 64
target images) and explicitly says the base arm is "仅用于盲看内部对照，不作为
Step 1 判据的一部分". This script does NOT change that gate. It provides a
supplementary view: each reviewer is their own control, so their personal
severity criterion (strict "every caption word must be visible" vs lenient
"looks somewhat like the caption") cancels out when comparing target vs base
on the SAME (caption, seed) pair.

Read-only: reads blind_key.csv + blind_scores_human.csv, prints/writes JSON.
"""
import csv, json, math, os
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(ROOT, "runs", "genfloor", "dit_p2_s0")
BLIND = os.path.join(RUN, "blind")
SCORES = os.path.join(BLIND, "blind_scores_human.csv")
KEY = os.path.join(BLIND, "blind_key.csv")
OUT = os.path.join(BLIND, "paired_analysis.json")


def binom_two_sided(k, n):
    """Exact two-sided binomial test for McNemar discordant pairs."""
    if n == 0:
        return 1.0
    probs = [math.comb(n, i) * 0.5 ** n for i in range(n + 1)]
    observed = probs[k]
    return min(1.0, sum(x for x in probs if x <= observed + 1e-12))


def main():
    with open(KEY, encoding="utf-8-sig", newline="") as f:
        key = {r["image_id"]: r for r in csv.DictReader(f)}
    with open(SCORES, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    by_rev = defaultdict(dict)
    for r in rows:
        by_rev[r["reviewer"].strip()][r["image_id"].strip()] = int(r["recognizable_0_1"])

    # (caption, seed) -> {arm: image_id}; expect 64 pairs, each with dit + base
    pairs = defaultdict(dict)
    for iid, row in key.items():
        pairs[(row["caption"], row["seed"])][row["arm"]] = iid
    paired = [(v["dit"], v["base"]) for v in pairs.values() if "dit" in v and "base" in v]

    out = {
        "schema_version": "step1_blind_paired_v1",
        "role": "辅助分析（非过门判据；协议 §5.2 的绝对门未被改写）",
        "n_pairs": len(paired),
        "note": "同一评审对同一 (caption, seed) 的 dit vs base 配对比较；评审自身严格度在配对内抵消。",
        "reviewers": {},
    }
    print(f"caption-seed pairs = {len(paired)} (expect 64)\n")
    hdr = f"{'reviewer':<10} {'target':>8} {'base':>8} {'diff':>9} | {'t>b':>4} {'b>t':>4} {'both1':>5} {'both0':>5} | {'McNemar p':>10}"
    print(hdr)
    print("-" * len(hdr))
    for rev in sorted(by_rev):
        d = by_rev[rev]
        kt = sum(d[t] for t, b in paired)
        kb = sum(d[b] for t, b in paired)
        tb = sum(1 for t, b in paired if d[t] == 1 and d[b] == 0)
        bt = sum(1 for t, b in paired if d[t] == 0 and d[b] == 1)
        both1 = sum(1 for t, b in paired if d[t] == 1 and d[b] == 1)
        both0 = sum(1 for t, b in paired if d[t] == 0 and d[b] == 0)
        n_disc = tb + bt
        p = binom_two_sided(min(tb, bt), n_disc)
        out["reviewers"][rev] = {
            "target_recognizable": kt, "base_recognizable": kb,
            "n": len(paired), "diff_pp": (kt - kb) / len(paired) * 100,
            "target_wins": tb, "base_wins": bt,
            "both_recognizable": both1, "neither_recognizable": both0,
            "mcnemar_exact_p_two_sided": p,
        }
        print(f"{rev:<10} {kt:>5}/64 {kb:>5}/64 {(kt-kb)/64*100:>+8.2f}pp | {tb:>4} {bt:>4} {both1:>5} {both0:>5} | {p:>10.4f}")

    out["all_reviewers_prefer_target"] = all(
        v["target_wins"] > v["base_wins"] for v in out["reviewers"].values()
    )
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"\nall reviewers prefer target: {out['all_reviewers_prefer_target']}")
    print("saved", OUT)


if __name__ == "__main__":
    main()
