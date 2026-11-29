"""Scale-1 盲评正式汇总：jgg 完整 CSV + 4 位评审截图汇总计数 -> per-arm per-caption 合并率、
Wilson CI、每评审率、DiT-π 配对（rater 级）与 sign 检验，按 docs/82 判据（per-caption ≥50%）给 USABLE/NOT。
"""
import csv
import json
import math
import os

JGG = r"C:\Users\taco\.dsh\attachments\v1\files\15\1571bc376576a4f0ad1113f445e9918e271879954a5b3b5173adc3c83956cdd2\m3b_blind_combined_jgg.csv"
OUTDIR = r"D:\Pi\runs\scale\cloud\blind"
CAPS = list(range(16))


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - m), min(1.0, c + m)]


def parse_jgg(path):
    # CSV 列: arm,cap_idx,seed,caption,yes  -> per arm, per cap any seed yes; per image yes
    capyes = {"pi_327m": {c: 0 for c in CAPS}, "dit_314m": {c: 0 for c in CAPS}}
    img_yes = {"pi_327m": 0, "dit_314m": 0}; img_n = {"pi_327m": 0, "dit_314m": 0}
    nrow = 0
    with open(path, encoding="utf-8", errors="ignore") as f:
        rd = csv.DictReader(f)
        for row in rd:
            arm = row["arm"].strip(); c = int(row["cap_idx"]); y = str(row["yes"]).strip() in ("1", "True", "true", "yes", "是")
            img_n[arm] += 1; img_yes[arm] += int(y)
            if y:
                capyes[arm][c] = 1
            nrow += 1
    return {a: {"per_caption_yes": sum(capyes[a].values()), "per_caption_n": 16,
                "per_image_yes": img_yes[a], "per_image_n": img_n[a]} for a in capyes}, nrow


jgg, nrow = parse_jgg(JGG)
print("jgg rows", nrow, "jgg summary", jgg)

# 4 位截图评审：per_caption_yes(n=16) + per_image_yes(n=64) 从截图读取
raters = {
    "echo":  {"pi_327m": {"per_caption_yes": 6, "per_image_yes": 15}, "dit_314m": {"per_caption_yes": 7,  "per_image_yes": 24}},
    "U1(reviewer 3/16)": {"pi_327m": {"per_caption_yes": 3, "per_image_yes": 9},  "dit_314m": {"per_caption_yes": 8,  "per_image_yes": 19}},
    "U2(reviewer 1/16)": {"pi_327m": {"per_caption_yes": 1, "per_image_yes": 1},  "dit_314m": {"per_caption_yes": 3,  "per_image_yes": 3}},
    "7":     {"pi_327m": {"per_caption_yes": 5, "per_image_yes": 13}, "dit_314m": {"per_caption_yes": 9,  "per_image_yes": 19}},
    "jgg":   {"pi_327m": {"per_caption_yes": jgg["pi_327m"]["per_caption_yes"], "per_image_yes": jgg["pi_327m"]["per_image_yes"]},
              "dit_314m": {"per_caption_yes": jgg["dit_314m"]["per_caption_yes"], "per_image_yes": jgg["dit_314m"]["per_image_yes"]}},
}
names = list(raters.keys())
N = len(names)

res = {}
for arm in ["pi_327m", "dit_314m"]:
    cap_yes = [raters[r][arm]["per_caption_yes"] for r in names]
    pooled_yes = sum(cap_yes); pooled_n = N * 16
    img_yes = sum(raters[r][arm]["per_image_yes"] for r in names); img_n = N * 64
    per_rater = {r: raters[r][arm]["per_caption_yes"] / 16 for r in names}
    res[arm] = {
        "n_reviewers": N,
        "per_caption_pooled_rate": pooled_yes / pooled_n,
        "per_caption_pooled_yes_n": [pooled_yes, pooled_n],
        "per_caption_wilson": wilson(pooled_yes, pooled_n),
        "per_caption_rater_mean": sum(per_rater.values()) / N,
        "per_caption_per_rater": per_rater,
        "per_image_pooled_rate": img_yes / img_n,
        "per_image_yes_n": [img_yes, img_n],
        "static_usable_50pct": bool((pooled_yes / pooled_n) >= 0.5),
    }

# 配对：rater 级 DiT - pi（per_caption）
deltas = [raters[r]["dit_314m"]["per_caption_yes"] - raters[r]["pi_327m"]["per_caption_yes"] for r in names]
pos = sum(1 for d in deltas if d > 0); neg = sum(1 for d in deltas if d < 0)
# 精确 sign 检验（双侧）
from math import comb
nz = pos + neg
p_two = min(1.0, 2 * sum(comb(nz, k) for k in range(0, min(pos, neg) + 1)) / (2 ** nz)) if nz > 0 else 1.0
paired = {"per_rater_delta_caps": dict(zip(names, deltas)),
          "mean_delta": sum(deltas) / N,
          "n_pos": pos, "n_neg": neg, "sign_test_p_two_sided": p_two}

out = {"experiment": "Scale-1 blind review", "criterion": "per-caption discernible >= 50% (docs/82)",
       "reviewers": names, "per_reviewer_counts": raters, "arms": res, "paired_dit_minus_pi": paired}
os.makedirs(OUTDIR, exist_ok=True)
json.dump(out, open(os.path.join(OUTDIR, "scale1_verdict.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)

print("\n== VERDICT ==")
for arm in res:
    r = res[arm]
    print(f"{arm}: per-caption pooled {r['per_caption_pooled_rate']*100:.1f}% "
          f"({r['per_caption_pooled_yes_n'][0]}/{r['per_caption_pooled_yes_n'][1]}) "
          f"Wilson[{r['per_caption_wilson'][0]*100:.1f},{r['per_caption_wilson'][1]*100:.1f}] "
          f"rater_mean {r['per_caption_rater_mean']*100:.1f}% "
          f"per_image {r['per_image_pooled_rate']*100:.1f}%  => {'USABLE' if r['static_usable_50pct'] else 'NOT-USABLE'}")
print("paired DiT-pi (per-caption caps):", paired)
print("\nper-rater per-caption yes/16:")
for r in names:
    print(f"  {r:<20} pi {raters[r]['pi_327m']['per_caption_yes']:>2}/16   dit {raters[r]['dit_314m']['per_caption_yes']:>2}/16")
