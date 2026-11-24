"""汇总 M3 人工盲评（5 名评审）：per-caption / per-image 可辨认率、Wilson CI、Fleiss kappa、每 caption 票数。

数据来源：
- 荷鲁斯：官方导出 CSV（per-image yes 0/1，64 行）
- echo：截图（per-caption 可辨张数 {3:2,5:1,8:2,15:3}）
- reviewer_B：截图（{2:4,15:3}）
- 小胖猫：截图（{0:1,3:3,6:1,9:3,15:3}）
- reviewer_D：截图（{0:1,6:4,11:3,14:4,15:3}）
"""
import csv
import json
import math
import os

CSV = r"C:\Users\taco\.dsh\attachments\v1\files\47\47ac3ed4316085cdf31ff368c5b411a9c9cccccb0bd88fb16a0efd72aa7f7ce1\m3_blind_荷鲁斯.csv"
OUT = r"D:\Pi\runs\m3\cloud\blind\human_review_5raters.json"
N = 16


def wilson(k, n, z=1.96):
    if n == 0:
        return [0, 0]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0, c - m), min(1, c + m)]


# ---- 荷鲁斯 from CSV ----
h = {i: [0, 0, 0, 0] for i in range(N)}  # cap -> counts per seed slot? just count yes & total
h_cnt = [0] * N
h_tot = [0] * N
with open(CSV, encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        c = int(row["cap_idx"]); y = int(row["yes"])
        h_cnt[c] += y; h_tot[c] += 1

reviewers = {}
reviewers["荷鲁斯"] = {"cap_yes_cnt": h_cnt, "cap_total": h_tot}
# others from screenshots (per-caption recognizable count /4)
shots = {
    "echo": {3: 2, 5: 1, 8: 2, 15: 3},
    "reviewerB_截图104858": {2: 4, 15: 3},
    "小胖猫": {0: 1, 3: 3, 6: 1, 9: 3, 15: 3},
    "reviewerD_截图114051": {0: 1, 6: 4, 11: 3, 14: 4, 15: 3},
}
for name, d in shots.items():
    cnt = [0] * N
    for c, v in d.items():
        cnt[c] = v
    reviewers[name] = {"cap_yes_cnt": cnt, "cap_total": [4] * N}

# ---- per reviewer summary + binary matrix (any-yes per caption) ----
rows = []
binary = {}  # name -> list 0/1 length16
for name, r in reviewers.items():
    cy = [1 if r["cap_yes_cnt"][c] >= 1 else 0 for c in range(N)]
    binary[name] = cy
    pc_yes = sum(cy)
    im_yes = sum(r["cap_yes_cnt"])
    im_n = sum(r["cap_total"])
    rows.append({
        "reviewer": name,
        "per_caption_yes": pc_yes, "per_caption_rate": round(pc_yes / N, 4),
        "per_caption_wilson": [round(x, 4) for x in wilson(pc_yes, N)],
        "per_image_yes": im_yes, "per_image_n": im_n, "per_image_rate": round(im_yes / im_n, 4),
        "per_image_wilson": [round(x, 4) for x in wilson(im_yes, im_n)],
    })

names = list(binary.keys())
# pooled
pc_total = sum(sum(binary[n]) for n in names)
im_total = sum(sum(reviewers[n]["cap_yes_cnt"]) for n in names)
im_n_total = sum(sum(reviewers[n]["cap_total"]) for n in names)
pooled_pc = pc_total / (N * len(names))
pooled_im = im_total / im_n_total
rates = sorted(r["per_caption_rate"] for r in rows)
median_rate = (rates[len(rates)//2] if len(rates) % 2 else (rates[len(rates)//2-1]+rates[len(rates)//2])/2)
n_pass = sum(1 for r in rows if r["per_caption_rate"] >= 0.5)

# ---- Fleiss kappa (16 items x 5 raters, 2 categories) ----
def fleiss(binary_by_rater, n_items):
    raters = list(binary_by_rater.values())
    n = len(raters)
    P_i = []
    pj = [0, 0]
    for i in range(n_items):
        c1 = sum(raters[k][i] for k in range(n))
        c0 = n - c1
        P_i.append(((c1 * c1 + c0 * c0) - n) / (n * (n - 1)))
        pj[0] += c0; pj[1] += c1
    Pbar = sum(P_i) / n_items
    tot = n * n_items
    p = [pj[0] / tot, pj[1] / tot]
    Pe = sum(x * x for x in p)
    return (Pbar - Pe) / (1 - Pe) if (1 - Pe) else float("nan")

kappa = fleiss(binary, N)

# ---- per-caption vote counts ----
cap_votes = []
for c in range(N):
    v = sum(binary[n][c] for n in names)
    cap_votes.append({"cap_idx": c, "votes_any_yes": v, "n_raters": len(names),
                      "reviewers_yes": [n for n in names if binary[n][c]]})

payload = {
    "n_reviewers": len(names),
    "n_items": N,
    "per_reviewer": rows,
    "pooled": {
        "per_caption_rate": round(pooled_pc, 4),
        "per_caption_yes": pc_total, "per_caption_n": N * len(names),
        "per_caption_wilson": [round(x, 4) for x in wilson(pc_total, N * len(names))],
        "per_image_rate": round(pooled_im, 4),
        "per_image_yes": im_total, "per_image_n": im_n_total,
        "per_image_wilson": [round(x, 4) for x in wilson(im_total, im_n_total)],
        "median_per_caption_rate": round(median_rate, 4),
        "n_reviewers_pass_50": n_pass,
    },
    "fleiss_kappa": round(kappa, 4),
    "cap_votes": cap_votes,
    "verdict": ("M3-PASS" if (median_rate >= 0.5 and pooled_pc >= 0.5) else "M3-FAIL"),
}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(payload, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)


def pct(x):
    return f"{100*x:.1f}%"


print("=== 每位评审 ===")
for r in rows:
    print(f"{r['reviewer']:<22} per-caption {r['per_caption_yes']}/16={pct(r['per_caption_rate'])} "
          f"CI[{pct(r['per_caption_wilson'][0])},{pct(r['per_caption_wilson'][1])}] | "
          f"per-image {r['per_image_yes']}/{r['per_image_n']}={pct(r['per_image_rate'])}")
print("\n=== 汇总(5人) ===")
print(f"pooled per-caption: {pc_total}/{N*len(names)} = {pct(pooled_pc)} CI[{pct(payload['pooled']['per_caption_wilson'][0])},{pct(payload['pooled']['per_caption_wilson'][1])}]")
print(f"pooled per-image  : {im_total}/{im_n_total} = {pct(pooled_im)} CI[{pct(payload['pooled']['per_image_wilson'][0])},{pct(payload['pooled']['per_image_wilson'][1])}]")
print(f"median per-caption rate = {pct(median_rate)}; reviewers>=50% = {n_pass}/5; Fleiss kappa={kappa:.3f}")
print(f"VERDICT = {payload['verdict']}")
print("\n=== 每 caption 票数(任意可辨) ===")
for cv in cap_votes:
    print(f"cap{cv['cap_idx']:>2}: {cv['votes_any_yes']}/5   {','.join(cv['reviewers_yes'])}")
print("\nJSON ->", OUT)
