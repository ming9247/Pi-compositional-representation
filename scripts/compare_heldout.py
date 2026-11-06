"""② H3 配对检验：在**同一批 A 类留出组合**上比较「部分条件(ours)」 vs 「全条件(B0)」。

为什么要单独一个脚本
-------------------
`eval_heldout.py` 的 G1/G2 是**单模型**的门槛（已见 vs 留出，检验实验设计是否可测）。
H3 要回答的是**两臂之差**：同样的留出组合、同样的生成种子，partial 的留出准确率是否
显著高于 full(B0)。这是**配对**比较（同 combo、同 seed），必须配对 bootstrap。

本脚本读两个 `heldout.json`，从每 combo 的 `pred_oh/pred_shape` 重建逐样本命中，
按 (combo, sample 序号=seed) 对齐，做配对 bootstrap（B=10000）。

用法::
    & $py scripts\\compare_heldout.py --full D:\\Pi\\runs\\heldout\\eval_full `
        --partial D:\\Pi\\runs\\heldout\\eval_partial `
        --out D:\\Pi\\runs\\heldout\\compare.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def hits_by_combo(results, kind):
    """从 results[kind] 重建 {(oh,sh): np.array(bool)}。"""
    out = {}
    for r in results[kind]:
        oh, sh = int(r["object_hue"]), int(r["shape"])
        po = np.asarray(r["pred_oh"], dtype=np.int64)
        ps = np.asarray(r["pred_shape"], dtype=np.int64)
        hit = (po == oh) & (ps == sh)
        out[(oh, sh)] = hit
    return out


def paired_bootstrap(a, b, B=10000, seed=0):
    """配对 bootstrap：a、b 逐位配对（同 combo+seed）。返回 mean(a-b) 与 95% CI。"""
    a = np.asarray(a, float); b = np.asarray(b, float)
    assert len(a) == len(b) and len(a) > 0
    n = len(a)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(B):
        i = rng.integers(0, n, size=n)
        diffs.append(a[i].mean() - b[i].mean())
    diffs = np.array(diffs)
    return (float(a.mean() - b.mean()),
            float(np.percentile(diffs, 2.5)),
            float(np.percentile(diffs, 97.5)))


def flat_aligned(hmap_a, hmap_b, combos):
    """按 combos 顺序取逐样本命中并展平（配对：同 combo 下按样本序号对齐，取较短长度）。"""
    A, B = [], []
    for c in combos:
        if c in hmap_a and c in hmap_b:
            n = min(len(hmap_a[c]), len(hmap_b[c]))
            A.append(hmap_a[c][:n]); B.append(hmap_b[c][:n])
    return np.concatenate(A), np.concatenate(B)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", required=True, help="full(B0) 的 heldout.json")
    ap.add_argument("--partial", required=True, help="partial(ours) 的 heldout.json")
    ap.add_argument("--out", default=r"D:\Pi\runs\heldout\compare.json")
    ap.add_argument("--bootstrap", type=int, default=10000)
    args = ap.parse_args()

    jf, jp = load(args.full), load(args.partial)
    rf, rp = jf["results"], jp["results"]

    hf, hs_f = hits_by_combo(rf, "heldout"), hits_by_combo(rf, "seen")
    hp, hs_p = hits_by_combo(rp, "heldout"), hits_by_combo(rp, "seen")

    # 对齐的 combo 顺序（以 full 的留出顺序为准）
    combos = [(int(r["object_hue"]), int(r["shape"])) for r in rf["heldout"]]

    def mean_h(hmap, cs):
        vals = [hmap[c].mean() for c in cs if c in hmap]
        return float(np.mean(vals)) if vals else float("nan")

    full_ho = mean_h(hf, combos)          # B0 留出准确率（G2 指标）
    part_ho = mean_h(hp, combos)          # ours 留出准确率
    full_seen = mean_h(hs_f, list(hs_f))  # B0 已见准确率（G1 指标）
    part_seen = mean_h(hs_p, list(hs_p))

    # 配对 bootstrap：heldout 上 ours - B0
    A, B = flat_aligned(hp, hf, combos)
    if len(A) >= 2:
        obs, lo, hi = paired_bootstrap(A, B, B=args.bootstrap)
    else:
        obs = lo = hi = float("nan")

    print("=" * 74)
    print("② A 类留出组合 · H3 配对检验（同 combo 同 seed）")
    print("=" * 74)
    print(f"{'指标':<34}{'full(B0)':>14}{'partial(ours)':>16}")
    print(f"{'G1 已见组合准确率 (>90%)':<34}{full_seen:>14.3f}{part_seen:>16.3f}")
    print(f"{'G2 留出组合准确率 (10-50%)':<34}{full_ho:>14.3f}{part_ho:>16.3f}")
    print("-" * 74)
    print(f"H3 效应 Δ = partial − full（留出）= {obs:+.4f}   95%CI [{lo:+.4f}, {hi:+.4f}]")
    print("  配对 bootstrap B=%d，配对单位 = (combo, seed)，样本数 = %d" % (args.bootstrap, len(A)))
    print(f"  G2 判定(full)：{'✅ 落在 10-50%' if 0.10 <= full_ho <= 0.50 else '❌ 不在 10-50%'}")
    print(f"  方向：{'partial 优于 full' if obs > 0 else 'partial 不优于 full'}；"
          f"CI 是否跨 0：{'是(不显著)' if lo <= 0 <= hi else '否(显著)'}")

    payload = {
        "combos": combos,
        "full": {"heldout": full_ho, "seen": full_seen},
        "partial": {"heldout": part_ho, "seen": part_seen},
        "H3_delta_heldout": {"obs": obs, "ci95_low": lo, "ci95_high": hi,
                             "bootstrap_B": args.bootstrap, "n_pairs": int(len(A)),
                             "significant": bool(not (lo <= 0 <= hi))},
        "per_combo": [
            {"object_hue": oh, "shape": sh,
             "full_acc": float(hf[(oh, sh)].mean()) if (oh, sh) in hf else None,
             "partial_acc": float(hp[(oh, sh)].mean()) if (oh, sh) in hp else None}
            for (oh, sh) in combos
        ],
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("\n->", args.out)


if __name__ == "__main__":
    main()
