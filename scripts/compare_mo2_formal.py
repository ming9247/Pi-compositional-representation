"""Workstream D 正式对照 v1：B0(omit=0) vs Ours(omit=0.3)，各 2 训练种子。

读 4 份 eval.json（runs/multiobject_v2/formal/<arm>_s<k>/eval.json，由 eval_multiobject_v2.py 生成，
G1 用 5 生成种子、G2 用 10 生成种子），重算每个 (场景, 生成种子) 的 G2 both 命中，做：

  · Ours − B0 的**配对 bootstrap**（按 (场景, 生成种子) 对齐；同一训练种子配对 + 4 组配对 + 跨种子 merged），95%CI；
  · 每个模型的 G1/G2 both、G2 counter 物体 hue/shape/paired、snap 率；
  · 跨 2 训练种子的均值与范围；Welch t（n=2，仅供参考）。

产出 runs/multiobject_v2/formal/summary.json + report.png。

用法::

    & $py scripts\\compare_mo2_formal.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

try:  # 控制台/日志用 utf-8，避免 Windows GBK 无法编码 Δ/− 等字符
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, r"D:\Pi")
from pi.data.multiobject_v2 import canonical_pairs  # noqa: E402


def load_eval(d):
    with open(os.path.join(d, "eval.json"), encoding="utf-8") as f:
        return json.load(f)


def g2_hits_from_eval(ev, labels):
    """从 eval.json 的 per_seed.heldout 重算 (S,n) 的 both 命中（场景,生成种子）。"""
    labs = np.asarray(labels, dtype=np.int64)
    hits = []
    for ps in ev["per_seed"]["heldout"]:
        pr = ps["preds"]
        lh = np.asarray(pr["left_hue"]); ls = np.asarray(pr["left_shape"])
        rh = np.asarray(pr["right_hue"]); rs = np.asarray(pr["right_shape"])
        ok = (lh == labs[:, 0]) & (ls == labs[:, 1]) & (rh == labs[:, 2]) & (rs == labs[:, 3])
        hits.append(ok.astype(np.float64))
    return np.stack(hits, 0)     # (S,n)


def decomposition(ev, labels, which):
    """counter 物体 hue/shape/paired、snap 率、伙伴物体。”跨该模型所有生成种子聚合。"""
    labs = np.asarray(labels, dtype=np.int64)
    which = np.asarray(which, dtype=np.int64)
    can = {}
    for h, s in canonical_pairs():
        can.setdefault(h, set()).add(s)
    cnt_hue = cnt_shape = cnt_both = 0
    cat = {"both_ok": 0, "hue_ok_shape_bad": 0, "shape_ok_hue_bad": 0, "both_bad": 0}
    snap = 0
    partner = 0
    n = 0
    for ps in ev["per_seed"]["heldout"]:
        pr = ps["preds"]
        for i in range(len(labs)):
            w = int(which[i])
            lab = labs[i]
            if w == 0:
                th, ts = int(lab[0]), int(lab[1]); ph, psn = pr["left_hue"][i], pr["left_shape"][i]
                oth, ots = int(lab[2]), int(lab[3]); poh, pos = pr["right_hue"][i], pr["right_shape"][i]
            else:
                th, ts = int(lab[2]), int(lab[3]); ph, psn = pr["right_hue"][i], pr["right_shape"][i]
                oth, ots = int(lab[0]), int(lab[1]); poh, pos = pr["left_hue"][i], pr["left_shape"][i]
            hue_ok = bool(ph == th); shape_ok = bool(psn == ts)
            cnt_hue += int(hue_ok); cnt_shape += int(shape_ok); cnt_both += int(hue_ok and shape_ok)
            if hue_ok and shape_ok:
                cat["both_ok"] += 1
            elif hue_ok and not shape_ok:
                cat["hue_ok_shape_bad"] += 1
                if int(psn) in can.get(th, set()):
                    snap += 1
            elif (not hue_ok) and shape_ok:
                cat["shape_ok_hue_bad"] += 1
            else:
                cat["both_bad"] += 1
            partner += int(bool(poh == oth) and bool(pos == ots))
            n += 1
    f = lambda a, b: float(a / b) if b else float("nan")
    return {
        "n": n,
        "hue_acc": f(cnt_hue, n), "shape_acc": f(cnt_shape, n), "paired_acc": f(cnt_both, n),
        "cat_both_ok": f(cat["both_ok"], n),
        "cat_hue_ok_shape_bad": f(cat["hue_ok_shape_bad"], n),
        "cat_shape_ok_hue_bad": f(cat["shape_ok_hue_bad"], n),
        "cat_both_bad": f(cat["both_bad"], n),
        "snap_rate": f(snap, cat["hue_ok_shape_bad"]) if cat["hue_ok_shape_bad"] else 0.0,
        "partner_paired_acc": f(partner, n),
    }


def paired_boot(hb, ho, B=10000, seed=0):
    """hb,ho: (S,n) 0/1，按 (场景,生成种子) 槽位对齐重采样。返回 Δ=Ours−B0 的 obs,lo,hi。"""
    a = hb.reshape(-1).astype(np.float64)
    b = ho.reshape(-1).astype(np.float64)
    n = len(a)
    rng = np.random.default_rng(seed)
    obs = float(b.mean() - a.mean())
    diffs = np.empty(B)
    for k in range(B):
        idx = rng.integers(0, n, size=n)
        diffs[k] = b[idx].mean() - a[idx].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return obs, float(lo), float(hi), n


def welch_t(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if len(x) < 2 or len(y) < 2:
        return float("nan"), float("nan")
    mx, my = x.mean(), y.mean()
    vx, vy = x.var(ddof=1), y.var(ddof=1)
    se = np.sqrt(vx / len(x) + vy / len(y))
    if se < 1e-12:
        return float("nan"), float("nan")
    t = (mx - my) / se
    try:
        from scipy import stats
        p = float(2 * stats.t.sf(abs(t), df=len(x) + len(y) - 2))
    except Exception:
        p = float("nan")
    return float(t), p


def _bar_report(path, rows, deltas, title="Workstream D formal v1: B0 vs Ours (mo2)"):
    """简易报告图：左=G1/G2 both 柱状（按模型）；右=Ours−B0 Δ 及 CI。"""
    try:
        from PIL import Image, ImageDraw
        W, H = 1100, 560
        img = Image.new("RGB", (W, H), (255, 255, 255))
        d = ImageDraw.Draw(img)
        d.text((20, 12), title, fill=(0, 0, 0))
        labels = [r["name"] for r in rows]
        g1 = [r["G1_both"] for r in rows]
        g2 = [r["G2_both"] for r in rows]
        # 左图：分组柱状
        x0, y0, plot_w, plot_h = 60, 90, 560, 380
        d.line([(x0, y0), (x0, y0 + plot_h), (x0 + plot_w, y0 + plot_h)], fill=(0, 0, 0))
        n = len(rows)
        gw = plot_w / max(n, 1)
        bw = gw * 0.32
        for i, r in enumerate(rows):
            cx = x0 + gw * (i + 0.5)
            for j, (val, col) in enumerate(((g1[i], (90, 140, 230)), (g2[i], (230, 120, 90)))):
                bx = cx - bw + j * bw
                bh = val * plot_h
                d.rectangle([bx, y0 + plot_h - bh, bx + bw * 0.9, y0 + plot_h], fill=col)
                d.text((bx, y0 + plot_h - bh - 12), f"{val:.2f}", fill=(0, 0, 0))
            d.text((cx - gw * 0.35, y0 + plot_h + 6), r["name"], fill=(0, 0, 0))
        d.text((x0, y0 - 18), "blue=G1 both   red=G2 both", fill=(0, 0, 0))
        # 右图：Δ 与 CI
        rx = 700
        d.text((rx, 90), "Ours - B0 (G2 both), 95%CI", fill=(0, 0, 0))
        y = 120
        for name, (obs, lo, hi) in deltas.items():
            scale = 300.0
            cx = rx + 150
            d.line([(cx, y + 15), (cx, y + 15)], fill=(0, 0, 0))
            xlo = cx + lo * scale; xhi = cx + hi * scale; xo = cx + obs * scale
            xlo, xhi = min(xlo, xhi), max(xlo, xhi)
            d.line([(xlo, y + 15), (xhi, y + 15)], fill=(120, 120, 120), width=3)
            d.ellipse([xo - 3, y + 12, xo + 3, y + 18], fill=(200, 60, 60))
            d.text((rx, y), f"{name}: {obs:+.3f} [{lo:+.3f},{hi:+.3f}]", fill=(0, 0, 0))
            y += 46
        d.line([(rx + 150, 100), (rx + 150, y)], fill=(200, 200, 200))
        img.save(path)
        print("saved", path)
    except Exception as e:
        print("report 出图失败：", e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b0", nargs="+",
                    default=[r"D:\Pi\runs\multiobject_v2\formal\b0_s0",
                             r"D:\Pi\runs\multiobject_v2\formal\b0_s1"])
    ap.add_argument("--ours", nargs="+",
                    default=[r"D:\Pi\runs\multiobject_v2\formal\ours_s0",
                             r"D:\Pi\runs\multiobject_v2\formal\ours_s1"])
    ap.add_argument("--prep", type=str, default=r"D:\Pi\data\prepared")
    ap.add_argument("--prefix", type=str, default="mo2")
    ap.add_argument("--outdir", type=str, default=r"D:\Pi\runs\multiobject_v2\formal")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    labs = np.load(os.path.join(args.prep, f"{args.prefix}_test_heldout_labels.npy"))
    which = np.load(os.path.join(args.prep, f"{args.prefix}_test_heldout_which.npy"))

    evals_b0 = [load_eval(d) for d in args.b0]
    evals_o = [load_eval(d) for d in args.ours]

    def run_info(d, ev, arm, k):
        hits = g2_hits_from_eval(ev, labs)
        g2 = float(hits.mean())
        g1 = float(ev["summary"]["G1_both"])
        dec = decomposition(ev, labs, which)
        return {"name": f"{arm}_s{k}", "arm": arm, "seed": k,
                "G1_both": g1, "G2_both": g2,
                "G2_left": float(ev["summary"]["G2_left"]),
                "G2_right": float(ev["summary"]["G2_right"]),
                "decomp": dec, "hits": hits}

    runs_b0 = [run_info(d, ev, "B0", k) for k, (d, ev) in enumerate(zip(args.b0, evals_b0))]
    runs_o = [run_info(d, ev, "Ours", k) for k, (d, ev) in enumerate(zip(args.ours, evals_o))]
    all_runs = runs_b0 + runs_o

    # 臂均值/范围
    def arm_stats(runs):
        g2 = [r["G2_both"] for r in runs]; g1 = [r["G1_both"] for r in runs]
        return {"G1_mean": float(np.mean(g1)), "G1_range": [float(min(g1)), float(max(g1))],
                "G2_mean": float(np.mean(g2)), "G2_range": [float(min(g2)), float(max(g2))],
                "G2_per_seed": g2}

    arm_b0 = arm_stats(runs_b0); arm_o = arm_stats(runs_o)
    delta_mean = arm_o["G2_mean"] - arm_b0["G2_mean"]

    # 配对 bootstrap
    pair_names = []
    pair_delta = {}
    # 同训练种子配对（b0_s0 vs ours_s0, b0_s1 vs ours_s1）
    for k in range(min(len(runs_b0), len(runs_o))):
        obs, lo, hi, n = paired_boot(runs_b0[k]["hits"], runs_o[k]["hits"], args.bootstrap, args.seed)
        pair_name = f"same_seed{k}"
        pair_delta[pair_name] = (obs, lo, hi, n); pair_names.append(pair_name)
    # 全部 4 组配对
    for i, rb in enumerate(runs_b0):
        for j, ro in enumerate(runs_o):
            obs, lo, hi, n = paired_boot(rb["hits"], ro["hits"], args.bootstrap, args.seed + 1 + i * 10 + j)
            pair_name = f"b0_s{i}_vs_o_s{j}"
            pair_delta[pair_name] = (obs, lo, hi, n); pair_names.append(pair_name)
    # 跨种子 merged：把训练种子维取平均（单位仍是 (场景,生成种子)）
    Hb = np.mean([r["hits"] for r in runs_b0], axis=0)
    Ho = np.mean([r["hits"] for r in runs_o], axis=0)
    obs_m, lo_m, hi_m, n_m = paired_boot(Hb, Ho, args.bootstrap, args.seed + 999)
    merged = {"obs": obs_m, "lo": lo_m, "hi": hi_m, "n_units": n_m}

    # Welch t（n=2，仅供参考）
    tval, pval = welch_t([r["G2_both"] for r in runs_o], [r["G2_both"] for r in runs_b0])

    # 汇总打印
    print("\n================ 正式对照 v1：B0 vs Ours (mo2, cfg3.0 steps60) ================")
    print(f"{'run':<12}{'G1_both':>9}{'G2_both':>9}{'cnt_hue':>9}{'cnt_shape':>10}{'cnt_pair':>9}{'snap':>8}")
    for r in all_runs:
        dc = r["decomp"]
        print(f"{r['name']:<12}{r['G1_both']:>9.3f}{r['G2_both']:>9.3f}"
              f"{dc['hue_acc']:>9.3f}{dc['shape_acc']:>10.3f}{dc['paired_acc']:>9.3f}{dc['snap_rate']:>8.3f}")
    print("\n臂均值/范围（跨 2 训练种子）：")
    print(f"  B0   : G1={arm_b0['G1_mean']:.3f}  G2={arm_b0['G2_mean']:.3f} range{arm_b0['G2_range']} per_seed={np.round(arm_b0['G2_per_seed'],3).tolist()}")
    print(f"  Ours : G1={arm_o['G1_mean']:.3f}  G2={arm_o['G2_mean']:.3f} range{arm_o['G2_range']} per_seed={np.round(arm_o['G2_per_seed'],3).tolist()}")
    print(f"\n  Δ(Ours−B0) 臂均值 = {delta_mean:+.4f}")
    print("\n配对 bootstrap（按场景&生成种子对齐）：")
    for nm in pair_names:
        o, l, h, n = pair_delta[nm]
        print(f"  {nm:<16} Δ={o:+.4f} 95%CI[{l:+.4f},{h:+.4f}] n_units={n}")
    print(f"  {'merged(跨种子)':<16} Δ={obs_m:+.4f} 95%CI[{lo_m:+.4f},{hi_m:+.4f}] n_units={n_m}")
    print(f"\nWelch t (n=2, 仅参考) = {tval:.3f}  p≈{pval:.3f}")

    payload = {
        "meta": {"task": "Workstream D formal v1 (mo2 systematicity)", "cfg": 3.0, "steps": 60,
                 "b0_dirs": args.b0, "ours_dirs": args.ours,
                 "g1_gen_seeds": "5", "g2_gen_seeds": "10",
                 "metric": "G2 both = two-objects hue&shape both correct",
                 "note": "Welch t n=2 仅参考；配对 bootstrap 按 (scene, gen_seed) 槽位"},
        "runs": [{k: v for k, v in r.items() if k != "hits"} for r in all_runs],
        "arms": {"B0": arm_b0, "Ours": arm_o, "delta_mean_G2": delta_mean},
        "paired_bootstrap": {nm: {"obs": pair_delta[nm][0], "ci95": [pair_delta[nm][1], pair_delta[nm][2]],
                                  "n_units": pair_delta[nm][3]} for nm in pair_names},
        "merged_bootstrap": merged,
        "welch_t": {"t": tval, "p": pval, "n_per_arm": 2},
    }
    with open(os.path.join(args.outdir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("\nJSON ->", os.path.join(args.outdir, "summary.json"))

    # report.png
    rows = [{"name": r["name"], "G1_both": r["G1_both"], "G2_both": r["G2_both"]} for r in all_runs]
    deltas = {"merged": (obs_m, lo_m, hi_m)}
    for nm in ("same_seed0", "same_seed1"):
        if nm in pair_delta:
            o, l, h, _ = pair_delta[nm]
            deltas[nm] = (o, l, h)
    _bar_report(os.path.join(args.outdir, "report.png"), rows, deltas)


if __name__ == "__main__":
    main()
