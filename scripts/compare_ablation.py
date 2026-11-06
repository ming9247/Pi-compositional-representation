"""Workstream E 快速消融汇总：B0_s0 / ours_s0 / omit01 / omit02 / sep_keepshape。

读 5 份 eval.json（同 formal v1 协议：cfg3.0 steps60，G1 5 生成种子、G2 10 生成种子），重算每个
(场景,生成种子) 的 G2 both 命中，汇总 G1/G2 both + G2 counter 物体 hue/shape/paired/snap，
做**各消融臂 vs B0_s0 的配对 bootstrap**（按 (场景,生成种子) 对齐），报 95%CI。

产出 runs/multiobject_v2/ablation/summary.json + report.png。

用法::

    & $py scripts\\compare_ablation.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, r"D:\Pi")

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

from scripts.compare_mo2_formal import (  # noqa: E402
    decomposition, g2_hits_from_eval, load_eval, paired_boot,
)

DEFAULT_DIRS = {
    "B0_s0": r"D:\Pi\runs\multiobject_v2\formal\b0_s0",
    "ours_s0": r"D:\Pi\runs\multiobject_v2\formal\ours_s0",
    "omit01": r"D:\Pi\runs\multiobject_v2\ablation\omit01",
    "omit02": r"D:\Pi\runs\multiobject_v2\ablation\omit02",
    "sep_keepshape": r"D:\Pi\runs\multiobject_v2\ablation\sep_keepshape",
}
ORDER = ["B0_s0", "ours_s0", "omit01", "omit02", "sep_keepshape"]


def _bar_report(path, rows, deltas):
    """左：G1/G2 both 柱状（5 臂）；右：各消融 vs B0_s0 的 Δ 与 95%CI。"""
    try:
        from PIL import Image, ImageDraw
        W, H = 1180, 600
        img = Image.new("RGB", (W, H), (255, 255, 255))
        d = ImageDraw.Draw(img)
        d.text((20, 12), "Workstream E ablation (mo2): G1/G2 and Ours-arms vs B0_s0", fill=(0, 0, 0))
        x0, y0, plot_w, plot_h = 60, 100, 620, 400
        d.line([(x0, y0), (x0, y0 + plot_h), (x0 + plot_w, y0 + plot_h)], fill=(0, 0, 0))
        n = len(rows)
        gw = plot_w / max(n, 1)
        bw = gw * 0.32
        for i, r in enumerate(rows):
            cx = x0 + gw * (i + 0.5)
            for j, (val, col) in enumerate(((r["G1_both"], (90, 140, 230)), (r["G2_both"], (230, 120, 90)))):
                bx = cx - bw + j * bw
                bh = val * plot_h
                d.rectangle([bx, y0 + plot_h - bh, bx + bw * 0.9, y0 + plot_h], fill=col)
                d.text((bx, y0 + plot_h - bh - 12), f"{val:.2f}", fill=(0, 0, 0))
            d.text((cx - gw * 0.4, y0 + plot_h + 6), r["name"], fill=(0, 0, 0))
        d.text((x0, y0 - 18), "blue=G1 both   red=G2 both", fill=(0, 0, 0))
        # 右：Δ
        rx = 730
        d.text((rx, 100), "vs B0_s0 (G2 both), 95%CI", fill=(0, 0, 0))
        y = 135
        scale = 380.0
        cx = rx + 170
        d.line([(cx, 120), (cx, y + 46 * len(deltas))], fill=(200, 200, 200))
        for name, (obs, lo, hi) in deltas.items():
            xlo, xhi = sorted([cx + lo * scale, cx + hi * scale])
            d.line([(xlo, y + 15), (xhi, y + 15)], fill=(120, 120, 120), width=3)
            d.ellipse([cx + obs * scale - 4, y + 11, cx + obs * scale + 4, y + 19], fill=(200, 60, 60))
            d.text((rx, y), f"{name}: {obs:+.3f} [{lo:+.3f},{hi:+.3f}]", fill=(0, 0, 0))
            y += 46
        img.save(path)
        print("saved", path)
    except Exception as e:
        print("report 出图失败：", e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir-b0", type=str, default=DEFAULT_DIRS["B0_s0"])
    ap.add_argument("--dir-ours", type=str, default=DEFAULT_DIRS["ours_s0"])
    ap.add_argument("--dir-omit01", type=str, default=DEFAULT_DIRS["omit01"])
    ap.add_argument("--dir-omit02", type=str, default=DEFAULT_DIRS["omit02"])
    ap.add_argument("--dir-sep", type=str, default=DEFAULT_DIRS["sep_keepshape"])
    ap.add_argument("--prep", type=str, default=r"D:\Pi\data\prepared")
    ap.add_argument("--prefix", type=str, default="mo2")
    ap.add_argument("--outdir", type=str, default=r"D:\Pi\runs\multiobject_v2\ablation")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    dirs = {"B0_s0": args.dir_b0, "ours_s0": args.dir_ours,
            "omit01": args.dir_omit01, "omit02": args.dir_omit02, "sep_keepshape": args.dir_sep}

    labs = np.load(os.path.join(args.prep, f"{args.prefix}_test_heldout_labels.npy"))
    which = np.load(os.path.join(args.prep, f"{args.prefix}_test_heldout_which.npy"))

    runs = {}
    for name in ORDER:
        ev = load_eval(dirs[name])
        hits = g2_hits_from_eval(ev, labs)
        dec = decomposition(ev, labs, which)
        runs[name] = {"name": name,
                      "G1_both": float(ev["summary"]["G1_both"]),
                      "G2_both": float(hits.mean()),
                      "G2_left": float(ev["summary"]["G2_left"]),
                      "G2_right": float(ev["summary"]["G2_right"]),
                      "decomp": dec, "hits": hits}

    print("\n============ 快速消融汇总（mo2, seed0, cfg3.0 steps60）============")
    print(f"{'arm':<15}{'G1':>7}{'G2':>8}{'cnt_hue':>9}{'cnt_shape':>10}{'cnt_pair':>9}{'snap':>7}{'partner':>9}")
    for name in ORDER:
        r = runs[name]; dc = r["decomp"]
        print(f"{name:<15}{r['G1_both']:>7.3f}{r['G2_both']:>8.3f}{dc['hue_acc']:>9.3f}"
              f"{dc['shape_acc']:>10.3f}{dc['paired_acc']:>9.3f}{dc['snap_rate']:>7.3f}{dc['partner_paired_acc']:>9.3f}")

    # 各消融 vs B0_s0 配对 bootstrap
    base = runs["B0_s0"]["hits"]
    deltas = {}
    print("\n配对 bootstrap（vs B0_s0，按场景&生成种子对齐）：")
    for name in ["ours_s0", "omit01", "omit02", "sep_keepshape"]:
        obs, lo, hi, n = paired_boot(base, runs[name]["hits"], args.bootstrap, args.seed)
        deltas[name] = (obs, lo, hi)
        print(f"  {name:<14} Δ(G2)={obs:+.4f}  95%CI[{lo:+.4f},{hi:+.4f}]  n_units={n}")

    payload = {
        "meta": {"task": "Workstream E quick ablation (mo2, seed0)",
                 "cfg": 3.0, "steps": 60, "g1_gen_seeds": "0-4(5)", "g2_gen_seeds": "0-9(10)",
                 "note": "单训练种子 seed0；配对 bootstrap 按 (scene, gen_seed) 对齐；baseline=B0_s0"},
        "runs": [{k: v for k, v in runs[n].items() if k != "hits"} for n in ORDER],
        "vs_B0_s0": {name: {"obs": deltas[name][0], "ci95": [deltas[name][1], deltas[name][2]]}
                     for name in deltas},
    }
    with open(os.path.join(args.outdir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("\nJSON ->", os.path.join(args.outdir, "summary.json"))

    _bar_report(os.path.join(args.outdir, "report.png"),
                [{"name": n, "G1_both": runs[n]["G1_both"], "G2_both": runs[n]["G2_both"]} for n in ORDER],
                deltas)


if __name__ == "__main__":
    main()
