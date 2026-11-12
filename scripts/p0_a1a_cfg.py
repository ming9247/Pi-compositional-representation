"""P0 · A1a：各臂 cfg 扫描（零训练，约 20 min，**仅作机制诊断**）。

目的（docs/24 §2.4）
--------------------
对 7 个已训臂做 cfg ∈ {1,3,5,7} × steps60、**完整联合 prompt** 的 G1/G2 评估
（G1 5 生成种子、G2 10 生成种子）。仅作机制诊断。

判据（冻结）
------------
若某 partial 臂在**任一 cfg** 下 G2 ≥ 同 cfg 的 B0，则 docs/18、19 的 S4 需收窄为
“仅完整联合 prompt、cfg=3 下成立”。
**硬约束**：不得用“把 cfg 调高”提升 G2；cfg≥5 结果一律标注“越界，不可作为改进证据”
（docs/17 §4.1：cfg5 时 B0 的 G2=0.633 越出 10–50% 窗口）。

产出：runs/p0/a1a_cfg/{arm}/eval.json + runs/p0/a1a_cfg/summary.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\Pi")
from pi.data.multiobject import SceneJudge  # noqa: E402
from pi.data.multiobject_v2 import canonical_pairs  # noqa: E402
from pi.utils.common import device, set_seed  # noqa: E402

ARMS = [
    ("B0_s0", r"D:\Pi\runs\gen_mo2_b0\gen.pt", "B0"),
    ("B0_s1", r"D:\Pi\runs\gen_mo2_b0_s1\gen.pt", "B0"),
    ("Ours_s0", r"D:\Pi\runs\gen_mo2_ours_s0\gen.pt", "partial"),
    ("Ours_s1", r"D:\Pi\runs\gen_mo2_ours_s1\gen.pt", "partial"),
    ("omit01", r"D:\Pi\runs\gen_mo2_omit01\gen.pt", "partial"),
    ("omit02", r"D:\Pi\runs\gen_mo2_omit02\gen.pt", "partial"),
    ("sep_keepshape", r"D:\Pi\runs\gen_mo2_sep_keepshape\gen.pt", "partial"),
]


def counter_decomp(preds, labels, which, shapes_per_hue=2):
    can_shapes = {}
    for h, s in canonical_pairs(shapes_per_hue):
        can_shapes.setdefault(h, set()).add(s)
    cat = {"both_ok": 0, "hue_ok_shape_bad": 0, "shape_ok_hue_bad": 0, "both_bad": 0}
    snap = 0; n = 0; hue_ok = shape_ok = both = 0
    for i in range(len(labels)):
        lab = labels[i]; w = int(which[i])
        if w == 0:
            th, ts = int(lab[0]), int(lab[1])
            ph, ps = preds["left_hue"][i], preds["left_shape"][i]
        else:
            th, ts = int(lab[2]), int(lab[3])
            ph, ps = preds["right_hue"][i], preds["right_shape"][i]
        ho = bool(ph == th); so = bool(ps == ts)
        hue_ok += int(ho); shape_ok += int(so); both += int(ho and so)
        if ho and so:
            cat["both_ok"] += 1
        elif ho and not so:
            cat["hue_ok_shape_bad"] += 1
            if int(ps) in can_shapes.get(th, set()):
                snap += 1
        elif (not ho) and so:
            cat["shape_ok_hue_bad"] += 1
        else:
            cat["both_bad"] += 1
        n += 1

    def frac(a, b):
        return float(a / b) if b else float("nan")
    return {"n": n, "hue_acc": frac(hue_ok, n), "shape_acc": frac(shape_ok, n),
            "paired_acc": frac(both, n), "cat_both_ok": frac(cat["both_ok"], n),
            "cat_hue_ok_shape_bad": frac(cat["hue_ok_shape_bad"], n),
            "cat_shape_ok_hue_bad": frac(cat["shape_ok_hue_bad"], n),
            "cat_both_bad": frac(cat["both_bad"], n),
            "snap_to_canonical_shape_rate": frac(snap, cat["hue_ok_shape_bad"])
            if cat["hue_ok_shape_bad"] else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", type=str, default=r"D:\Pi\runs\tokenizer_mo2\tokenizer.pt")
    ap.add_argument("--prep", type=str, default=r"D:\Pi\data\prepared")
    ap.add_argument("--prefix", type=str, default="mo2")
    ap.add_argument("--outdir", type=str, default=r"D:\Pi\runs\p0\a1a_cfg")
    ap.add_argument("--cfgs", nargs="+", type=float, default=[1.0, 3.0, 5.0, 7.0])
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--seeds_g1", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--seeds_g2", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    args = ap.parse_args()

    set_seed(0)
    dev = device()
    os.makedirs(args.outdir, exist_ok=True)
    from scripts.sample import load_models
    from scripts.eval_multiobject import gen_all

    prep = args.prep; p = args.prefix
    seen_lab = np.load(os.path.join(prep, f"{p}_test_seen_labels.npy"))
    ho_lab = np.load(os.path.join(prep, f"{p}_test_heldout_labels.npy"))
    which = np.load(os.path.join(prep, f"{p}_test_heldout_which.npy"))
    seen_imgs = np.load(os.path.join(prep, f"{p}_test_seen_imgs.npy"))
    ho_imgs = np.load(os.path.join(prep, f"{p}_test_heldout_imgs.npy"))
    judge = SceneJudge(64)
    cal = judge.score(np.concatenate([seen_imgs, ho_imgs], 0),
                      np.concatenate([seen_lab, ho_lab], 0))
    print(f"[judge 校准] both={cal['both_acc']:.4f}")

    summary = {"arms": {}, "cfgs": list(args.cfgs), "steps": args.steps,
               "seeds_g1": args.seeds_g1, "seeds_g2": args.seeds_g2,
               "judge_calibration_both": float(cal["both_acc"]), "rows": []}

    for arm_name, ckpt, kind in ARMS:
        arm_out = os.path.join(args.outdir, arm_name)
        os.makedirs(arm_out, exist_ok=True)
        print(f"\n===== {arm_name} ({kind}) {ckpt} =====")
        tok, model, vocab, mu_s, sd_s, dcfg = load_models(ckpt, args.tokenizer, dev)
        per_cfg = {}
        for cfg in args.cfgs:
            g1 = gen_all(tok, model, vocab, mu_s, sd_s, dev, seen_lab, args.seeds_g1, args.steps, cfg)
            g2 = gen_all(tok, model, vocab, mu_s, sd_s, dev, ho_lab, args.seeds_g2, args.steps, cfg)
            b1 = np.stack([judge.score(g1[s], seen_lab)["both_ok"] for s in range(g1.shape[0])])
            sc2 = [judge.score(g2[s], ho_lab) for s in range(g2.shape[0])]
            b2 = np.stack([s["both_ok"] for s in sc2])
            g1_acc = float(b1.mean()); g2_acc = float(b2.mean())
            # 用 seed0 的 preds 做 counter 分解（口径同 eval_multiobject_v2：逐 seed 汇总）
            # 汇总所有 seed 的 counter 分解
            agg = {"both_ok": 0, "hue_ok_shape_bad": 0, "shape_ok_hue_bad": 0, "both_bad": 0}
            snap = 0; n_cnt = 0; hue_ok = shape_ok = both = 0
            can_shapes = {}
            for h, s in canonical_pairs(2):
                can_shapes.setdefault(h, set()).add(s)
            for s in range(g2.shape[0]):
                pr = sc2[s]["preds"]
                for i in range(len(ho_lab)):
                    lab = ho_lab[i]; w = int(which[i])
                    if w == 0:
                        th, ts = int(lab[0]), int(lab[1]); ph, ps = pr["left_hue"][i], pr["left_shape"][i]
                    else:
                        th, ts = int(lab[2]), int(lab[3]); ph, ps = pr["right_hue"][i], pr["right_shape"][i]
                    ho_ok = bool(ph == th); so = bool(ps == ts)
                    hue_ok += int(ho_ok); shape_ok += int(so); both += int(ho_ok and so)
                    if ho_ok and so:
                        agg["both_ok"] += 1
                    elif ho_ok and not so:
                        agg["hue_ok_shape_bad"] += 1
                        if int(ps) in can_shapes.get(th, set()):
                            snap += 1
                    elif (not ho_ok) and so:
                        agg["shape_ok_hue_bad"] += 1
                    else:
                        agg["both_bad"] += 1
                    n_cnt += 1

            def frac(a, b):
                return float(a / b) if b else float("nan")
            decomp = {"n": n_cnt, "hue_acc": frac(hue_ok, n_cnt), "shape_acc": frac(shape_ok, n_cnt),
                      "paired_acc": frac(both, n_cnt),
                      "snap_to_canonical_shape_rate": frac(snap, agg["hue_ok_shape_bad"])
                      if agg["hue_ok_shape_bad"] else 0.0}
            row = {"arm": arm_name, "kind": kind, "cfg": cfg, "steps": args.steps,
                   "G1_both": g1_acc, "G2_both": g2_acc, "G2_decomp": decomp,
                   "cfg_out_of_bounds": bool(cfg >= 5.0)}
            per_cfg[str(cfg)] = row
            summary["rows"].append(row)
            tag = " (cfg>=5 越界)" if cfg >= 5.0 else ""
            print(f"  cfg={cfg:>3} G1={g1_acc:.3f} G2={g2_acc:.3f} "
                  f"(cnt shape={decomp['shape_acc']:.3f} snap={decomp['snap_to_canonical_shape_rate']:.2f}){tag}")
        with open(os.path.join(arm_out, "eval.json"), "w", encoding="utf-8") as f:
            json.dump({"arm": arm_name, "kind": kind, "ckpt": ckpt, "tokenizer": args.tokenizer,
                       "cfgs": args.cfgs, "steps": args.steps,
                       "seeds_g1": args.seeds_g1, "seeds_g2": args.seeds_g2,
                       "per_cfg": per_cfg}, f, ensure_ascii=False, indent=2)
        summary["arms"][arm_name] = {"kind": kind, "ckpt": ckpt, "per_cfg": per_cfg}
        del tok, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    with open(os.path.join(args.outdir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\nJSON ->", os.path.join(args.outdir, "summary.json"))


if __name__ == "__main__":
    main()
