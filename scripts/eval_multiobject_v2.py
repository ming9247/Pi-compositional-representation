"""交互型任务 v2（色×形相关）的 G1/G2 评估 + G2 hue/shape 分解。

口径
----
· both = 两物体 (hue,shape) 同时正确（G1/G2 主指标）。
· G1 = test_seen（两物体都 canonical）。
· G2 = test_heldout（恰好一个物体用 counter 配对）。除 both/left/right 外，额外对**counter 物体**
  分解：色对且形对 / 色对形错 / 形对色错 / 都不对；并统计“形错时预测形状是否落在该色的 canonical
  形状里”（= 色对但被掰回见过的形状 → 真组合失败，而非压根画不出）。

判级 SceneJudge（同渲染器候选参考，真值校准≈1.0）。

用法::

    & $py scripts\\eval_multiobject_v2.py --seeds 0 1 2 3 4 --steps 60 --cfg 3.0
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\Pi")
from pi.data.multiobject import SceneJudge, render_text_mo  # noqa: E402
from pi.data.multiobject_v2 import canonical_pairs  # noqa: E402
from scripts.eval_multiobject import gen_all, paired_bootstrap  # noqa: E402


def _load(prep, name):
    return np.load(os.path.join(prep, name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=r"D:\Pi\runs\gen_mo2_b0\gen.pt")
    ap.add_argument("--tokenizer", type=str, default=r"D:\Pi\runs\tokenizer_mo2\tokenizer.pt")
    ap.add_argument("--prep", type=str, default=r"D:\Pi\data\prepared")
    ap.add_argument("--prefix", type=str, default="mo2")
    ap.add_argument("--outdir", type=str, default=r"D:\Pi\runs\multiobject_v2\eval")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--seeds_g1", nargs="+", type=int, default=None,
                    help="G1 生成种子（默认用 --seeds）")
    ap.add_argument("--seeds_g2", nargs="+", type=int, default=None,
                    help="G2 生成种子（默认用 --seeds）")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--cfg", type=float, default=3.0)
    ap.add_argument("--shapes-per-hue", type=int, default=2,
                    help="与 make_multiobject_v2_split 一致：2=原设定；3=更大canonical集（用于 snap 分析）")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from pi.utils.common import device, set_seed
    from scripts.sample import load_models

    set_seed(args.seed)
    dev = device()
    print(f"device = {dev}")
    os.makedirs(args.outdir, exist_ok=True)

    tok, model, vocab, mu_s, sd_s, dcfg = load_models(args.ckpt, args.tokenizer, dev)

    p = args.prefix
    seen_imgs = _load(args.prep, f"{p}_test_seen_imgs.npy")
    seen_lab = _load(args.prep, f"{p}_test_seen_labels.npy")
    ho_imgs = _load(args.prep, f"{p}_test_heldout_imgs.npy")
    ho_lab = _load(args.prep, f"{p}_test_heldout_labels.npy")
    which = _load(args.prep, f"{p}_test_heldout_which.npy")   # 0=左是counter, 1=右是counter
    seeds_g1 = args.seeds_g1 if args.seeds_g1 else args.seeds
    seeds_g2 = args.seeds_g2 if args.seeds_g2 else args.seeds
    print(f"G1(已见) {len(seen_lab)}  G2(留出) {len(ho_lab)}  seeds_g1={seeds_g1}  seeds_g2={seeds_g2}")

    # judge 校准
    judge = SceneJudge(res=64)
    cal = judge.score(np.concatenate([seen_imgs, ho_imgs]), np.concatenate([seen_lab, ho_lab]))
    print(f"[judge 校准] both={cal['both_acc']:.4f} left={cal['left_acc']:.4f} "
          f"right={cal['right_acc']:.4f}")
    calibrated_ok = bool(cal["both_acc"] >= 0.99)

    print("生成 G1 ...")
    g1 = gen_all(tok, model, vocab, mu_s, sd_s, dev, seen_lab, seeds_g1, args.steps, args.cfg)
    print("生成 G2 ...")
    g2 = gen_all(tok, model, vocab, mu_s, sd_s, dev, ho_lab, seeds_g2, args.steps, args.cfg)

    def eval_basic(imgs_by_seed, labels, seeds):
        S, n = imgs_by_seed.shape[:2]
        both = np.zeros((S, n), bool); left = np.zeros((S, n), bool); right = np.zeros((S, n), bool)
        per_seed = []
        for s in range(S):
            sc = judge.score(imgs_by_seed[s], labels)
            both[s] = sc["both_ok"]; left[s] = sc["left_ok"]; right[s] = sc["right_ok"]
            sc["seed"] = int(seeds[s])
            per_seed.append(sc)
        return both, left, right, per_seed

    b1, l1, r1, ps1 = eval_basic(g1, seen_lab, seeds_g1)
    b2, l2, r2, ps2 = eval_basic(g2, ho_lab, seeds_g2)

    g1_acc = float(b1.mean()); g2_acc = float(b2.mean())
    obs, lo, hi = paired_bootstrap(b1.reshape(-1), b2.reshape(-1), B=args.bootstrap, seed=args.seed)

    # ---- G2 逐物体 + counter 物体分解 ----
    can_shapes = {}
    for h, s in canonical_pairs(args.shapes_per_hue):
        can_shapes.setdefault(h, set()).add(s)

    # 聚合容器
    cnt_hue_ok = cnt_shape_ok = cnt_both = 0
    partner_hue_ok = partner_shape_ok = partner_both = 0
    cat = {"both_ok": 0, "hue_ok_shape_bad": 0, "shape_ok_hue_bad": 0, "both_bad": 0}
    snap = 0          # 形错且预测形状 ∈ 该色 canonical 形状
    n_cnt = 0
    n_partner = 0
    for sc in ps2:
        pr = sc["preds"]
        for i in range(len(ho_lab)):
            lab = ho_lab[i]
            w = int(which[i])
            # counter 物体
            if w == 0:
                th, ts = int(lab[0]), int(lab[1]); ph, ps = pr["left_hue"][i], pr["left_shape"][i]
                # partner = right
                oth, ots = int(lab[2]), int(lab[3]); poh, pos = pr["right_hue"][i], pr["right_shape"][i]
            else:
                th, ts = int(lab[2]), int(lab[3]); ph, ps = pr["right_hue"][i], pr["right_shape"][i]
                oth, ots = int(lab[0]), int(lab[1]); poh, pos = pr["left_hue"][i], pr["left_shape"][i]
            hue_ok = bool(ph == th); shape_ok = bool(ps == ts)
            cnt_hue_ok += int(hue_ok); cnt_shape_ok += int(shape_ok)
            cnt_both += int(hue_ok and shape_ok)
            if hue_ok and shape_ok:
                cat["both_ok"] += 1
            elif hue_ok and not shape_ok:
                cat["hue_ok_shape_bad"] += 1
                if int(ps) in can_shapes.get(th, set()):
                    snap += 1
            elif (not hue_ok) and shape_ok:
                cat["shape_ok_hue_bad"] += 1
            else:
                cat["both_bad"] += 1
            n_cnt += 1
            # partner 物体
            phue_ok = bool(poh == oth); pshape_ok = bool(pos == ots)
            partner_hue_ok += int(phue_ok); partner_shape_ok += int(pshape_ok)
            partner_both += int(phue_ok and pshape_ok)
            n_partner += 1

    def frac(a, b): return float(a / b) if b else float("nan")
    g2_decomp = {
        "counter_object": {
            "n": n_cnt,
            "hue_acc": frac(cnt_hue_ok, n_cnt),
            "shape_acc": frac(cnt_shape_ok, n_cnt),
            "paired_acc": frac(cnt_both, n_cnt),
            "cat_both_ok": frac(cat["both_ok"], n_cnt),
            "cat_hue_ok_shape_bad": frac(cat["hue_ok_shape_bad"], n_cnt),
            "cat_shape_ok_hue_bad": frac(cat["shape_ok_hue_bad"], n_cnt),
            "cat_both_bad": frac(cat["both_bad"], n_cnt),
            "snap_to_canonical_shape_rate": frac(snap, cat["hue_ok_shape_bad"]) if cat["hue_ok_shape_bad"] else 0.0,
        },
        "partner_object": {
            "n": n_partner,
            "hue_acc": frac(partner_hue_ok, n_partner),
            "shape_acc": frac(partner_shape_ok, n_partner),
            "paired_acc": frac(partner_both, n_partner),
        },
    }

    g1_ok = g1_acc > 0.90
    g2_ok = (0.10 <= g2_acc <= 0.50)

    print("\n" + "=" * 72)
    print("【双门槛 + G2 分解】")
    print(f"  G1 已见 both={g1_acc:.3f} left={float(l1.mean()):.3f} right={float(r1.mean()):.3f} "
          f"=> {'PASS' if g1_ok else 'FAIL'}")
    print(f"  G2 留出 both={g2_acc:.3f} left={float(l2.mean()):.3f} right={float(r2.mean()):.3f} "
          f"=> {'PASS(in 10-50%)' if g2_ok else 'FAIL'}")
    cd = g2_decomp["counter_object"]
    print(f"  G2 counter 物体: hue_acc={cd['hue_acc']:.3f} shape_acc={cd['shape_acc']:.3f} "
          f"paired_acc={cd['paired_acc']:.3f}")
    print(f"     分解: 都对={cd['cat_both_ok']:.3f} 色对形错={cd['cat_hue_ok_shape_bad']:.3f} "
          f"(其中掰回canonical形状={cd['snap_to_canonical_shape_rate']:.3f}) "
          f"形对色错={cd['cat_shape_ok_hue_bad']:.3f} 都错={cd['cat_both_bad']:.3f}")
    pd = g2_decomp["partner_object"]
    print(f"  G2 partner 物体: hue_acc={pd['hue_acc']:.3f} shape_acc={pd['shape_acc']:.3f} "
          f"paired_acc={pd['paired_acc']:.3f}")
    print(f"  净差 G1-G2={obs:.4f} 95%CI[{lo:.4f},{hi:.4f}]")
    print("=" * 72)

    # ---- 网格图 ----
    grid_path = None
    try:
        from PIL import Image, ImageDraw
        rows = []
        for i in range(min(8, len(ho_lab))):
            im = (np.clip(g2[0, i], 0, 1) * 255).astype(np.uint8)
            lab = ho_lab[i]; pr = ps2[0]["preds"]; w = int(which[i])
            tag = "L-counter" if w == 0 else "R-counter"
            txt = render_text_mo(lab, 0.0, None)
            rows.append((f"G2[{i}] {tag} true L({lab[0]},{lab[1]})R({lab[2]},{lab[3]}) "
                         f"pred L({pr['left_hue'][i]},{pr['left_shape'][i]})"
                         f"R({pr['right_hue'][i]},{pr['right_shape'][i]}) | {txt}", im))
        for i in range(min(4, len(seen_lab))):
            im = (np.clip(g1[0, i], 0, 1) * 255).astype(np.uint8)
            lab = seen_lab[i]; pr = ps1[0]["preds"]
            txt = render_text_mo(lab, 0.0, None)
            rows.append((f"G1[{i}] true L({lab[0]},{lab[1]})R({lab[2]},{lab[3]}) "
                         f"pred L({pr['left_hue'][i]},{pr['left_shape'][i]})"
                         f"R({pr['right_hue'][i]},{pr['right_shape'][i]}) | {txt}", im))
        cell, pad, text_w = 96, 6, 520
        canvas = Image.new("RGB", (cell + pad + text_w, max(len(rows) * (cell + pad), 10)), (255, 255, 255))
        dr = ImageDraw.Draw(canvas)
        for r, (lbl, im) in enumerate(rows):
            y = r * (cell + pad)
            canvas.paste(Image.fromarray(im).resize((cell, cell), Image.NEAREST), (0, y))
            dr.text((cell + pad + 2, y + cell // 2 - 5), lbl, fill=(0, 0, 0))
        grid_path = os.path.join(args.outdir, "eval_grid.png")
        canvas.save(grid_path)
        print("saved", grid_path)
    except Exception as e:
        print("grid 出图失败：", e)

    payload = {
        "meta": {"ckpt": args.ckpt, "tokenizer": args.tokenizer, "steps": args.steps,
                 "cfg_scale": args.cfg, "seeds": args.seeds,
                 "seeds_g1": seeds_g1, "seeds_g2": seeds_g2, "prefix": p,
                 "metric": "both_objects_correct; G2 附加 counter 物体 hue/shape 分解"},
        "calibration": {"both_acc": cal["both_acc"], "left_acc": cal["left_acc"],
                        "right_acc": cal["right_acc"], "calibrated_ok": calibrated_ok},
        "gates": {"G1_seen_gt_09": {"acc": g1_acc, "pass": bool(g1_ok), "threshold": 0.90},
                  "G2_heldout_in_10_50": {"acc": g2_acc, "pass": bool(g2_ok), "range": [0.10, 0.50]}},
        "summary": {"G1_both": g1_acc, "G1_left": float(l1.mean()), "G1_right": float(r1.mean()),
                    "G2_both": g2_acc, "G2_left": float(l2.mean()), "G2_right": float(r2.mean()),
                    "diff_G1_minus_G2": obs, "ci95": [lo, hi], "bootstrap_B": args.bootstrap},
        "g2_decomposition": g2_decomp,
        "per_seed": {"seen": [
            {"seed": int(ps1[s]["seed"]),
             "preds": {k: np.asarray(v).tolist() for k, v in ps1[s]["preds"].items()},
             "both_acc": ps1[s]["both_acc"]} for s in range(len(ps1))],
            "heldout": [
            {"seed": int(ps2[s]["seed"]),
             "preds": {k: np.asarray(v).tolist() for k, v in ps2[s]["preds"].items()},
             "both_acc": ps2[s]["both_acc"]} for s in range(len(ps2))]},
    }
    jpath = os.path.join(args.outdir, "eval.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("JSON ->", jpath)


if __name__ == "__main__":
    main()
