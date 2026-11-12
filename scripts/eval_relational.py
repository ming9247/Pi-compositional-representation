"""关系/比较（relative size）任务的 G1/G2 评估 + G2 BIG 槽分解。

口径
----
· 每物体命中 = (hue, shape, size) **三者都对**；both = 左右两物体同时正确（G1/G2 主指标）。
· G1 = test_seen（BIG 颜色 ∈ canonical，与训练同分布）。
· G2 = test_heldout（BIG 颜色 ∈ heldout，即"从没当过 bigger"的颜色）。
  G2 额外对 **BIG 槽**（用 heldout 颜色的那个大物体）分解：
  hue/shape/size 各自准确率；"色不对且被掰回 canonical big 色"比例；"尺寸掰错(判成 SMALL)"比例。

判级 SizeAwareJudge（80 类候选 (hue,shape,size)，真值校准≈1.0）。

用法::

    & $py scripts\\eval_relational.py --ckpt D:\\Pi\\runs\\gen_rel_b0\\gen.pt `
        --tokenizer D:\\Pi\\runs\\tokenizer_rel\\tokenizer.pt --seeds_g1 0 1 2 3 4 `
        --seeds_g2 0 1 2 3 4 5 6 7 8 9 --steps 60 --cfg 3.0
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\Pi")
from pi.data.relational import (  # noqa: E402
    REL_BIG_SIZE, SizeAwareJudge, render_text_rel,
)
from scripts.eval_multiobject import paired_bootstrap  # noqa: E402


def gen_all(tok, model, vocab, mu_s, sd_s, dev, labels, seeds, steps, cfg):
    """labels: (n,7) → 采样 (S,n,64,64,3)。文本用 render_text_rel。"""
    from scripts.sample import sample, decode
    texts = [render_text_rel(lab, 0.0, None) for lab in labels]
    out = []
    with torch.no_grad():
        for s in seeds:
            z = sample(model, vocab, texts, mu_s, sd_s, dev, steps=steps,
                       cfg_scale=cfg, seed=int(s))
            imgs = decode(tok, z, 64).permute(0, 2, 3, 1).float().cpu().numpy()
            out.append(imgs)
    return np.stack(out, axis=0)      # (S, n, 64,64,3)


def _load(prep, name):
    return np.load(os.path.join(prep, name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=r"D:\Pi\runs\gen_rel_b0\gen.pt")
    ap.add_argument("--tokenizer", type=str, default=r"D:\Pi\runs\tokenizer_rel\tokenizer.pt")
    ap.add_argument("--prep", type=str, default=r"D:\Pi\data\prepared")
    ap.add_argument("--prefix", type=str, default="rel")
    ap.add_argument("--outdir", type=str, default=r"D:\Pi\runs\relational\eval")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--seeds_g1", nargs="+", type=int, default=None)
    ap.add_argument("--seeds_g2", nargs="+", type=int, default=None)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--cfg", type=float, default=3.0)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--manifest", type=str, default=None,
                    help="split manifest（用于读取 systematic / big_canonical_colors / 配对）；"
                         "默认按 prefix 自动定位（rel→runs/relational，rel2→runs/relational2）")
    args = ap.parse_args()
    if args.manifest is None:
        _m = {"rel": r"D:\Pi\runs\relational\manifest.json",
              "rel2": r"D:\Pi\runs\relational2\manifest.json"}
        args.manifest = _m.get(args.prefix)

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
    seeds_g1 = args.seeds_g1 if args.seeds_g1 else args.seeds
    seeds_g2 = args.seeds_g2 if args.seeds_g2 else args.seeds
    print(f"G1(已见) {len(seen_lab)}  G2(留出) {len(ho_lab)}  "
          f"seeds_g1={seeds_g1}  seeds_g2={seeds_g2}")

    # ---- judge 校准 ----
    judge = SizeAwareJudge(res=64)
    cal = judge.score(np.concatenate([seen_imgs, ho_imgs]),
                      np.concatenate([seen_lab, ho_lab]))
    print(f"[judge 校准] both={cal['both_acc']:.4f} left={cal['left_acc']:.4f} "
          f"right={cal['right_acc']:.4f}  "
          f"size L/R={cal['left_size_acc']:.4f}/{cal['right_size_acc']:.4f}")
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

    # ---- G2 BIG 槽分解（BIG 槽 = 大物体；口径随 systematic 模式变化） ----
    systematic = "big_color"
    big_can = set(int(c) for c in range(7))       # big_color 默认 canonical 0..6
    big_held = None
    canon_shapes_by_hue = None
    if args.manifest and os.path.exists(args.manifest):
        try:
            with open(args.manifest, "r", encoding="utf-8") as f:
                man = json.load(f)
            systematic = man.get("systematic", "big_color")
            if man.get("big_canonical_colors"):
                big_can = set(int(c) for c in man["big_canonical_colors"])
            if man.get("big_heldout_colors"):
                big_held = set(int(c) for c in man["big_heldout_colors"])
            if man.get("big_canonical_pairs"):
                canon_shapes_by_hue = {}
                for pr0 in man["big_canonical_pairs"]:
                    canon_shapes_by_hue.setdefault(int(pr0["hue"]), set()).add(int(pr0["shape"]))
        except Exception as e:
            print("读取 manifest 失败（回退到从 G1 推断 canonical）：", e)
    if big_held is None and systematic == "big_color":
        # 回退：从 G1 的 BIG 颜色集合即 canonical
        can_from_seen = set()
        for r in seen_lab:
            can_from_seen.add(int(r[0]) if int(r[6]) == 0 else int(r[2]))
        if can_from_seen:
            big_can = can_from_seen

    def frac(a, b):
        return float(a / b) if b else float("nan")

    cnt = {"n": 0, "hue": 0, "shape": 0, "size": 0, "all": 0,
           "hue_wrong": 0, "hue_wrong_to_canonical": 0, "size_wrong": 0,
           "shape_wrong": 0, "shape_wrong_to_canonical": 0}
    small = {"n": 0, "hue": 0, "shape": 0, "size": 0, "all": 0}
    for sc in ps2:
        pr = sc["preds"]
        for i in range(len(ho_lab)):
            r = ho_lab[i]
            bs = int(r[6])
            if bs == 0:      # 左 BIG
                th, ts, tz = int(r[0]), int(r[1]), int(r[4])
                ph, ps_, pz = int(pr["left_hue"][i]), int(pr["left_shape"][i]), int(pr["left_size"][i])
                oth, ots, otz = int(r[2]), int(r[3]), int(r[5])
                poh, pos, poz = int(pr["right_hue"][i]), int(pr["right_shape"][i]), int(pr["right_size"][i])
            else:            # 右 BIG
                th, ts, tz = int(r[2]), int(r[3]), int(r[5])
                ph, ps_, pz = int(pr["right_hue"][i]), int(pr["right_shape"][i]), int(pr["right_size"][i])
                oth, ots, otz = int(r[0]), int(r[1]), int(r[4])
                poh, pos, poz = int(pr["left_hue"][i]), int(pr["left_shape"][i]), int(pr["left_size"][i])
            hue_ok = ph == th; shape_ok = ps_ == ts; size_ok = pz == tz
            cnt["n"] += 1
            cnt["hue"] += int(hue_ok); cnt["shape"] += int(shape_ok); cnt["size"] += int(size_ok)
            cnt["all"] += int(hue_ok and shape_ok and size_ok)
            if not hue_ok:
                cnt["hue_wrong"] += 1
                if ph in big_can:
                    cnt["hue_wrong_to_canonical"] += 1
            if not shape_ok:
                cnt["shape_wrong"] += 1
                if (canon_shapes_by_hue is not None
                        and ps_ in canon_shapes_by_hue.get(th, set())):
                    cnt["shape_wrong_to_canonical"] += 1
            if not size_ok:
                cnt["size_wrong"] += 1
            # small slot
            shue_ok = poh == oth; sshape_ok = pos == ots; ssize_ok = poz == otz
            small["n"] += 1
            small["hue"] += int(shue_ok); small["shape"] += int(sshape_ok); small["size"] += int(ssize_ok)
            small["all"] += int(shue_ok and sshape_ok and ssize_ok)

    g2_decomp = {
        "big_slot": {
            "n": cnt["n"],
            "systematic": systematic,
            "hue_acc": frac(cnt["hue"], cnt["n"]),
            "shape_acc": frac(cnt["shape"], cnt["n"]),
            "size_acc": frac(cnt["size"], cnt["n"]),
            "all_acc": frac(cnt["all"], cnt["n"]),
            "color_wrong_rate": frac(cnt["hue_wrong"], cnt["n"]),
            "color_wrong_snap_to_canonical_rate":
                frac(cnt["hue_wrong_to_canonical"], cnt["hue_wrong"]) if cnt["hue_wrong"] else 0.0,
            "shape_wrong_rate": frac(cnt["shape_wrong"], cnt["n"]),
            "shape_wrong_snap_to_canonical_rate":
                (frac(cnt["shape_wrong_to_canonical"], cnt["shape_wrong"])
                 if cnt["shape_wrong"] else 0.0),
            "size_wrong_to_small_rate": frac(cnt["size_wrong"], cnt["n"]),
            "canonical_big_colors": sorted(big_can),
            "heldout_big_colors": sorted(big_held) if big_held else None,
            "canonical_shapes_by_hue": ({int(h): sorted(v) for h, v in canon_shapes_by_hue.items()}
                                        if canon_shapes_by_hue else None),
        },
        "small_slot": {
            "n": small["n"],
            "hue_acc": frac(small["hue"], small["n"]),
            "shape_acc": frac(small["shape"], small["n"]),
            "size_acc": frac(small["size"], small["n"]),
            "all_acc": frac(small["all"], small["n"]),
        },
    }

    g1_ok = g1_acc > 0.90
    g2_ok = (0.10 <= g2_acc <= 0.50)

    print("\n" + "=" * 74)
    print("【双门槛 + G2 BIG 槽分解】")
    print(f"  G1 已见 both={g1_acc:.3f} left={float(l1.mean()):.3f} right={float(r1.mean()):.3f} "
          f"=> {'PASS' if g1_ok else 'FAIL'}")
    print(f"  G2 留出 both={g2_acc:.3f} left={float(l2.mean()):.3f} right={float(r2.mean()):.3f} "
          f"=> {'PASS(in 10-50%)' if g2_ok else 'FAIL'}")
    bd = g2_decomp["big_slot"]
    print(f"  G2 BIG 槽: hue_acc={bd['hue_acc']:.3f} shape_acc={bd['shape_acc']:.3f} "
          f"size_acc={bd['size_acc']:.3f} all_acc={bd['all_acc']:.3f}")
    if systematic == "big_hue_shape":
        print(f"     形不对={bd['shape_wrong_rate']:.3f} "
              f"(其中被掰回该色canonical形状={bd['shape_wrong_snap_to_canonical_rate']:.3f}) "
              f"色不对={bd['color_wrong_rate']:.3f} "
              f"尺寸掰成SMALL={bd['size_wrong_to_small_rate']:.3f}")
    else:
        print(f"     色不对={bd['color_wrong_rate']:.3f} "
              f"(其中被掰回canonical big色={bd['color_wrong_snap_to_canonical_rate']:.3f}) "
              f"尺寸掰成SMALL={bd['size_wrong_to_small_rate']:.3f}")
    sd = g2_decomp["small_slot"]
    print(f"  G2 SMALL 槽: hue_acc={sd['hue_acc']:.3f} shape_acc={sd['shape_acc']:.3f} "
          f"size_acc={sd['size_acc']:.3f} all_acc={sd['all_acc']:.3f}")
    print(f"  净差 G1-G2={obs:.4f} 95%CI[{lo:.4f},{hi:.4f}]")
    print("=" * 74)

    # ---- 网格图 ----
    grid_path = None
    try:
        from PIL import Image, ImageDraw
        rows = []
        for i in range(min(8, len(ho_lab))):
            im = (np.clip(g2[0, i], 0, 1) * 255).astype(np.uint8)
            r = ho_lab[i]; pr = ps2[0]["preds"]
            tag = "L-big" if int(r[6]) == 0 else "R-big"
            txt = render_text_rel(r, 0.0, None)
            rows.append((f"G2[{i}] {tag} T L({r[0]},{r[1]},sz{r[4]})R({r[2]},{r[3]},sz{r[5]}) "
                         f"P L({pr['left_hue'][i]},{pr['left_shape'][i]},sz{pr['left_size'][i]})"
                         f"R({pr['right_hue'][i]},{pr['right_shape'][i]},sz{pr['right_size'][i]}) "
                         f"| {txt}", im))
        for i in range(min(4, len(seen_lab))):
            im = (np.clip(g1[0, i], 0, 1) * 255).astype(np.uint8)
            r = seen_lab[i]; pr = ps1[0]["preds"]
            txt = render_text_rel(r, 0.0, None)
            rows.append((f"G1[{i}] T L({r[0]},{r[1]},sz{r[4]})R({r[2]},{r[3]},sz{r[5]}) "
                         f"P L({pr['left_hue'][i]},{pr['left_shape'][i]},sz{pr['left_size'][i]})"
                         f"R({pr['right_hue'][i]},{pr['right_shape'][i]},sz{pr['right_size'][i]}) "
                         f"| {txt}", im))
        cell, pad, text_w = 96, 6, 760
        canvas = Image.new("RGB", (cell + pad + text_w, max(len(rows) * (cell + pad), 10)),
                           (255, 255, 255))
        dr = ImageDraw.Draw(canvas)
        for rr, (lbl, im) in enumerate(rows):
            y = rr * (cell + pad)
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
                 "metric": "per-object (hue,shape,size) all correct; both = 两物体同时正确; "
                           "G2 附加 BIG 槽 (heldout色) 分解"},
        "calibration": {"both_acc": cal["both_acc"], "left_acc": cal["left_acc"],
                        "right_acc": cal["right_acc"],
                        "left_size_acc": cal["left_size_acc"],
                        "right_size_acc": cal["right_size_acc"],
                        "calibrated_ok": calibrated_ok},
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
