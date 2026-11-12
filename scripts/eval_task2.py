"""第 2 个组合任务（side×shape / hue×side systematicity）的 G1/G2 评估 + counter 分解。

口径
----
· both = 两物体 (hue,shape) 同时正确（G1/G2 主指标）。
· G1 = test_seen（两物体都 canonical）。
· G2 = test_heldout（恰好一个物体为反规范/counter 侧-属性配对）。
  对 **counter 物体** 额外分解：
    hue_acc / shape_acc / paired_acc / 四分类（都对、色对形错、形对色错、都错）
    + snap 率：
        - side_shape schema：在「色对但形错」里，预测形状是否落回**该侧** canonical 形状集合
          （左 canonical={0,1}、右 canonical={2,3}）；
        - hue_side   schema：在「形对但色错」里，预测 hue 是否落回**该侧** canonical 颜色集合
          （左 canonical={0..4}、右 canonical={5..9}）。

判级复用 SceneJudge（同渲染器候选参考，真值校准≈1.0）。采样复用
scripts.eval_multiobject.gen_all；bootstrap 复用 paired_bootstrap。

用法::

    & $py scripts\\eval_task2.py --ckpt ... --tokenizer ... --prefix ss2 --schema side_shape \
        --seeds_g1 0 1 2 3 4 --seeds_g2 0 1 2 3 4 --steps 60 --cfg 3.0 --outdir runs/task2/eval_ss2
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, r"D:\Pi")
from pi.data.multiobject import SceneJudge, render_text_mo  # noqa: E402
from pi.data.multiobject_v3 import (  # noqa: E402
    HUE_SIDE_LEFT_CANONICAL_HUES,
    HUE_SIDE_RIGHT_CANONICAL_HUES,
    SIDE_SHAPE_LEFT_CANONICAL_SHAPES,
    SIDE_SHAPE_RIGHT_CANONICAL_SHAPES,
)
from scripts.eval_multiobject import gen_all, paired_bootstrap  # noqa: E402


def _load(prep, name):
    return np.load(os.path.join(prep, name))


def _snap_sets(schema: str):
    """返回 (left_canon_values, right_canon_values)：counter 侧被掰回时所属 canonical 取值集合。"""
    if schema == "side_shape":
        return set(SIDE_SHAPE_LEFT_CANONICAL_SHAPES), set(SIDE_SHAPE_RIGHT_CANONICAL_SHAPES)
    if schema == "hue_side":
        return set(HUE_SIDE_LEFT_CANONICAL_HUES), set(HUE_SIDE_RIGHT_CANONICAL_HUES)
    raise ValueError(f"未知 schema：{schema!r}")


def compute_g2_decomposition(ps2, ho_lab, which, schema: str) -> dict:
    """对 counter 物体做 hue/shape 分解 + snap 率（与主流程解耦，便于 CPU 离线测试）。

    ps2 : list[dict]，每项含 "preds"（judge.score 的 preds 结构）。
    ho_lab : (N,6) 真值 label；which : (N,) 0=左为 counter。
    """
    left_canon, right_canon = _snap_sets(schema)
    cnt_hue_ok = cnt_shape_ok = cnt_both = 0
    partner_hue_ok = partner_shape_ok = partner_both = 0
    cat = {"both_ok": 0, "hue_ok_shape_bad": 0, "shape_ok_hue_bad": 0, "both_bad": 0}
    snap_num = snap_den = 0
    n_cnt = n_partner = 0
    for sc in ps2:
        pr = sc["preds"]
        for i in range(len(ho_lab)):
            lab = ho_lab[i]
            w = int(which[i])
            if w == 0:      # counter = left
                th, ts = int(lab[0]), int(lab[1])
                ph, ps = pr["left_hue"][i], pr["left_shape"][i]
                oth, ots = int(lab[2]), int(lab[3])
                poh, pos = pr["right_hue"][i], pr["right_shape"][i]
                side_canon = left_canon
            else:           # counter = right
                th, ts = int(lab[2]), int(lab[3])
                ph, ps = pr["right_hue"][i], pr["right_shape"][i]
                oth, ots = int(lab[0]), int(lab[1])
                poh, pos = pr["left_hue"][i], pr["left_shape"][i]
                side_canon = right_canon
            hue_ok = bool(ph == th); shape_ok = bool(ps == ts)
            cnt_hue_ok += int(hue_ok); cnt_shape_ok += int(shape_ok)
            cnt_both += int(hue_ok and shape_ok)
            if hue_ok and shape_ok:
                cat["both_ok"] += 1
            elif hue_ok and not shape_ok:
                cat["hue_ok_shape_bad"] += 1
                if schema == "side_shape":       # 色对形错 → 预测形状是否掰回该侧 canonical 形状
                    snap_den += 1
                    if int(ps) in side_canon:
                        snap_num += 1
            elif (not hue_ok) and shape_ok:
                cat["shape_ok_hue_bad"] += 1
                if schema == "hue_side":         # 形对色错 → 预测 hue 是否掰回该侧 canonical 颜色
                    snap_den += 1
                    if int(ph) in side_canon:
                        snap_num += 1
            else:
                cat["both_bad"] += 1
            n_cnt += 1
            phue_ok = bool(poh == oth); pshape_ok = bool(pos == ots)
            partner_hue_ok += int(phue_ok); partner_shape_ok += int(pshape_ok)
            partner_both += int(phue_ok and pshape_ok)
            n_partner += 1

    def frac(a, b):
        return float(a / b) if b else float("nan")

    snap_key = ("snap_to_canonical_shape_rate" if schema == "side_shape"
                else "snap_to_canonical_hue_rate")
    return {
        "counter_object": {
            "n": n_cnt,
            "hue_acc": frac(cnt_hue_ok, n_cnt),
            "shape_acc": frac(cnt_shape_ok, n_cnt),
            "paired_acc": frac(cnt_both, n_cnt),
            "cat_both_ok": frac(cat["both_ok"], n_cnt),
            "cat_hue_ok_shape_bad": frac(cat["hue_ok_shape_bad"], n_cnt),
            "cat_shape_ok_hue_bad": frac(cat["shape_ok_hue_bad"], n_cnt),
            "cat_both_bad": frac(cat["both_bad"], n_cnt),
            snap_key: frac(snap_num, snap_den) if snap_den else 0.0,
            "snap_num": int(snap_num), "snap_den": int(snap_den),
        },
        "partner_object": {
            "n": n_partner,
            "hue_acc": frac(partner_hue_ok, n_partner),
            "shape_acc": frac(partner_shape_ok, n_partner),
            "paired_acc": frac(partner_both, n_partner),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=r"D:\Pi\runs\gen_mo2_b0\gen.pt")
    ap.add_argument("--tokenizer", type=str, default=r"D:\Pi\runs\tokenizer_mo2\tokenizer.pt")
    ap.add_argument("--prep", type=str, default=r"D:\Pi\data\prepared")
    ap.add_argument("--prefix", type=str, default="ss2")
    ap.add_argument("--schema", choices=["side_shape", "hue_side"], default="side_shape")
    ap.add_argument("--outdir", type=str, default=r"D:\Pi\runs\task2\eval_ss2")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--seeds_g1", nargs="+", type=int, default=None,
                    help="G1 生成种子（默认用 --seeds）")
    ap.add_argument("--seeds_g2", nargs="+", type=int, default=None,
                    help="G2 生成种子（默认用 --seeds）")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--cfg", type=float, default=3.0)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from pi.utils.common import device, set_seed
    from scripts.sample import load_models

    set_seed(args.seed)
    dev = device()
    print(f"device = {dev}")
    print(f"schema = {args.schema}   prefix = {args.prefix}")
    os.makedirs(args.outdir, exist_ok=True)

    tok, model, vocab, mu_s, sd_s, dcfg = load_models(args.ckpt, args.tokenizer, dev)

    p = args.prefix
    seen_imgs = _load(args.prep, f"{p}_test_seen_imgs.npy")
    seen_lab = _load(args.prep, f"{p}_test_seen_labels.npy")
    ho_imgs = _load(args.prep, f"{p}_test_heldout_imgs.npy")
    ho_lab = _load(args.prep, f"{p}_test_heldout_labels.npy")
    which = _load(args.prep, f"{p}_test_heldout_which.npy")     # 0=左 counter, 1=右 counter
    seeds_g1 = args.seeds_g1 if args.seeds_g1 else args.seeds
    seeds_g2 = args.seeds_g2 if args.seeds_g2 else args.seeds
    print(f"G1(已见) {len(seen_lab)}  G2(留出) {len(ho_lab)}  "
          f"seeds_g1={seeds_g1}  seeds_g2={seeds_g2}")

    # ---- judge 校准（真值图当查询，应≈1.0）----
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
        both = np.zeros((S, n), bool)
        left = np.zeros((S, n), bool)
        right = np.zeros((S, n), bool)
        per_seed = []
        for s in range(S):
            sc = judge.score(imgs_by_seed[s], labels)
            both[s] = sc["both_ok"]
            left[s] = sc["left_ok"]
            right[s] = sc["right_ok"]
            rec = {"seed": int(seeds[s]), "both_acc": sc["both_acc"],
                   "left_acc": sc["left_acc"], "right_acc": sc["right_acc"],
                   "both_ok": np.asarray(sc["both_ok"]).tolist(),
                   "preds": {k: np.asarray(v).tolist() for k, v in sc["preds"].items()}}
            per_seed.append(rec)
        return both, left, right, per_seed

    b1, l1, r1, ps1 = eval_basic(g1, seen_lab, seeds_g1)
    b2, l2, r2, ps2 = eval_basic(g2, ho_lab, seeds_g2)

    g1_acc = float(b1.mean()); g2_acc = float(b2.mean())
    obs, lo, hi = paired_bootstrap(b1.reshape(-1), b2.reshape(-1), B=args.bootstrap, seed=args.seed)

    # ---- G2 counter 物体分解 + snap ----
    g2_decomp = compute_g2_decomposition(ps2, ho_lab, which, args.schema)
    snap_key = ("snap_to_canonical_shape_rate" if args.schema == "side_shape"
                else "snap_to_canonical_hue_rate")

    g1_ok = g1_acc > 0.90
    g2_ok = (0.10 <= g2_acc <= 0.50)

    print("\n" + "=" * 72)
    print(f"【双门槛 + G2 分解】 schema={args.schema}")
    print(f"  G1 已见 both={g1_acc:.3f} left={float(l1.mean()):.3f} right={float(r1.mean()):.3f} "
          f"=> {'PASS' if g1_ok else 'FAIL'}")
    print(f"  G2 留出 both={g2_acc:.3f} left={float(l2.mean()):.3f} right={float(r2.mean()):.3f} "
          f"=> {'PASS(in 10-50%)' if g2_ok else 'FAIL'}")
    cd = g2_decomp["counter_object"]
    print(f"  G2 counter 物体: hue_acc={cd['hue_acc']:.3f} shape_acc={cd['shape_acc']:.3f} "
          f"paired_acc={cd['paired_acc']:.3f}")
    print(f"     分解: 都对={cd['cat_both_ok']:.3f} 色对形错={cd['cat_hue_ok_shape_bad']:.3f} "
          f"形对色错={cd['cat_shape_ok_hue_bad']:.3f} 都错={cd['cat_both_bad']:.3f}")
    print(f"     snap({snap_key})={cd[snap_key]:.3f}  ({cd['snap_num']}/{cd['snap_den']})")
    pd = g2_decomp["partner_object"]
    print(f"  G2 partner 物体: hue_acc={pd['hue_acc']:.3f} shape_acc={pd['shape_acc']:.3f} "
          f"paired_acc={pd['paired_acc']:.3f}")
    print(f"  净差 G1-G2={obs:.4f} 95%CI[{lo:.4f},{hi:.4f}]")
    print("=" * 72)

    # ---- 网格图（可选，失败不影响主结果）----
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
        canvas = Image.new("RGB", (cell + pad + text_w, max(len(rows) * (cell + pad), 10)),
                           (255, 255, 255))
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
        "meta": {
            "task": "task2", "schema": args.schema, "prefix": p,
            "ckpt": args.ckpt, "tokenizer": args.tokenizer,
            "steps": args.steps, "cfg_scale": args.cfg,
            "seeds": args.seeds, "seeds_g1": seeds_g1, "seeds_g2": seeds_g2,
            "n_seen_scenes": int(len(seen_lab)), "n_heldout_scenes": int(len(ho_lab)),
            "judge": "SceneJudge(物体区域近邻，同一渲染器候选参考)",
            "metric": "both_objects_correct；G2 附 counter 物体 hue/shape 分解与 snap 率",
        },
        "calibration": {
            "n": int(len(seen_lab) + len(ho_lab)),
            "both_acc": cal["both_acc"], "left_acc": cal["left_acc"],
            "right_acc": cal["right_acc"], "calibrated_ok": calibrated_ok,
        },
        "gates": {
            "G1_seen_gt_09": {"acc": g1_acc, "pass": bool(g1_ok), "threshold": 0.90},
            "G2_heldout_in_10_50": {"acc": g2_acc, "pass": bool(g2_ok), "range": [0.10, 0.50]},
        },
        "summary": {
            "G1_both": g1_acc, "G1_left": float(l1.mean()), "G1_right": float(r1.mean()),
            "G2_both": g2_acc, "G2_left": float(l2.mean()), "G2_right": float(r2.mean()),
            "diff_G1_minus_G2": obs, "ci95": [lo, hi], "bootstrap_B": args.bootstrap,
        },
        "g2_decomposition": g2_decomp,
        "per_seed": {
            "seen": [
                {"seed": int(ps1[s]["seed"]),
                 "preds": ps1[s]["preds"],
                 "both_ok": ps1[s]["both_ok"],
                 "both_acc": ps1[s]["both_acc"]} for s in range(len(ps1))],
            "heldout": [
                {"seed": int(ps2[s]["seed"]),
                 "preds": ps2[s]["preds"],
                 "both_ok": ps2[s]["both_ok"],
                 "both_acc": ps2[s]["both_acc"]} for s in range(len(ps2))],
        },
    }
    jpath = os.path.join(args.outdir, "eval.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("JSON ->", jpath)


if __name__ == "__main__":
    main()
