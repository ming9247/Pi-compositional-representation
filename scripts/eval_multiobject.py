"""多物体绑定任务：G1 / G2 双门槛评估（B0）。

口径
----
· 场景「正确」= **两个物体同时正确**：左物体 (hue,shape) 判对 且 右物体 (hue,shape) 判对。
  （逐物体准确率也一并记录，便于诊断。）
· G1（已见组合）= test_seen 场景（左右都用已见组合）准确率，门槛 **> 90%**。
· G2（留出组合）= test_heldout 场景（恰好一个物体用留出组合）准确率，门槛落 **10%–50%**。
· 判级：SceneJudge（同一渲染器生成的候选参考图做物体区域近邻），先用真值图校准≈100%。
· 统计：配对 bootstrap（G1/G2 各 40 场景 × S 种子，按 (场景,种子) 槽位逐位配对）。

产出 runs/multiobject/eval/eval.json + eval_grid.png。

用法::

    & $py scripts\\eval_multiobject.py --seeds 0 1 2 3 4 --steps 60 --cfg 3.0
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, r"D:\Pi")
from pi.data.multiobject import (  # noqa: E402
    MO_HUE_N, MO_SHAPE_N, SceneJudge, render_text_mo,
)


# --------------------------------------------------------------------------
# 采样（batch 化：每个 seed 一次前向跑完所有场景，避免逐场景慢）
# --------------------------------------------------------------------------
def gen_all(tok, model, vocab, mu_s, sd_s, dev, labels, seeds, steps, cfg):
    from scripts.sample import sample, decode
    texts = [render_text_mo(lab, 0.0, None) for lab in labels]
    out = []
    with torch.no_grad():
        for s in seeds:
            z = sample(model, vocab, texts, mu_s, sd_s, dev, steps=steps, cfg_scale=cfg, seed=int(s))
            imgs = decode(tok, z, 64).permute(0, 2, 3, 1).float().cpu().numpy()  # (n,64,64,3)
            out.append(imgs)
    return np.stack(out, axis=0)      # (S, n, 64,64,3)


def paired_bootstrap(hits_a, hits_b, B=10000, seed=0):
    """G1 vs G2 差异的配对 bootstrap。hits_a/hits_b 等长时按槽位配对重采样。"""
    a = np.asarray(hits_a, dtype=np.float64)
    b = np.asarray(hits_b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    obs = float(a.mean() - b.mean())
    if len(a) == len(b) and len(a) > 1:
        n = len(a)
        diffs = np.empty(B, dtype=np.float64)
        for k in range(B):
            i = rng.integers(0, n, size=n)
            diffs[k] = a[i].mean() - b[i].mean()
    else:
        na, nb = len(a), len(b)
        diffs = np.empty(B, dtype=np.float64)
        for k in range(B):
            ia = rng.integers(0, na, size=na)
            ib = rng.integers(0, nb, size=nb)
            diffs[k] = a[ia].mean() - b[ib].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return obs, float(lo), float(hi)


def _load_npy(prep, name):
    p = os.path.join(prep, name)
    return np.load(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=r"D:\Pi\runs\gen_mo_b0\gen.pt")
    ap.add_argument("--tokenizer", type=str, default=r"D:\Pi\runs\tokenizer_mo\tokenizer.pt")
    ap.add_argument("--prep", type=str, default=r"D:\Pi\data\prepared")
    ap.add_argument("--outdir", type=str, default=r"D:\Pi\runs\multiobject\eval")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--cfg", type=float, default=3.0)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sys.path.insert(0, r"D:\Pi")
    from pi.utils.common import device, set_seed
    from scripts.sample import load_models

    set_seed(args.seed)
    dev = device()
    print(f"device = {dev}")
    os.makedirs(args.outdir, exist_ok=True)

    tok, model, vocab, mu_s, sd_s, dcfg = load_models(args.ckpt, args.tokenizer, dev)

    seen_imgs = _load_npy(args.prep, "mo_test_seen_imgs.npy")
    seen_lab = _load_npy(args.prep, "mo_test_seen_labels.npy")
    ho_imgs = _load_npy(args.prep, "mo_test_heldout_imgs.npy")
    ho_lab = _load_npy(args.prep, "mo_test_heldout_labels.npy")
    print(f"G1(已见) 场景 {len(seen_lab)}  G2(留出) 场景 {len(ho_lab)}  seeds={args.seeds}")

    # ---- judge 校准（真值图当查询，应≈100%）----
    judge = SceneJudge(res=64)
    cal_imgs = np.concatenate([seen_imgs, ho_imgs], axis=0)
    cal_lab = np.concatenate([seen_lab, ho_lab], axis=0)
    cal = judge.score(cal_imgs, cal_lab)
    print(f"[judge 校准] both_acc={cal['both_acc']:.4f} left={cal['left_acc']:.4f} "
          f"right={cal['right_acc']:.4f}")
    calibrated_ok = bool(cal["both_acc"] >= 0.99)

    # ---- 生成 ----
    print("生成 G1 场景 ...")
    g1_imgs = gen_all(tok, model, vocab, mu_s, sd_s, dev, seen_lab, args.seeds, args.steps, args.cfg)
    print("生成 G2 场景 ...")
    g2_imgs = gen_all(tok, model, vocab, mu_s, sd_s, dev, ho_lab, args.seeds, args.steps, args.cfg)

    # ---- 判级 ----
    def eval_set(imgs_by_seed, labels):
        S, n = imgs_by_seed.shape[:2]
        both = np.zeros((S, n), dtype=bool)
        left = np.zeros((S, n), dtype=bool)
        right = np.zeros((S, n), dtype=bool)
        per_scene = []
        for s in range(S):
            sc = judge.score(imgs_by_seed[s], labels)
            both[s] = sc["both_ok"]
            left[s] = sc["left_ok"]
            right[s] = sc["right_ok"]
            per_scene.append({
                "seed": int(args.seeds[s]),
                "both_acc": sc["both_acc"], "left_acc": sc["left_acc"],
                "right_acc": sc["right_acc"],
                "preds": {k: np.asarray(v).tolist() for k, v in sc["preds"].items()},
            })
        return both, left, right, per_scene

    b1, l1, r1, ps1 = eval_set(g1_imgs, seen_lab)
    b2, l2, r2, ps2 = eval_set(g2_imgs, ho_lab)

    g1_acc = float(b1.mean()); g1_left = float(l1.mean()); g1_right = float(r1.mean())
    g2_acc = float(b2.mean()); g2_left = float(l2.mean()); g2_right = float(r2.mean())

    obs, lo, hi = paired_bootstrap(b1.reshape(-1), b2.reshape(-1), B=args.bootstrap, seed=args.seed)

    g1_ok = g1_acc > 0.90
    g2_ok = (0.10 <= g2_acc <= 0.50)

    print("\n" + "=" * 70)
    print("【双门槛判定】")
    print(f"  G1（已见组合，>90%）   : both={g1_acc:.3f}  left={g1_left:.3f} right={g1_right:.3f}"
          f"  => {'PASS' if g1_ok else 'FAIL'}")
    print(f"  G2（留出组合，10%-50%）: both={g2_acc:.3f}  left={g2_left:.3f} right={g2_right:.3f}"
          f"  => {'PASS' if g2_ok else 'FAIL'}")
    print(f"  净差 G1-G2 = {obs:.4f}  95%CI [{lo:.4f}, {hi:.4f}]  (配对 bootstrap B={args.bootstrap})")
    print("=" * 70)

    # ---- 逐场景摘要（G1/G2 各自每场景跨种子准确率）----
    seen_scene_acc = b1.mean(axis=0)   # (n,)
    ho_scene_acc = b2.mean(axis=0)

    def scene_entries(labels, scene_acc, per_scene):
        out = []
        for i, lab in enumerate(labels):
            out.append({
                "left_hue": int(lab[0]), "left_shape": int(lab[1]),
                "right_hue": int(lab[2]), "right_shape": int(lab[3]),
                "acc": float(scene_acc[i]),
            })
        return out

    # ---- 网格图（每行：[生成图] + 文本标签，宽画布避免截断）----
    try:
        from PIL import Image, ImageDraw
        rows = []

        def _fmt(tag, i, lab, pred):
            plh, pls = pred["left_hue"][i], pred["left_shape"][i]
            prh, prs = pred["right_hue"][i], pred["right_shape"][i]
            true_ok = ((plh == lab[0]) and (pls == lab[1]) and
                       (prh == lab[2]) and (prs == lab[3]))
            txt = render_text_mo(lab, 0.0, None)
            return (f"{tag}[{i}] {'OK ' if true_ok else 'X  '} | text: {txt} | "
                    f"true L({lab[0]},{lab[1]})R({lab[2]},{lab[3]}) "
                    f"pred L({plh},{pls})R({prh},{prs})")

        for i in range(min(8, len(ho_lab))):
            im = (np.clip(g2_imgs[0, i], 0, 1) * 255).astype(np.uint8)
            rows.append((_fmt("G2", i, ho_lab[i], ps2[0]["preds"]), im))
        for i in range(min(4, len(seen_lab))):
            im = (np.clip(g1_imgs[0, i], 0, 1) * 255).astype(np.uint8)
            rows.append((_fmt("G1", i, seen_lab[i], ps1[0]["preds"]), im))

        cell, pad, text_w = 96, 6, 460
        W = cell + pad + text_w
        H = len(rows) * (cell + pad)
        canvas = Image.new("RGB", (W, max(H, 10)), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        for r, (lbl, im) in enumerate(rows):
            y = r * (cell + pad)
            pil = Image.fromarray(im).resize((cell, cell), Image.NEAREST)
            canvas.paste(pil, (0, y))
            draw.text((cell + pad + 2, y + cell // 2 - 5), lbl, fill=(0, 0, 0))
        grid_path = os.path.join(args.outdir, "eval_grid.png")
        canvas.save(grid_path)
        print("saved", grid_path)
    except Exception as e:  # 出图失败不影响主结果
        grid_path = None
        print("grid 出图失败：", e)

    # ---- 保存 JSON ----
    payload = {
        "meta": {
            "ckpt": args.ckpt, "tokenizer": args.tokenizer,
            "steps": args.steps, "cfg_scale": args.cfg, "seeds": args.seeds,
            "n_seen_scenes": int(len(seen_lab)), "n_heldout_scenes": int(len(ho_lab)),
            "judge": "SceneJudge(物体区域近邻，同一渲染器候选参考)",
            "metric": "both_objects_correct (左(hue,shape) 且 右(hue,shape) 同时正确)",
        },
        "calibration": {
            "both_acc": cal["both_acc"], "left_acc": cal["left_acc"],
            "right_acc": cal["right_acc"], "calibrated_ok": calibrated_ok,
        },
        "gates": {
            "G1_seen_gt_09": {"acc": g1_acc, "pass": bool(g1_ok), "threshold": 0.90},
            "G2_heldout_in_10_50": {"acc": g2_acc, "pass": bool(g2_ok), "range": [0.10, 0.50]},
        },
        "summary": {
            "G1_both": g1_acc, "G1_left": g1_left, "G1_right": g1_right,
            "G2_both": g2_acc, "G2_left": g2_left, "G2_right": g2_right,
            "diff_G1_minus_G2": obs, "ci95": [lo, hi], "bootstrap_B": args.bootstrap,
        },
        "seen_scenes": scene_entries(seen_lab, seen_scene_acc, ps1),
        "heldout_scenes": scene_entries(ho_lab, ho_scene_acc, ps2),
        "per_seed": {"seen": ps1, "heldout": ps2},
    }
    jpath = os.path.join(args.outdir, "eval.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("JSON ->", jpath)


if __name__ == "__main__":
    main()
