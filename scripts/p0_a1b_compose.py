"""P0 · A1b：分因子求交推理（零训练，约 30 min）。

目的（docs/24 §2.2）
--------------------
partial-condition 模型的**原始设计用途是“求交”**（docs/01、02），但 docs/18、19 全程
只用完整联合 prompt 评估。这里做**零训练、最贴原假设**的检验：
对每个臂，用速度场求交把“只给色”和“只给形”合成，看能否外推出训练里从未出现的
反规范 (hue, shape) 组合（test_heldout 的 counter 物体）。

文本构造（严格用 build_mo_vocab 词表内的词，模板 `a … and a …`，左右按 which）
----------------------------------------------------------------------------------
   · base  ：counter 物体写 `a shape`（色、形都省），partner 完整；
   · v_color：counter 物体只给色（HUE_NAMES[h]），partner 完整；
   · v_shape：counter 物体只给形（SHAPE_NAMES[s]），partner 完整。

采样：v = v_base + w_c·(v_color − v_base) + w_s·(v_shape − v_base)，Euler；steps60。
防 p-hacking：w_c,w_s ∈ {1,2,3} 的 3×3 网格**只在 val 上选**；G2 只报一次。

判据（冻结）
------------
某 partial 臂的 G2_comp 比**同 cfg 的 B0 最优单 prompt G2** 高 ≥0.10、
配对 bootstrap 95%CI 不跨 0、且 G1(组合方式) ≥0.90
→ 记为“partial 训练 + 求交推理 有效”。

产出：runs/p0/a1b_compose/{arm}/eval.json + runs/p0/a1b_compose/summary.json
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
from pi.data.shapes3d import HUE_NAMES, SHAPE_NAMES  # noqa: E402
from pi.utils.common import device, set_seed  # noqa: E402
from scripts.sample import decode, load_models, sample  # noqa: E402
from scripts.eval_multiobject import paired_bootstrap  # noqa: E402

ARMS = [
    ("B0_s0", r"D:\Pi\runs\gen_mo2_b0\gen.pt", "B0"),
    ("B0_s1", r"D:\Pi\runs\gen_mo2_b0_s1\gen.pt", "B0"),
    ("Ours_s0", r"D:\Pi\runs\gen_mo2_ours_s0\gen.pt", "partial"),
    ("Ours_s1", r"D:\Pi\runs\gen_mo2_ours_s1\gen.pt", "partial"),
    ("omit01", r"D:\Pi\runs\gen_mo2_omit01\gen.pt", "partial"),
    ("omit02", r"D:\Pi\runs\gen_mo2_omit02\gen.pt", "partial"),
    ("sep_keepshape", r"D:\Pi\runs\gen_mo2_sep_keepshape\gen.pt", "partial"),
]

WC_GRID = [1, 2, 3]
WS_GRID = [1, 2, 3]


def phrase(h, s, mode):
    if mode == "base":
        return "a shape"
    if mode == "color":
        return f"a {HUE_NAMES[int(h)]}"
    if mode == "shape":
        return f"a {SHAPE_NAMES[int(s)]}"
    raise ValueError(mode)


def partner_phrase(h, s):
    return f"a {HUE_NAMES[int(h)]} {SHAPE_NAMES[int(s)]}"


def scene_texts(th, ts, ph, ps, target_side):
    """返回 {'base': [...], 'color': [...], 'shape': [...]} 三个标签文本（单场景）。"""
    partner = partner_phrase(ph, ps)
    out = {}
    for mode in ("base", "color", "shape"):
        tp = phrase(th, ts, mode)
        out[mode] = f"{tp} and {partner}" if target_side == "left" else f"{partner} and {tp}"
    return out


def build_text_lists(labels, which=None, balanced=True):
    """把一批场景转成 base/color/shape 文本列表。

    which 给定（heldout）：target=counter 物体，side 由 which 决定；
    否则（val / seen，全 canonical）：target = 左(偶数) / 右(奇数) 平衡。
    """
    base, col, shp = [], [], []
    for i, lab in enumerate(labels):
        lh, ls, rh, rs = int(lab[0]), int(lab[1]), int(lab[2]), int(lab[3])
        if which is not None:
            side = "left" if int(which[i]) == 0 else "right"
            th, ts = (lh, ls) if side == "left" else (rh, rs)
            ph, ps = (rh, rs) if side == "left" else (lh, ls)
        else:
            side = "left" if (i % 2 == 0) else "right"
            th, ts = (lh, ls) if side == "left" else (rh, rs)
            ph, ps = (rh, rs) if side == "left" else (lh, ls)
        t = scene_texts(th, ts, ph, ps, side)
        base.append(t["base"]); col.append(t["color"]); shp.append(t["shape"])
    return base, col, shp


@torch.no_grad()
def embed_texts(model, vocab, texts, dev):
    ids, msks = [], []
    for t in texts:
        i, m = vocab.encode(t, max_len=model.cfg.text_len)
        ids.append(i); msks.append(m)
    ids = torch.tensor(np.asarray(ids, np.int64), device=dev)
    msks = torch.tensor(np.asarray(msks, bool), device=dev)
    return model.text_encoder(ids, msks)


@torch.no_grad()
def compose_gen(model, vocab, tok, base_texts, col_texts, shp_texts, wc, ws,
                mu_s, sd_s, dev, seeds, steps=60):
    """多场景、多生成种子的求交采样。返回 (S,n,64,64,3) float[0,1]。"""
    eb = embed_texts(model, vocab, base_texts, dev)
    ec = embed_texts(model, vocab, col_texts, dev)
    es = embed_texts(model, vocab, shp_texts, dev)
    n = len(base_texts)
    K = model.cfg.n_slots
    d = model.cfg.prim_dim
    dt = 1.0 / steps
    outs = []
    for s in seeds:
        g = torch.Generator(device=dev).manual_seed(int(s))
        z = torch.randn(n, K, d, device=dev, generator=g)
        for i in range(steps):
            t = torch.full((n,), i * dt, device=dev)
            vb = model(z, t, text_emb=eb)
            vc = model(z, t, text_emb=ec)
            vs = model(z, t, text_emb=es)
            v = vb + wc * (vc - vb) + ws * (vs - vb)
            z = z + dt * v
        z = z * sd_s + mu_s
        imgs = decode(tok, z, 64).permute(0, 2, 3, 1).float().cpu().numpy()
        outs.append(imgs)
    return np.stack(outs, 0)


def judge_hits(judge, imgs_seeds, labels):
    S = imgs_seeds.shape[0]
    hits = np.stack([judge.score(imgs_seeds[s], labels)["both_ok"] for s in range(S)])
    return hits   # (S,n) bool


def counter_decomp(preds, labels, which, shapes_per_hue=2):
    can_shapes = {}
    for h, s in canonical_pairs(shapes_per_hue):
        can_shapes.setdefault(h, set()).add(s)
    cat = {"both_ok": 0, "hue_ok_shape_bad": 0, "shape_ok_hue_bad": 0, "both_bad": 0}
    snap = 0; n = 0; hue_ok = shape_ok = both = 0
    for i in range(len(labels)):
        lab = labels[i]; w = int(which[i])
        if w == 0:
            th, ts = int(lab[0]), int(lab[1]); ph, ps = preds["left_hue"][i], preds["left_shape"][i]
        else:
            th, ts = int(lab[2]), int(lab[3]); ph, ps = preds["right_hue"][i], preds["right_shape"][i]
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
    ap.add_argument("--outdir", type=str, default=r"D:\Pi\runs\p0\a1b_compose")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--cfg", type=float, default=3.0, help="仅用于 B0 单 prompt 基线")
    ap.add_argument("--seeds_val", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--val_n", type=int, default=40, help="权重选择用 val 场景数（取前 N）")
    ap.add_argument("--seeds_g1", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--seeds_g2", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    ap.add_argument("--bootstrap", type=int, default=10000)
    args = ap.parse_args()

    set_seed(0)
    dev = device()
    os.makedirs(args.outdir, exist_ok=True)
    prep = args.prep; p = args.prefix
    val_lab = np.load(os.path.join(prep, f"{p}_val_labels.npy"))
    seen_lab = np.load(os.path.join(prep, f"{p}_test_seen_labels.npy"))
    ho_lab = np.load(os.path.join(prep, f"{p}_test_heldout_labels.npy"))
    which = np.load(os.path.join(prep, f"{p}_test_heldout_which.npy"))
    seen_imgs = np.load(os.path.join(prep, f"{p}_test_seen_imgs.npy"))
    ho_imgs = np.load(os.path.join(prep, f"{p}_test_heldout_imgs.npy"))
    judge = SceneJudge(64)
    cal = judge.score(np.concatenate([seen_imgs, ho_imgs], 0),
                      np.concatenate([seen_lab, ho_lab], 0))
    print(f"[judge 校准] both={cal['both_acc']:.4f}")

    # 权重选择用 val 子集
    val_lab_sub = val_lab[:args.val_n]
    val_base, val_col, val_shp = build_text_lists(val_lab_sub)
    seen_base, seen_col, seen_shp = build_text_lists(seen_lab)
    ho_base, ho_col, ho_shp = build_text_lists(ho_lab, which=which)

    summary = {"meta": {"tokenizer": args.tokenizer, "steps": args.steps, "cfg_baseline": args.cfg,
                        "seeds_val": args.seeds_val, "val_n": args.val_n,
                        "seeds_g1": args.seeds_g1, "seeds_g2": args.seeds_g2,
                        "wc_ws_grid": [WC_GRID, WS_GRID],
                        "protocol": "v = v_base + wc*(v_color-v_base) + ws*(v_shape-v_base); "
                                    "weights chosen on val only; G2 reported once"},
               "judge_calibration_both": float(cal["both_acc"]),
               "b0_single_prompt_baseline": {}, "arms": {}}

    # ---- 1) B0 单 prompt G2 基线（用完整联合文本，cfg=3）----
    b0_best = None
    for arm_name, ckpt, kind in [a for a in ARMS if a[2] == "B0"]:
        tok, model, vocab, mu_s, sd_s, dcfg = load_models(ckpt, args.tokenizer, dev)
        texts = [render_text_mo(lab, 0.0, None) for lab in ho_lab]
        hits = []
        for s in args.seeds_g2:
            z = sample(model, vocab, texts, mu_s, sd_s, dev, steps=args.steps,
                       cfg_scale=args.cfg, seed=int(s))
            imgs = decode(tok, z, 64).permute(0, 2, 3, 1).float().cpu().numpy()
            hits.append(judge.score(imgs, ho_lab)["both_ok"])
        hits = np.stack(hits, 0)
        mean = float(hits.mean())
        summary["b0_single_prompt_baseline"][arm_name] = {
            "G2_both": mean, "cfg": args.cfg, "seeds_g2": args.seeds_g2,
            "hits": hits.astype(int).tolist()}
        print(f"[B0 baseline] {arm_name} single-prompt G2={mean:.3f}")
        if b0_best is None or mean > b0_best[1]:
            b0_best = (arm_name, mean, hits)
        del tok, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    b0_name, b0_mean, b0_hits = b0_best
    summary["b0_best"] = {"arm": b0_name, "G2_both": b0_mean}
    print(f"==> B0 最优单 prompt G2 = {b0_mean:.3f} ({b0_name})")

    # ---- 2) 各臂求交推理 ----
    for arm_name, ckpt, kind in ARMS:
        print(f"\n===== {arm_name} ({kind}) =====")
        tok, model, vocab, mu_s, sd_s, dcfg = load_models(ckpt, args.tokenizer, dev)

        # 权重选择（只在 val 上）
        grid = []
        best = None
        for wc in WC_GRID:
            for ws in WS_GRID:
                gen = compose_gen(model, vocab, tok, val_base, val_col, val_shp, wc, ws,
                                  mu_s, sd_s, dev, args.seeds_val, args.steps)
                acc = float(judge_hits(judge, gen, val_lab_sub).mean())
                grid.append({"wc": wc, "ws": ws, "val_both": acc})
                if best is None or acc > best[0]:
                    best = (acc, wc, ws)
        wc, ws = best[1], best[2]
        val_acc = best[0]
        print(f"  weight 选择: wc={wc} ws={ws} (val both={val_acc:.3f})")

        # G1 组合方式（test_seen）
        g1_gen = compose_gen(model, vocab, tok, seen_base, seen_col, seen_shp, wc, ws,
                             mu_s, sd_s, dev, args.seeds_g1, args.steps)
        g1_hits = judge_hits(judge, g1_gen, seen_lab)
        g1_acc = float(g1_hits.mean())

        # G2 组合方式（test_heldout，只报一次）
        g2_gen = compose_gen(model, vocab, tok, ho_base, ho_col, ho_shp, wc, ws,
                             mu_s, sd_s, dev, args.seeds_g2, args.steps)
        # 逐 seed 判级（取 seed0 的 preds 做分解；同时汇总 hits）
        sc = [judge.score(g2_gen[s], ho_lab) for s in range(g2_gen.shape[0])]
        g2_hits = np.stack([s["both_ok"] for s in sc])
        g2_acc = float(g2_hits.mean())
        # 分解：把所有 seed 的 counter 预测拼起来
        merge_preds = {k: np.concatenate([sc[s]["preds"][k] for s in range(len(sc))], 0)
                       for k in sc[0]["preds"]}
        ho_lab_rep = np.tile(ho_lab, (len(sc), 1))
        which_rep = np.tile(which, len(sc))
        decomp = counter_decomp(merge_preds, ho_lab_rep, which_rep)

        print(f"  G1_comp={g1_acc:.3f}  G2_comp={g2_acc:.3f}  "
              f"(counter hue={decomp['hue_acc']:.3f} shape={decomp['shape_acc']:.3f} "
              f"snap={decomp['snap_to_canonical_shape_rate']:.2f})")

        row = {"arm": arm_name, "kind": kind, "ckpt": ckpt,
               "weight": {"wc": wc, "ws": ws, "val_both": val_acc, "grid": grid},
               "G1_compose_both": g1_acc, "G2_compose_both": g2_acc,
               "G2_compose_decomp": decomp,
               "G1_compose_hits": g1_hits.astype(int).tolist(),
               "G2_compose_hits": g2_hits.astype(int).tolist()}

        if kind == "partial":
            delta = g2_acc - b0_mean
            obs, lo, hi = paired_bootstrap(g2_hits.reshape(-1), b0_hits.reshape(-1),
                                           B=args.bootstrap, seed=0)
            ci_excludes_0 = bool(lo > 0 or hi < 0)
            crit = {"delta_G2comp_vs_B0": float(delta),
                    "delta_ge_0.10": bool(delta >= 0.10),
                    "paired_bootstrap_obs": float(obs),
                    "ci95": [float(lo), float(hi)],
                    "ci_excludes_0": ci_excludes_0,
                    "G1_compose_ge_0.90": bool(g1_acc >= 0.90),
                    "effective": bool(delta >= 0.10 and ci_excludes_0 and g1_acc >= 0.90)}
            row["criterion"] = crit
            print(f"  Δ vs B0={delta:+.3f} CI[{lo:+.3f},{hi:+.3f}] "
                  f"=> effective={crit['effective']}")

        with open(os.path.join(args.outdir, f"{arm_name}_eval.json"), "w", encoding="utf-8") as f:
            json.dump(row, f, ensure_ascii=False, indent=2)
        summary["arms"][arm_name] = row
        del tok, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    with open(os.path.join(args.outdir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\nJSON ->", os.path.join(args.outdir, "summary.json"))

    # 简洁汇总
    print("\n" + "=" * 72)
    print("【A1b 汇总】B0 最优单 prompt G2 = %.3f (%s)" % (b0_mean, b0_name))
    for arm_name, ckpt, kind in ARMS:
        r = summary["arms"][arm_name]
        extra = ""
        if "criterion" in r:
            extra = f" Δ={r['criterion']['delta_G2comp_vs_B0']:+.3f} eff={r['criterion']['effective']}"
        print(f"  {arm_name:14s} [{kind:7s}] G1c={r['G1_compose_both']:.3f} "
              f"G2c={r['G2_compose_both']:.3f} w=({r['weight']['wc']},{r['weight']['ws']}){extra}")
    print("=" * 72)


if __name__ == "__main__":
    main()
