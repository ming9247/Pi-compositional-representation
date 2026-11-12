"""P0 · A0：tokenizer 重建天花板（零训练，约 5 min）。

目的（docs/24 §2.1）
--------------------
所有 G2 的生成图都要经同一 tokenizer **解码**后才判级。若解码端自己就把反规范形状
掰回该色的 canonical 形状，则 docs/17–19/22 的“错形 100% 掰回”可能是**解码器伪影**，
而不是“色→形绑定学死”。

做法
----
对 mo2 真实渲染图（test_heldout / test_seen）：
    tok.encode(x) → (μ,σ,h) → scripts.sample.decode(..., 64) → SceneJudge 判级
分解 counter 物体 hue / shape / both，并对 test_seen 做 sanity（应≈1.0）。

判据（冻结）
------------
· heldout roundtrip both ≥ 0.90 → 干净（tokenizer 不构成天花板，G2 主要来自生成器）
· < 0.75 → 严重（先修 tokenizer/decoder，暂停一切架构分流）
· 0.75–0.90 → 灰区（报 ceiling，此后所有 G2 结论标注“含 tokenizer 误差”，并报 G2/ceiling）

产出：runs/p0/a0_roundtrip.json + runs/p0/a0_roundtrip_grid.png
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
from pi.models.func_tokenizer import FuncConfig, FuncTokenizer  # noqa: E402
from pi.utils.common import device, set_seed  # noqa: E402


def grid_coords(n, dev):
    ys, xs = torch.meshgrid(
        torch.linspace(-1, 1, n, device=dev),
        torch.linspace(-1, 1, n, device=dev),
        indexing="ij",
    )
    return torch.stack([xs, ys], dim=-1).reshape(-1, 2)   # (n*n,2) raster, x=col y=row


@torch.no_grad()
def roundtrip_imgs(tok, imgs_uint8, dev, size=64, batch=64):
    """encode→decode 真实图，返回 (N,size,size,3) float[0,1]。"""
    X = torch.from_numpy(np.asarray(imgs_uint8)).permute(0, 3, 1, 2).float().div(255.0)
    g = grid_coords(size, dev)[None]
    outs = []
    for s in range(0, len(X), batch):
        xb = X[s:s + batch].to(dev)
        mu, sigma, h, gate = tok.encode(xb)
        gg = g.expand(xb.shape[0], -1, -1)
        rgb, _ = tok.decode((mu, sigma, h), gg)
        rgb = rgb.clamp(0, 1).reshape(-1, size, size, 3)
        outs.append(rgb.cpu())
    return torch.cat(outs, 0).numpy()


def counter_decomp(judge_preds, labels, which, shapes_per_hue=2):
    """对 heldout 的 counter 物体分解 hue / shape / both，及 snap-to-canonical 率。"""
    can_shapes = {}
    for h, s in canonical_pairs(shapes_per_hue):
        can_shapes.setdefault(h, set()).add(s)
    cat = {"both_ok": 0, "hue_ok_shape_bad": 0, "shape_ok_hue_bad": 0, "both_bad": 0}
    snap = 0
    n = 0
    hue_ok = shape_ok = both = 0
    for i in range(len(labels)):
        lab = labels[i]
        w = int(which[i])
        if w == 0:
            th, ts = int(lab[0]), int(lab[1])
            ph, ps = judge_preds["left_hue"][i], judge_preds["left_shape"][i]
        else:
            th, ts = int(lab[2]), int(lab[3])
            ph, ps = judge_preds["right_hue"][i], judge_preds["right_shape"][i]
        ho = bool(ph == th)
        so = bool(ps == ts)
        hue_ok += int(ho)
        shape_ok += int(so)
        both += int(ho and so)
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

    return {
        "n": n,
        "hue_acc": frac(hue_ok, n),
        "shape_acc": frac(shape_ok, n),
        "paired_acc": frac(both, n),
        "cat_both_ok": frac(cat["both_ok"], n),
        "cat_hue_ok_shape_bad": frac(cat["hue_ok_shape_bad"], n),
        "cat_shape_ok_hue_bad": frac(cat["shape_ok_hue_bad"], n),
        "cat_both_bad": frac(cat["both_bad"], n),
        "snap_to_canonical_shape_rate": frac(snap, cat["hue_ok_shape_bad"])
        if cat["hue_ok_shape_bad"] else 0.0,
    }


def make_grid(orig_ho, rt_ho, labels, which, preds, path, n=10):
    try:
        from PIL import Image, ImageDraw
        rows = []
        for i in range(min(n, len(labels))):
            o = (np.clip(orig_ho[i], 0, 1) * 255).astype(np.uint8) if orig_ho[i].max() <= 1.5 \
                else orig_ho[i].astype(np.uint8)
            r = (np.clip(rt_ho[i], 0, 1) * 255).astype(np.uint8)
            lab = labels[i]
            w = int(which[i])
            tag = "L-counter" if w == 0 else "R-counter"
            if w == 0:
                ph, ps = preds["left_hue"][i], preds["left_shape"][i]
                th, ts = int(lab[0]), int(lab[1])
            else:
                ph, ps = preds["right_hue"][i], preds["right_shape"][i]
                th, ts = int(lab[2]), int(lab[3])
            txt = (f"[{i}] {tag} true(h={th},s={ts}) pred(h={ph},s={ps}) "
                   f"{'OK' if (ph==th and ps==ts) else 'X'}")
            rows.append((txt, o, r))
        cell, pad, tw = 80, 4, 420
        W = cell * 2 + pad * 3 + tw
        H = len(rows) * (cell + pad) + 20
        canvas = Image.new("RGB", (W, H), (255, 255, 255))
        dr = ImageDraw.Draw(canvas)
        dr.text((cell + pad, 2), "original (real render)", fill=(0, 0, 0))
        dr.text((cell * 2 + pad * 2, 2), "tokenizer roundtrip", fill=(0, 0, 0))
        for ri, (txt, o, r) in enumerate(rows):
            y = 20 + ri * (cell + pad)
            canvas.paste(Image.fromarray(o).resize((cell, cell), Image.NEAREST), (pad, y))
            canvas.paste(Image.fromarray(r).resize((cell, cell), Image.NEAREST), (cell + pad * 2, y))
            dr.text((cell * 2 + pad * 3 + 2, y + cell // 2 - 5), txt, fill=(0, 0, 0))
        canvas.save(path)
        print("saved", path)
    except Exception as e:
        print("grid 出图失败：", e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", type=str, default=r"D:\Pi\runs\tokenizer_mo2\tokenizer.pt")
    ap.add_argument("--prep", type=str, default=r"D:\Pi\data\prepared")
    ap.add_argument("--prefix", type=str, default="mo2")
    ap.add_argument("--outdir", type=str, default=r"D:\Pi\runs\p0")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    set_seed(0)
    dev = device()
    os.makedirs(args.outdir, exist_ok=True)
    print(f"device = {dev}")

    ck = torch.load(args.tokenizer, map_location="cpu", weights_only=False)
    fcfg = FuncConfig(**ck["cfg"])
    tok = FuncTokenizer(fcfg).to(dev)
    tok.load_state_dict(ck["model"])
    tok.eval()
    print(f"tokenizer loaded: n_slots={fcfg.n_slots} feat_dim={fcfg.feat_dim}")

    p = args.prefix
    seen = np.load(os.path.join(args.prep, f"{p}_test_seen_imgs.npy"))
    seen_lab = np.load(os.path.join(args.prep, f"{p}_test_seen_labels.npy"))
    ho = np.load(os.path.join(args.prep, f"{p}_test_heldout_imgs.npy"))
    ho_lab = np.load(os.path.join(args.prep, f"{p}_test_heldout_labels.npy"))
    which = np.load(os.path.join(args.prep, f"{p}_test_heldout_which.npy"))
    print(f"seen {seen.shape} heldout {ho.shape}")

    judge = SceneJudge(res=64)
    # 校准：真值图当查询
    cal_imgs = np.concatenate([seen, ho], 0)
    cal_lab = np.concatenate([seen_lab, ho_lab], 0)
    cal = judge.score(cal_imgs, cal_lab)
    print(f"[judge 校准] both={cal['both_acc']:.4f} left={cal['left_acc']:.4f} right={cal['right_acc']:.4f}")

    print("roundtrip seen ...")
    rt_seen = roundtrip_imgs(tok, seen, dev, 64, args.batch)
    sc_seen = judge.score(rt_seen, seen_lab)
    print("roundtrip heldout ...")
    rt_ho = roundtrip_imgs(tok, ho, dev, 64, args.batch)
    sc_ho = judge.score(rt_ho, ho_lab)

    seen_res = {"both": sc_seen["both_acc"], "left": sc_seen["left_acc"], "right": sc_seen["right_acc"],
                "left_hue": sc_seen["left_hue_acc"], "left_shape": sc_seen["left_shape_acc"],
                "right_hue": sc_seen["right_hue_acc"], "right_shape": sc_seen["right_shape_acc"]}
    ho_res = {"both": sc_ho["both_acc"], "left": sc_ho["left_acc"], "right": sc_ho["right_acc"]}
    decomp = counter_decomp(sc_ho["preds"], ho_lab, which)

    both_ho = float(sc_ho["both_acc"])
    if both_ho >= 0.90:
        verdict = "clean"
        note = "tokenizer 不构成天花板；G2 主要来自生成器侧。"
    elif both_ho < 0.75:
        verdict = "severe"
        note = "先修 tokenizer/decoder，暂停一切架构分流。"
    else:
        verdict = "gray"
        note = "报 ceiling；此后所有 G2 结论标注“含 tokenizer 误差”，并同时报告 G2/ceiling。"

    payload = {
        "meta": {
            "experiment": "A0 tokenizer roundtrip ceiling",
            "tokenizer": args.tokenizer,
            "prefix": p,
            "n_seen": int(len(seen)), "n_heldout": int(len(ho)),
            "judge_calibration": {"both": cal["both_acc"], "left": cal["left_acc"],
                                  "right": cal["right_acc"],
                                  "calibrated_ok": bool(cal["both_acc"] >= 0.99)},
            "protocol": "tok.encode -> decode(mu,sigma,h,64) -> SceneJudge; same renderer candidates",
        },
        "test_seen_roundtrip": seen_res,
        "test_heldout_roundtrip": ho_res,
        "heldout_counter_object_decomp": decomp,
        "criteria": {"clean_ge_0.90": bool(both_ho >= 0.90),
                     "severe_lt_0.75": bool(both_ho < 0.75),
                     "gray_0.75_0.90": bool(0.75 <= both_ho < 0.90)},
        "verdict": verdict,
        "note": note,
        "heldout_ceiling_both": both_ho,
    }
    jpath = os.path.join(args.outdir, "a0_roundtrip.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("JSON ->", jpath)

    make_grid(ho, rt_ho, ho_lab, which, sc_ho["preds"],
              os.path.join(args.outdir, "a0_roundtrip_grid.png"))

    print("\n" + "=" * 64)
    print("【A0 tokenizer 重建天花板】")
    print(f"  test_seen  roundtrip both = {seen_res['both']:.3f} (sanity, 应≈1.0)")
    print(f"  test_heldout roundtrip both = {ho_res['both']:.3f}")
    print(f"  counter 物体: hue={decomp['hue_acc']:.3f} shape={decomp['shape_acc']:.3f} "
          f"both={decomp['paired_acc']:.3f} snap={decomp['snap_to_canonical_shape_rate']:.3f}")
    print(f"  判据: clean>=0.90={both_ho>=0.90}  severe<0.75={both_ho<0.75}")
    print(f"  => VERDICT: {verdict}  ({note})")
    print("=" * 64)


if __name__ == "__main__":
    main()
