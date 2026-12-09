"""固定网格 + 每格 π 的"解码端"实验（带诊断器）。

目的：验证"把跨格融合/合并放到解码端"是否可行——
  · 基线：非重叠 64² 格，逐格光滑解码后硬拼（现有做法，有接缝/被切物体）。
  · 修复：重叠铺格（stride 32 / 16）+ 余弦窗加权融合 —— 让被某格切开的物体在
    相邻重叠格里"完整出现"，用跨格上下文把接缝和切口补回来（无需训练）。
  · 可选：conv refiner（--refiner，稍重，需训练）。

诊断器（scripts/diag_probe.py）全程打点：
  stage 统计(μ/σ/h、解码输出范围/NaN)、逐格 PSNR 热图、接缝扫描、分带保真、异常标记。

用法：
  & D:\\Pi\\.venv\\Scripts\\python.exe scripts\\exp_griddecode.py --mode localize --res 128
  & D:\\Pi\\.venv\\Scripts\\python.exe scripts\\exp_griddecode.py --mode full --res 128
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r"D:\Pi")
from pi.models.patch_ae import psnr  # noqa: E402
from pi.utils.common import device  # noqa: E402
from scripts.diag_probe import (  # noqa: E402
    Diag, band_psnr, hf_ratio, psnr_t, seam_scan, tile_psnr_map,
    save_tile_psnr_png, save_error_panel,
)
from scripts.tiled_tok import load_tok  # noqa: E402

PREP = r"D:\Pi\data\prepared"
OUT_DIR = r"D:\Pi\runs\griddecode_diag"
TOK = r"D:\Pi\runs\pi_transfer_diag\cropTok64\tokenizer.pt"


# ---------------------------------------------------------------- 工具
def to_t(x, dev):
    a = np.asarray(x)
    if a.max() > 1.5:
        a = a.astype(np.float32) / 255.0
    return torch.from_numpy(a).permute(0, 3, 1, 2).float().to(dev)


def tile_starts(n, tile, stride):
    s = list(range(0, n - tile + 1, stride))
    if not s or s[-1] != n - tile:
        s.append(n - tile)
    return sorted(set(s))


def make_window(tile, overlap, dev):
    """对称升余弦窗；overlap=0 → 全 1。floor 0.1 避免边缘 0 权重导致除零。"""
    if overlap <= 0:
        return torch.ones(tile, tile, device=dev)
    i = torch.arange(tile, device=dev).float()
    w1 = 0.1 + 0.9 * torch.sin(math.pi * (i + 0.5) / tile) ** 2
    return w1[:, None] * w1[None, :]


@torch.no_grad()
def decode_tiled(enc, dec, X, tile, stride, dev, diag: Diag | None = None, tag: str = "arm"):
    """X:(B,3,H,W) → rec:(B,3,H,W)。tile 固定 64²（tokenizer 输入尺寸）。"""
    B, _, H, W = X.shape
    ys = tile_starts(H, tile, stride)
    xs = tile_starts(W, tile, stride)
    tiles, meta = [], []
    for b in range(B):
        for y0 in ys:
            for x0 in xs:
                tiles.append(X[b, :, y0:y0 + tile, x0:x0 + tile])
                meta.append((b, y0, x0))
    tiles = torch.stack(tiles, 0)
    outs = []
    for i in range(0, tiles.shape[0], 256):
        tb = tiles[i:i + 256]
        tk = enc(tb)
        if diag is not None and i == 0:
            mu, sg, h = tk[..., :2], tk[..., 2:4], tk[..., 4:]
            diag.check_prims(tag + ".tokens", mu, sg, h)
            diag.check(tag + ".tokens.flat", tk)
        o = dec(tk).float()
        if diag is not None and i == 0:
            diag.check(tag + ".tile_out", o)
        outs.append(o)
    outs = torch.cat(outs, 0)

    w = make_window(tile, 0 if stride >= tile else tile - stride, dev)
    acc = torch.zeros_like(X)
    wsum = torch.zeros(B, 1, H, W, device=dev)
    for k, (b, y0, x0) in enumerate(meta):
        acc[b, :, y0:y0 + tile, x0:x0 + tile] += outs[k] * w[None]
        wsum[b, :, y0:y0 + tile, x0:x0 + tile] += w
    rec = (acc / wsum.clamp_min(1e-6)).clamp(0, 1)
    if diag is not None:
        diag.check(tag + ".rec", rec)
    return rec


# ---------------------------------------------------------------- 受控场景
def controlled_scenes(res, dev):
    from pi.data.multiobject_hard import render_objs
    cases = {
        "A_objects_inside_tiles": [(3, 2, 0.25, 0.30, 7), (5, 1, 0.75, 0.70, 7)],
        "B_object_straddle_x=64": [(3, 2, 0.50, 0.30, 9)],
        "C_object_straddle_y=64": [(5, 1, 0.30, 0.50, 9)],
        "D_object_straddle_center": [(2, 4, 0.50, 0.50, 11)],
    }
    return {k: render_objs(v, res) for k, v in cases.items()}


# ---------------------------------------------------------------- localize
def run_localize(args, enc, dec, dev):
    res = args.res
    diag = Diag("localize", OUT_DIR)
    scenes = controlled_scenes(res, dev)
    rows = []
    print(f"\n=== 受控场景逐格定位 (res={res}, 非重叠 64² baseline) ===")
    print(f"{'scene':28s} {'PSNR':>6s} {'HFerr':>6s} {'interior':>8s} {'seam':>6s} {'contrast':>8s}  tilePSNR(2x2)")
    for name, img in scenes.items():
        X = to_t(img[None], dev)
        rec = decode_tiled(enc, dec, X, 64, 64, dev, diag, tag=name)
        tgt = X
        p = psnr_t(rec, tgt); hf = hf_ratio(rec, tgt)
        ss = seam_scan(rec, tgt, res, 64, w=6)
        tmap = tile_psnr_map(rec, tgt, 64)
        rows.append(dict(scene=name, psnr=p, hf=hf, interior=ss["interior"],
                         seam=ss["seam_mean"], contrast=ss["seam_contrast"],
                         tile_psnr=tmap.tolist()))
        tm_str = " / ".join(f"{v:.1f}" for v in tmap.reshape(-1))
        print(f"{name:28s} {p:6.2f} {hf:6.2f} {ss['interior']:8.2f} {ss['seam_mean']:6.2f} {ss['seam_contrast']:8.2f}  [{tm_str}]")
        save_tile_psnr_png(tmap, os.path.join(OUT_DIR, f"tile_psnr_{name}.png"), title=name)
        # 误差面板：GT vs baseline
        save_error_panel(tgt[0], {"baseline(nonoverlap)": rec[0]},
                         os.path.join(OUT_DIR, f"err_{name}.png"), title=name)

    # 真实 val 场景：分带聚合 + 逐格分布
    val = np.load(os.path.join(PREP, f"mo2_{res}_val_imgs.npy"))[:args.n_eval]
    Xv = to_t(val, dev)
    recv = decode_tiled(enc, dec, Xv, 64, 64, dev, diag, tag="val")
    pv = psnr_t(recv, Xv); hfv = hf_ratio(recv, Xv)
    ssv = seam_scan(recv, Xv, res, 64, w=6)
    print(f"\n真实 val(n={len(val)}): PSNR={pv:.2f} HFerr={hfv:.2f} interior={ssv['interior']:.2f} seam={ssv['seam_mean']:.2f} contrast={ssv['seam_contrast']:.2f}")

    diag.event(kind="localize", res=res, rows=rows,
               val=dict(psnr=pv, hf=hfv, interior=ssv["interior"],
                        seam=ssv["seam_mean"], contrast=ssv["seam_contrast"]))
    print("\n" + diag.summary())
    diag.dump(os.path.join(OUT_DIR, f"localize_{res}.json"))


# ---------------------------------------------------------------- full compare
def run_full(args, enc, dec, dev):
    res = args.res
    diag = Diag("full", OUT_DIR)
    val = np.load(os.path.join(PREP, f"mo2_{res}_val_imgs.npy"))[:args.n_eval]
    X = to_t(val, dev)
    arms = {"baseline_nonoverlap": 64}
    for st in args.strides:
        if st < 64:
            arms[f"overlap_s{st}"] = st

    print(f"\n=== 解码端修复对比 (res={res}, n={len(val)}) ===")
    print(f"{'arm':22s} {'PSNR':>6s} {'HFerr':>6s} {'interior':>8s} {'seam':>6s} {'contrast':>8s}")
    res_rows, recs = [], {}
    for nm, st in arms.items():
        rec = decode_tiled(enc, dec, X, 64, st, dev, diag, tag=nm)
        recs[nm] = rec
        p = psnr_t(rec, X); hf = hf_ratio(rec, X); ss = seam_scan(rec, X, res, 64, w=6)
        res_rows.append(dict(arm=nm, stride=st, psnr=p, hf=hf,
                             interior=ss["interior"], seam=ss["seam_mean"],
                             contrast=ss["seam_contrast"]))
        print(f"{nm:22s} {p:6.2f} {hf:6.2f} {ss['interior']:8.2f} {ss['seam_mean']:6.2f} {ss['seam_contrast']:8.2f}")
    # 保存一张对比图（第一张 val）
    arms_imgs = {nm: rec[0] for nm, rec in recs.items()}
    save_error_panel(X[0], arms_imgs, os.path.join(OUT_DIR, f"compare_{res}.png"),
                     title=f"decode-side arms @ {res}")
    diag.event(kind="full", res=res, rows=res_rows)
    print("\n" + diag.summary())
    diag.dump(os.path.join(OUT_DIR, f"full_{res}.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["localize", "full"], default="localize")
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--tok", default=TOK)
    ap.add_argument("--tok_kind", choices=["func", "a2cb"], default="func")
    ap.add_argument("--strides", nargs="+", type=int, default=[32, 16])
    ap.add_argument("--n_eval", type=int, default=24)
    args = ap.parse_args()
    dev = device()
    enc, dec, KT, DIM = load_tok(args.tok, dev, args.tok_kind)
    print(f"tokenizer={args.tok} KT={KT} DIM={DIM} res={args.res} mode={args.mode}")
    if args.mode == "localize":
        run_localize(args, enc, dec, dev)
    else:
        run_full(args, enc, dec, dev)


if __name__ == "__main__":
    main()
