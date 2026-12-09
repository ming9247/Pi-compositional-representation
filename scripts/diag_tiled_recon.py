"""可行性验证：把大图切成若干 64² 网格，每格用 64² 的 π-T tokenizer 编解码后拼回，
看重建/roundtrip 能否回到"64² 原生保真"水平（单张 128²=27dB / 256²=19dB 的对比）。

用法： & D:\Pi\.venv\Scripts\python.exe scripts\diag_tiled_recon.py
"""
import json
import os
import sys

import argparse
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r"D:\Pi")
from pi.data.multiobject import SceneJudge  # noqa: E402
from pi.models.func_tokenizer import FuncConfig, FuncTokenizer  # noqa: E402
from pi.models.patch_ae import psnr  # noqa: E402
from pi.utils.common import device  # noqa: E402

PREP = r"D:\Pi\data\prepared"
TOK64 = r"D:\Pi\runs\tokenizer_mo2\tokenizer.pt"
PREFIX = {64: "mo2", 128: "mo2_128", 256: "mo2_256"}


def to_t(x, dev):
    a = np.asarray(x)
    if a.max() > 1.5:
        a = a.astype(np.float32) / 255.0
    return torch.from_numpy(a).permute(0, 3, 1, 2).float().to(dev)


def grid(n, dev):
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, n, device=dev), torch.linspace(-1, 1, n, device=dev), indexing="ij")
    return torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1)


def hf_ratio(rec, tgt):
    low = lambda z: F.avg_pool2d(z, 5, 1, 2)
    eh = (rec - low(rec)) - (tgt - low(tgt))
    return float((eh ** 2).mean() / ((tgt - low(tgt)) ** 2).mean().clamp_min(1e-8))


@torch.no_grad()
def main():
    dev = device()
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", default=TOK64)
    ap.add_argument("--tok_kind", choices=["func", "a2cb"], default="func")
    ap.add_argument("--out", default=r"D:\Pi\runs\pi_transfer_diag\tiled_recon.json")
    ap.add_argument("--res", nargs="+", type=int, default=[128, 256])
    args = ap.parse_args()
    from scripts.tiled_tok import load_tok
    enc, dec, KT, DIM = load_tok(args.tok, dev, args.tok_kind)

    rows = []
    print(f"{'res':>4} {'mode':10s} {'PSNR':>6s} {'HFerr':>6s} {'rt_seen':>7s} {'rt_G2':>6s} {'cntShape':>8s}")
    for res in args.res:
        pre = PREFIX[res]
        seen = np.load(os.path.join(PREP, f"{pre}_test_seen_imgs.npy"))
        seen_lab = np.load(os.path.join(PREP, f"{pre}_test_seen_labels.npy"))
        ho = np.load(os.path.join(PREP, f"{pre}_test_heldout_imgs.npy"))
        ho_lab = np.load(os.path.join(PREP, f"{pre}_test_heldout_labels.npy"))
        which = np.load(os.path.join(PREP, f"{pre}_test_heldout_which.npy"))
        judge = SceneJudge(res=res)
        nt = res // 64

        def tiled(x):
            X = to_t(x, dev); B, _, H, W = X.shape; nt = H // 64
            tiles, meta = [], []
            for bi in range(B):
                for r in range(nt):
                    for c in range(nt):
                        tiles.append(X[bi, :, r * 64:(r + 1) * 64, c * 64:(c + 1) * 64]); meta.append((bi, r, c))
            tiles = torch.stack(tiles, 0)
            outs = []
            for i in range(0, tiles.shape[0], 256):
                tb = tiles[i:i + 256]
                outs.append(dec(enc(tb)).float())
            outs = torch.cat(outs, 0)
            rec = torch.zeros_like(X)
            for k2, (bi, r, c) in enumerate(meta):
                rec[bi, :, r * 64:(r + 1) * 64, c * 64:(c + 1) * 64] = outs[k2]
            return rec

        rec_s = tiled(seen); rec_h = tiled(ho)
        ps = float(psnr(rec_s, to_t(seen, dev)))
        sc_s = judge.score(rec_s.permute(0, 2, 3, 1).cpu().numpy(), seen_lab)
        sc_h = judge.score(rec_h.permute(0, 2, 3, 1).cpu().numpy(), ho_lab)
        hue = shape = n = 0
        for i in range(len(ho_lab)):
            pr = sc_h["preds"]; j = int(which[i])
            if j == 0: th, ts, ph, psh = int(ho_lab[i][0]), int(ho_lab[i][1]), int(pr["left_hue"][i]), int(pr["left_shape"][i])
            else: th, ts, ph, psh = int(ho_lab[i][2]), int(ho_lab[i][3]), int(pr["right_hue"][i]), int(pr["right_shape"][i])
            hue += int(ph == th); shape += int(psh == ts); n += 1
        hf = hf_ratio(rec_s, to_t(seen, dev))
        rows.append(dict(res=res, psnr=ps, hf=hf, rt_seen=float(sc_s["both_acc"]), rt_G2=float(sc_h["both_acc"]),
                         cnt_shape=shape / n))
        print(f"{res:>4} {'tiled64':10s} {ps:6.2f} {hf:6.2f} {sc_s['both_acc']:>7.3f} {sc_h['both_acc']:>6.3f} {shape/n:>8.3f}")
    os.makedirs(r"D:\Pi\runs\pi_transfer_diag", exist_ok=True)
    json.dump(rows, open(args.out, "w"), ensure_ascii=False, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
