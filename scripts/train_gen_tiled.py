"""Tiled-π + Transformer：把 128² 图切成 2×2 个 64² tile，每 tile 用 64² π-T 编码成 32 基元，
拼成 128 个 token 的序列，用 MMDiT（transformer 自注意力跨 tile）做 flow-matching 生成。
训练：scripts/train_gen_tiled.py；评测：scripts/eval_tiled.py。
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r"D:\Pi")
from pi.data.multiobject import build_mo_vocab, render_text_mo  # noqa: E402
from pi.models.dit import DiTConfig, MMDiTMicro  # noqa: E402
from pi.models.func_tokenizer import FuncConfig, FuncTokenizer  # noqa: E402
from pi.models.text_encoder import TextEncoder  # noqa: E402
from pi.utils.common import EMA, device, save_ckpt, set_seed  # noqa: E402

PREP = r"D:\Pi\data\prepared"


def grid64(dev):
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, 64, device=dev), torch.linspace(-1, 1, 64, device=dev), indexing="ij")
    return torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1)


@torch.no_grad()
def encode_tiled(enc, X, nt, KT):
    """X (B,3,res,res) -> Z (B, nt*nt*KT, D)"""
    B = X.shape[0]
    tiles = []
    for bi in range(B):
        for r in range(nt):
            for c in range(nt):
                tiles.append(X[bi:bi + 1, :, r * 64:(r + 1) * 64, c * 64:(c + 1) * 64])
    Xt = torch.cat(tiles, 0)
    tk = enc(Xt)
    return tk.reshape(B, nt * nt * KT, tk.shape[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="mo2_128")
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--tile", type=int, default=64)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--tok_kind", choices=["func", "a2cb"], default="func")
    ap.add_argument("--steps", type=int, default=22000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=2000)
    args = ap.parse_args()
    set_seed(args.seed); dev = device(); os.makedirs(args.out, exist_ok=True)
    nt = args.res // args.tile

    from scripts.tiled_tok import load_tok
    enc, dec, KT, DIM = load_tok(args.tokenizer, dev, args.tok_kind)
    g = grid64(dev)

    imgs = np.load(os.path.join(PREP, f"{args.prefix}_train_imgs.npy"))
    labs = np.load(os.path.join(PREP, f"{args.prefix}_train_labels.npy"))
    X = torch.from_numpy(imgs.astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(dev)
    # encode in chunks
    Zs = []
    for i in range(0, X.shape[0], 32):
        Zs.append(encode_tiled(enc, X[i:i + 32], nt, KT).cpu())
    Z = torch.cat(Zs, 0).float()
    print(f"tiled tokens {tuple(Z.shape)}  nt={nt} tile={args.tile}", flush=True)
    mu_s = Z.mean(dim=(0, 1)); sd_s = Z.std(dim=(0, 1)).clamp_min(1e-4)

    vocab = build_mo_vocab()
    dcfg = DiTConfig(width=args.width, depth=args.depth, heads=args.heads, n_slots=Z.shape[1],
                     prim_dim=Z.shape[2], text_len=24, text_width=192, text_depth=3, vocab_size=len(vocab))
    tenc = TextEncoder(len(vocab), max_len=24, width=192, depth=3, heads=args.heads)
    model = MMDiTMicro(dcfg, tenc).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=(dev.type == "cuda"))
    ema = EMA(model, decay=0.9995); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    Zd = Z.to(dev); LAB = labs
    text_rng = np.random.default_rng(args.seed + 1)

    def batch_text(idx):
        ids, msks = [], []
        for lab in LAB[idx]:
            t = render_text_mo(lab, 0.0, text_rng)
            i, m = vocab.encode(t); ids.append(i); msks.append(m)
        return torch.tensor(np.array(ids, np.int64), device=dev), torch.tensor(np.array(msks, bool), device=dev)

    step = 0; t0 = time.time(); acc = 0; n = 0
    while step < args.steps:
        perm = torch.randperm(Z.shape[0])
        for b0 in range(0, Z.shape[0] - args.batch + 1, args.batch):
            if step >= args.steps: break
            idx = perm[b0:b0 + args.batch]
            z1 = ((Zd[idx] - mu_s.view(1, 1, -1).to(dev)) / sd_s.view(1, 1, -1).to(dev)).float()
            b = z1.shape[0]
            ids, msks = batch_text(idx.numpy())
            z0 = torch.randn_like(z1)
            t = torch.sigmoid(torch.randn(b, device=dev)).clamp(1e-3, 1 - 1e-3)
            zt = (1 - t[:, None, None]) * z0 + t[:, None, None] * z1
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                v = model(zt, t, ids, msks)
                loss = F.mse_loss(v.float(), (z1 - z0))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); ema.update(model); sched.step()
            step += 1; acc += float(loss.item()); n += 1
            if step % args.log_every == 0 or step == 1:
                print(f"step {step}/{args.steps} flow {acc/n:.4f} {time.time()-t0:.0f}s", flush=True); acc = 0; n = 0
    save_ckpt(os.path.join(args.out, "gen.pt"), model, ema=ema, step=step,
              extra={"dcfg": dcfg.__dict__, "vocab": vocab.itos, "stats": (mu_s, sd_s),
                     "tokenizer": args.tokenizer, "res": args.res, "tile": args.tile, "nt": nt,
                     "tok_kind": args.tok_kind, "KT": KT, "args": vars(args), "repr": "tiled_pi"})
    print("saved", os.path.join(args.out, "gen.pt"))


if __name__ == "__main__":
    main()
