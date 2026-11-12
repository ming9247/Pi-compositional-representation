"""B2 T-Patch 生成器训练：在 T-Patch 卷积 AE 的 64×10 latent token 上训练同一个 MMDiT-Micro。

与 scripts/train_gen_mo.py 完全相同的生成器/超参/数据/文本，唯一差别：
  · 表征换成 T-Patch AE 的 (64 token × 10 维)（`prim_dim=10, n_slots=64`）；
  · 用 AE.encode 得到潜变量，而非 FuncTokenizer。
产出 runs/gen_mo2_tpatch_s{seed}/gen.pt（含 stats / ae 路径，供 eval 用）。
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
from pi.data.multiobject import MultiObjectDataset, build_mo_vocab, render_text_mo  # noqa: E402
from pi.models.dit import DiTConfig, MMDiTMicro  # noqa: E402
from pi.models.patch_ae import PatchAE, PatchAEConfig  # noqa: E402
from pi.models.text_encoder import TextEncoder  # noqa: E402
from pi.utils.common import EMA, device, save_ckpt, set_seed  # noqa: E402


def render_batch(labels, vocab, omit_prob, text_drop, rng):
    ids, msks = [], []
    for lab in labels:
        if text_drop > 0 and rng.random() < text_drop:
            text = "a shape"
        else:
            text = render_text_mo(lab, omit_prob, rng)
        i, m = vocab.encode(text)
        ids.append(i); msks.append(m)
    return np.asarray(ids, dtype=np.int64), np.asarray(msks, dtype=bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=22000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--text_len", type=int, default=24)
    ap.add_argument("--text_width", type=int, default=192)
    ap.add_argument("--text_depth", type=int, default=3)
    ap.add_argument("--ae", type=str, default=r"D:\Pi\runs\tokenizer_patch_mo2\patch_ae.pt")
    ap.add_argument("--out", type=str, default=r"D:\Pi\runs\gen_mo2_tpatch_s0")
    ap.add_argument("--omit_prob", type=float, default=0.0)
    ap.add_argument("--text_drop", type=float, default=0.1)
    ap.add_argument("--prep", type=str, default=r"D:\Pi\data\prepared")
    ap.add_argument("--prefix", type=str, default="mo2")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)
    dev = device()
    tr_i = np.load(os.path.join(args.prep, f"{args.prefix}_train_imgs.npy"))
    tr_l = np.load(os.path.join(args.prep, f"{args.prefix}_train_labels.npy"))
    vocab = build_mo_vocab()
    ds = MultiObjectDataset(tr_i, tr_l, vocab, omit_prob=args.omit_prob, train=True, seed=args.seed)
    print(f"train images = {len(ds)}  device = {dev}  vocab = {len(vocab)}  seed={args.seed}")

    # 载入 AE 并离线编码
    ack = torch.load(args.ae, map_location="cpu", weights_only=False)
    acfg = PatchAEConfig(**ack["cfg"])
    ae = PatchAE(acfg).to(dev); ae.load_state_dict(ack["model"]); ae.eval()
    for p in ae.parameters():
        p.requires_grad_(False)
    mu_s, sd_s = ack["stats"]

    def encode_all(dataset):
        zs, labs = [], []
        dl = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
        with torch.no_grad():
            for x, _, _, lab in dl:
                tok = ae.encode(x.to(dev)).cpu()     # (B,64,10)
                zs.append(tok); labs.append(lab)
        return torch.cat(zs), torch.cat(labs)

    Z, LAB = encode_all(ds)
    print("latent", tuple(Z.shape), "mean", round(Z.mean().item(), 4), "std", round(Z.std().item(), 4))
    mu_s = mu_s if isinstance(mu_s, torch.Tensor) else torch.tensor(mu_s)
    sd_s = sd_s if isinstance(sd_s, torch.Tensor) else torch.tensor(sd_s)
    print("per-dim std:", sd_s.numpy().round(3))

    dcfg = DiTConfig(width=args.width, depth=args.depth, heads=args.heads, n_slots=Z.shape[1],
                     prim_dim=Z.shape[-1], text_len=args.text_len, text_width=args.text_width,
                     text_depth=args.text_depth, vocab_size=len(vocab))
    tenc = TextEncoder(len(vocab), max_len=args.text_len, width=args.text_width,
                       depth=args.text_depth, heads=args.heads)
    model = MMDiTMicro(dcfg, tenc).to(dev)
    print(f"generator params = {sum(p.numel() for p in model.parameters())/1e6:.2f}M  "
          f"n_slots={dcfg.n_slots} prim_dim={dcfg.prim_dim}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01,
                            fused=(dev.type == "cuda"))
    ema = EMA(model, decay=0.9995)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    Zd = Z.to(dev); mu_s_d = mu_s.to(dev); sd_s_d = sd_s.to(dev)
    LAB_np = LAB.numpy()
    text_rng = np.random.default_rng(args.seed + 12345)

    step = 0; t0 = time.time(); loss_acc = 0.0; loss_n = 0
    while step < args.steps:
        perm = torch.randperm(Z.shape[0])
        for b0 in range(0, Z.shape[0] - args.batch + 1, args.batch):
            if step >= args.steps:
                break
            idx = perm[b0:b0 + args.batch]
            z1 = ((Zd[idx] - mu_s_d) / sd_s_d).float()
            b = z1.shape[0]
            ids_np, msk_np = render_batch(LAB_np[idx.numpy()], vocab, args.omit_prob, args.text_drop, text_rng)
            ids = torch.from_numpy(ids_np).to(dev); msk = torch.from_numpy(msk_np).to(dev)
            z0 = torch.randn_like(z1)
            t = torch.sigmoid(torch.randn(b, device=dev) * 1.0).clamp(1e-3, 1 - 1e-3)
            tt = t[:, None, None]
            zt = (1 - tt) * z0 + tt * z1
            target = z1 - z0
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                v = model(zt, t, ids, msk)
                loss = F.mse_loss(v.float(), target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); ema.update(model); sched.step()
            step += 1
            loss_acc += float(loss.item()); loss_n += 1
            if step % 500 == 0 or step == 1:
                el = time.time() - t0
                print(f"step {step:6d}/{args.steps} loss {loss_acc/max(loss_n,1):.4f} "
                      f"{el:.0f}s ({step/el:.2f} it/s)", flush=True)
                loss_acc = 0.0; loss_n = 0

    os.makedirs(args.out, exist_ok=True)
    save_ckpt(os.path.join(args.out, "gen.pt"), model, ema=ema, step=step,
              extra={"dcfg": dcfg.__dict__, "vocab": vocab.itos, "stats": (mu_s, sd_s),
                     "ae": args.ae, "ae_cfg": acfg.__dict__, "args": vars(args),
                     "repr": "tpatch_patch_ae_8x8x10"})
    print("saved", os.path.join(args.out, "gen.pt"))


if __name__ == "__main__":
    main()
