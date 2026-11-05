"""在函数基元空间里做流匹配（Rectified Flow）——生成 π。

流程
----
1. 用训练好的 T-Func tokenizer 把训练图像编码成基元集合 → 扁平潜变量 z ∈ R^{K×20}
2. 逐维标准化
3. 在 z 上做流匹配：z_t = (1-t)z_0 + t z_1，回归速度场 v(z_t, t | c)
4. 采样：从噪声积分到数据，再交给坐标解码器渲染成像素

这一步就是"生成一个新的图像函数 π_new"：不是生成 patch，而是生成一组基元，
基元定义了整张图的颜色场。
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, r"D:\Pi")
from pi.data.shapes3d import ShapesConfig, ShapesSubset, build_default_vocab
from pi.models.func_tokenizer import FuncConfig, FuncTokenizer
from pi.models.dit import DiTConfig, MMDiTMicro
from pi.models.text_encoder import TextEncoder
from pi.utils.common import EMA, device, save_ckpt, set_seed


def pack(mu, sigma, h):
    return torch.cat([mu, sigma, h], dim=-1)  # (B,K,2+2+d_h)


def unpack(z, feat_dim=16):
    mu = z[..., 0:2]
    sigma = z[..., 2:4]
    h = z[..., 4:4 + feat_dim]
    return mu, sigma, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--k_max", type=int, default=32)
    ap.add_argument("--tokenizer", type=str, default=r"D:\Pi\runs\tokenizer\tokenizer.pt")
    ap.add_argument("--out", type=str, default=r"D:\Pi\runs\gen")
    ap.add_argument("--eval_every", type=int, default=2000)
    args = ap.parse_args()

    set_seed(args.seed)
    dev = device()
    cfg = ShapesConfig(subset_size=args.n, seed=args.seed)
    ds = ShapesSubset(cfg, train=True)
    val = ShapesSubset(cfg, train=False)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True,
                                     num_workers=0)
    print(f"train images = {len(ds)}  device = {dev}")

    # ---- 加载 tokenizer 并离线编码 -------------------------------------
    ck = torch.load(args.tokenizer, map_location="cpu", weights_only=False)
    fcfg = FuncConfig(**ck["cfg"])
    tok = FuncTokenizer(fcfg).to(dev)
    tok.load_state_dict(ck["model"])
    tok.eval()
    for p in tok.parameters():
        p.requires_grad_(False)

    def encode_all(dataset):
        zs, texts, masks = [], [], []
        dl2 = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
        with torch.no_grad():
            for x, ids, m, _ in dl2:
                mu, sigma, h, _ = tok.encode(x.to(dev))
                zs.append(pack(mu, sigma, h).cpu())
                texts.append(ids)
                masks.append(m)
        return torch.cat(zs), torch.cat(texts), torch.cat(masks)

    Z, IDS, MSK = encode_all(ds)
    Zv, IDSv, MSKv = encode_all(val)
    print("latent", Z.shape, "mean", Z.mean().item(), "std", Z.std().item())

    mu_s = Z.mean(dim=(0, 1))                      # (20,)
    sd_s = Z.std(dim=(0, 1)).clamp_min(1e-4)
    print("per-dim std:", sd_s.numpy().round(3))

    # ---- 模型 ----------------------------------------------------------
    vocab = build_default_vocab()
    dcfg = DiTConfig(width=args.width, depth=args.depth, n_slots=args.k_max,
                     prim_dim=Z.shape[-1], text_len=24, text_width=192, text_depth=3,
                     vocab_size=len(vocab))
    tenc = TextEncoder(len(vocab), max_len=24, width=192, depth=3, heads=4)
    model = MMDiTMicro(dcfg, tenc).to(dev)
    print(f"generator params = {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01,
                            fused=(dev.type == "cuda"))
    ema = EMA(model, decay=0.9995)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    Zd = Z.to(dev)
    mu_s_d = mu_s.to(dev)
    sd_s_d = sd_s.to(dev)

    def sample_text(batch, idx_pool=None):
        i = torch.randint(0, IDS.shape[0], (batch,), device="cpu")
        return IDS[i].to(dev), MSK[i].to(dev)

    step = 0
    t0 = time.time()
    while step < args.steps:
        perm = torch.randperm(Z.shape[0])
        for b0 in range(0, Z.shape[0] - args.batch + 1, args.batch):
            if step >= args.steps:
                break
            idx = perm[b0:b0 + args.batch]
            z1 = ((Zd[idx] - mu_s_d) / sd_s_d).float()
            ids = IDS[idx].to(dev)
            msk = MSK[idx].to(dev)
            b = z1.shape[0]

            z0 = torch.randn_like(z1)
            # logit-normal 时间步采样（扩散/流匹配的标准做法）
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
            opt.step()
            ema.update(model)
            sched.step()
            step += 1

            if step % 200 == 0 or step == 1:
                el = time.time() - t0
                print(f"step {step:6d}/{args.steps}  loss {loss.item():.4f}  "
                      f"{el:.0f}s  ({step/el:.2f} it/s)  lr {sched.get_last_lr()[0]:.2e}")

    os.makedirs(args.out, exist_ok=True)
    save_ckpt(os.path.join(args.out, "gen.pt"), model, ema=ema, step=step,
              extra={"dcfg": dcfg.__dict__, "vocab": vocab.itos, "stats": (mu_s, sd_s),
                     "fcfg": fcfg.__dict__, "args": vars(args)})
    print("saved", os.path.join(args.out, "gen.pt"))


if __name__ == "__main__":
    main()
