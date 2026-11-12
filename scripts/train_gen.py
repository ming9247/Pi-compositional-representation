"""在函数基元空间里做流匹配（Rectified Flow）——生成 π。

流程
----
1. 用训练好的 T-Func tokenizer 把训练图像编码成基元集合 → 扁平潜变量 z ∈ R^{K×20}
2. 逐维标准化
3. 在 z 上做流匹配：z_t = (1-t)z_0 + t z_1，回归速度场 v(z_t, t | c)
4. 采样：从噪声积分到数据，再交给坐标解码器渲染成像素

v0.5 新增（部分条件训练）
------------------------
`--omit_prob 0.3`：**每一步**重新为每张图随机省略 30% 的因子词。
关键点是"每步重采样"而不是"每图固定一个文本"：
- 同一张图在不同步会拿到不同的省略组合（有时给颜色、有时不给朝向……）
- 模型因此学到"只给部分因子时仍要生成合法图像"，这是"文本 = 求交算子"的前提。
`--text_drop 0.1`：以一定概率把整条文本替换成 `a shape`（训练真正的无条件分支），
让 CFG（classifier-free guidance）的 uncond 分支不再是分布外的字符串。

这一步就是"生成一个新的图像函数 π_new"：不是生成 patch，而是生成一组基元，
基元定义了整张图的颜色场。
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
from pi.data.shapes3d import (
    ShapesConfig, ShapesSubset, build_default_vocab, factor_dict, render_text,
)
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


def render_batch(labels, vocab, omit_prob, text_drop, rng):
    """按当前 omit_prob / text_drop 为一小批样本**现场**渲染文本并编码。

    labels: (B,6) numpy int
    """
    ids, msks = [], []
    for lab in labels:
        if text_drop > 0 and rng.random() < text_drop:
            text = "a shape"
        else:
            text = render_text(factor_dict(lab), omit_prob, rng)
        i, m = vocab.encode(text)
        ids.append(i)
        msks.append(m)
    return np.asarray(ids, dtype=np.int64), np.asarray(msks, dtype=bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pool_seed", type=int, default=-1,
                    help="数据池代号（= ShapesConfig.seed）。默认与 --seed 相同。"
                         "归因实验用：--seed 固定模型初始化，--pool_seed 选数据池。")
    ap.add_argument("--preset", type=str, default="",
                    help="A 类留出实验：预置 h5 行号池的 .npy 路径（如 runs/heldout/"
                         "train_idx_38400_holdout.npy）。给定后跳过随机抽取，直接用该池训练。")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--k_max", type=int, default=32)
    ap.add_argument("--tokenizer", type=str, default=r"D:\Pi\runs\tokenizer\tokenizer.pt")
    ap.add_argument("--out", type=str, default=r"D:\Pi\runs\gen")
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--omit_prob", type=float, default=0.0,
                    help="每步为每个因子独立省略词的概率（部分条件训练）。0=全条件基线")
    ap.add_argument("--text_drop", type=float, default=0.0,
                    help="整条文本替换为 a shape 的概率（训练 CFG 无条件分支）")
    ap.add_argument("--sample_text_every", type=int, default=1,
                    help="每多少步重新采样一次文本（1=每步都重采样，推荐）")
    ap.add_argument("--weight_decay", type=float, default=0.01,
                    help="AdamW weight_decay（默认 0.01 = 旧硬编码值，行为不变）")
    ap.add_argument("--dropout", type=float, default=0.0,
                    help="DiT Block 内 attn/mlp 输出 dropout 概率（0=旧行为，严格等价）")
    ap.add_argument("--ema_decay", type=float, default=0.9995,
                    help="EMA 衰减（默认 0.9995 = 旧硬编码值）")
    ap.add_argument("--save_every", type=int, default=0,
                    help=">0 时每 N 步额外存 gen_step{N}.pt（含同一 EMA/extra 结构）；"
                         "0=只存最终 gen.pt（旧行为）")
    args = ap.parse_args()

    set_seed(args.seed)
    dev = device()
    pool_seed = args.seed if args.pool_seed < 0 else args.pool_seed
    cfg = ShapesConfig(subset_size=args.n, seed=pool_seed)
    if args.preset:
        import numpy as _np
        cfg.preset_indices = _np.load(args.preset)
        print(f"[preset] 使用预置数据池 {args.preset}（{len(cfg.preset_indices)} 行）")
    ds = ShapesSubset(cfg, train=True, split="train", omit_prob=args.omit_prob)
    print(f"train images = {len(ds)}  device = {dev}  init_seed = {args.seed}  "
          f"pool_seed = {pool_seed}  omit_prob = {args.omit_prob}  "
          f"text_drop = {args.text_drop}")

    # ---- 加载 tokenizer 并离线编码（只编码图像，文本在训练循环里现渲染） ----
    ck = torch.load(args.tokenizer, map_location="cpu", weights_only=False)
    fcfg = FuncConfig(**ck["cfg"])
    tok = FuncTokenizer(fcfg).to(dev)
    tok.load_state_dict(ck["model"])
    tok.eval()
    for p in tok.parameters():
        p.requires_grad_(False)

    def encode_all(dataset):
        zs, labs = [], []
        dl2 = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
        with torch.no_grad():
            for x, _, _, lab in dl2:
                mu, sigma, h, _ = tok.encode(x.to(dev))
                zs.append(pack(mu, sigma, h).cpu())
                labs.append(lab)
        return torch.cat(zs), torch.cat(labs)

    Z, LAB = encode_all(ds)
    print("latent", Z.shape, "mean", Z.mean().item(), "std", Z.std().item())

    mu_s = Z.mean(dim=(0, 1))                      # (20,)
    sd_s = Z.std(dim=(0, 1)).clamp_min(1e-4)
    print("per-dim std:", sd_s.numpy().round(3))

    # ---- 模型 ----------------------------------------------------------
    vocab = build_default_vocab()
    dcfg = DiTConfig(width=args.width, depth=args.depth, n_slots=args.k_max,
                     prim_dim=Z.shape[-1], text_len=24, text_width=192, text_depth=3,
                     vocab_size=len(vocab), dropout=args.dropout)
    tenc = TextEncoder(len(vocab), max_len=24, width=192, depth=3, heads=4)
    model = MMDiTMicro(dcfg, tenc).to(dev)
    print(f"generator params = {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
                            fused=(dev.type == "cuda"))
    ema = EMA(model, decay=args.ema_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    Zd = Z.to(dev)
    mu_s_d = mu_s.to(dev)
    sd_s_d = sd_s.to(dev)
    LAB_np = LAB.numpy()

    # 文本重采样用的 RNG。固定种子，但每次运行序列不同 → 省略模式会变化
    text_rng = np.random.default_rng(args.seed + 12345)

    # 预先构建一批"训练用文本"，每 sample_text_every 步换一批（默认每步换）
    def make_texts(idx):
        return render_batch(LAB_np[idx.numpy()], vocab, args.omit_prob,
                            args.text_drop, text_rng)

    # 缓存当前批次的文本，避免每步都渲染（对 batch=64 其实无所谓，但省一点）
    text_cache = {}
    cache_step = -1

    # ---- checkpoint 保存（最终 + 可选中途）：同一 EMA/extra 结构 ----
    os.makedirs(args.out, exist_ok=True)
    ckpt_extra = {"dcfg": dcfg.__dict__, "vocab": vocab.itos, "stats": (mu_s, sd_s),
                  "fcfg": fcfg.__dict__, "args": vars(args)}

    def save_at(path, step_now):
        save_ckpt(path, model, ema=ema, step=step_now, extra=ckpt_extra)
        print("saved", path)

    step = 0
    t0 = time.time()
    loss_acc = 0.0
    loss_n = 0
    while step < args.steps:
        perm = torch.randperm(Z.shape[0])
        for b0 in range(0, Z.shape[0] - args.batch + 1, args.batch):
            if step >= args.steps:
                break
            idx = perm[b0:b0 + args.batch]
            z1 = ((Zd[idx] - mu_s_d) / sd_s_d).float()
            b = z1.shape[0]

            if args.sample_text_every <= 1:
                ids_np, msk_np = make_texts(idx)
                ids = torch.from_numpy(ids_np).to(dev)
                msk = torch.from_numpy(msk_np).to(dev)
            else:
                key = tuple(idx.tolist())
                if (step // args.sample_text_every) != cache_step:
                    cache_step = step // args.sample_text_every
                    text_cache = {}
                if key not in text_cache:
                    text_cache[key] = make_texts(idx)
                ids_np, msk_np = text_cache[key]
                ids = torch.from_numpy(ids_np).to(dev)
                msk = torch.from_numpy(msk_np).to(dev)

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
            loss_acc += float(loss.item())
            loss_n += 1

            if step % 200 == 0 or step == 1:
                el = time.time() - t0
                print(f"step {step:6d}/{args.steps}  loss {loss_acc/max(loss_n,1):.4f}  "
                      f"{el:.0f}s  ({step/el:.2f} it/s)  lr {sched.get_last_lr()[0]:.2e}")
                loss_acc = 0.0
                loss_n = 0

            # 每 N 步额外存一个中间 ckpt（含同一 EMA/extra 结构）；末步由最终 gen.pt 覆盖，不重复存
            if args.save_every > 0 and step % args.save_every == 0 and step < args.steps:
                save_at(os.path.join(args.out, f"gen_step{step}.pt"), step)

    save_at(os.path.join(args.out, "gen.pt"), step)


if __name__ == "__main__":
    main()
