"""多物体绑定任务：训练 B0 生成器（MMDiT-Micro，22000 步，batch64，lr2e-4）。

与 scripts/train_gen.py 完全相同的架构/超参（width256/depth8/heads4/K32/prim_dim20/
text_width192/text_depth3），只改三处：
  · 数据换成 MultiObjectDataset（data/prepared/mo_*.npy）
  · 词表换成 build_mo_vocab()（多物体文本）
  · 文本用 render_text_mo（"a red cube and a blue sphere"）

B0 配置：omit_prob=0.0（全条件）、text_drop=0.1（CFG 无条件分支）。
产出 runs/gen_mo_b0/gen.pt。

用法::

    & $py scripts\\train_gen_mo.py
    # 可选：--steps 22000 --batch 64 --lr 2e-4 --tokenizer ...\\tokenizer.pt --out ...\\gen_mo_b0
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
from pi.data.multiobject import (  # noqa: E402
    MultiObjectDataset, build_mo_vocab, render_text_mo,
)
from pi.data.shapes3d import HUE_NAMES, SHAPE_NAMES  # noqa: E402
from pi.models.dit import DiTConfig, MMDiTMicro  # noqa: E402
from pi.models.func_tokenizer import FuncConfig, FuncTokenizer  # noqa: E402
from pi.models.text_encoder import TextEncoder  # noqa: E402
from pi.utils.common import EMA, device, save_ckpt, set_seed  # noqa: E402

PREP = r"D:\Pi\data\prepared"


def pack(mu, sigma, h):
    return torch.cat([mu, sigma, h], dim=-1)


def _phrase_keepshape(h, s, omit_prob, rng):
    """只对颜色词可省略；**形状词永不省略**。"""
    words = []
    if rng.random() >= omit_prob:
        words.append(HUE_NAMES[int(h)])
    words.append(SHAPE_NAMES[int(s)])          # 形状词恒定出现
    return "a " + " ".join(words)


def render_text_keepshape(lab, omit_prob, rng):
    """条件分离文本：a [hue?] shape and a [hue?] shape（形状词永不省略）。"""
    lab = np.asarray(lab).ravel()
    return (_phrase_keepshape(lab[0], lab[1], omit_prob, rng) + " and "
            + _phrase_keepshape(lab[2], lab[3], omit_prob, rng))


def render_batch(labels, vocab, omit_prob, text_drop, rng, omit_mode="all"):
    """按当前 omit_prob / text_drop / omit_mode 为一小批样本现场渲染文本并编码。labels: (B,6)。"""
    ids, msks = [], []
    for lab in labels:
        if text_drop > 0 and rng.random() < text_drop:
            text = "a shape"
        elif omit_mode == "keep_shape":
            text = render_text_keepshape(lab, omit_prob, rng)
        else:
            text = render_text_mo(lab, omit_prob, rng)
        i, m = vocab.encode(text)
        ids.append(i)
        msks.append(m)
    return np.asarray(ids, dtype=np.int64), np.asarray(msks, dtype=bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=22000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--k_max", type=int, default=32)
    ap.add_argument("--text_len", type=int, default=24)
    ap.add_argument("--text_width", type=int, default=192)
    ap.add_argument("--text_depth", type=int, default=3)
    ap.add_argument("--tokenizer", type=str, default=r"D:\Pi\runs\tokenizer_mo\tokenizer.pt")
    ap.add_argument("--out", type=str, default=r"D:\Pi\runs\gen_mo_b0")
    ap.add_argument("--omit_prob", type=float, default=0.0)
    ap.add_argument("--omit_mode", type=str, default="all", choices=["all", "keep_shape"],
                    help="all=每个属性词独立省略；keep_shape=只省略颜色词、形状词永不省略")
    ap.add_argument("--text_drop", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prep", type=str, default=PREP)
    ap.add_argument("--prefix", type=str, default="mo", help="数据文件名前缀（mo / mo2）")
    args = ap.parse_args()

    set_seed(args.seed)
    dev = device()
    tr_i = np.load(os.path.join(args.prep, f"{args.prefix}_train_imgs.npy"))
    tr_l = np.load(os.path.join(args.prep, f"{args.prefix}_train_labels.npy"))
    vocab = build_mo_vocab()
    ds = MultiObjectDataset(tr_i, tr_l, vocab, omit_prob=args.omit_prob, train=True, seed=args.seed)
    print(f"train images = {len(ds)}  device = {dev}  vocab = {len(vocab)}  "
          f"omit_prob = {args.omit_prob}  omit_mode = {args.omit_mode}  text_drop = {args.text_drop}")

    # ---- 加载 tokenizer 并离线编码 ----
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
    print("latent", tuple(Z.shape), "mean", round(Z.mean().item(), 4), "std", round(Z.std().item(), 4))
    mu_s = Z.mean(dim=(0, 1))
    sd_s = Z.std(dim=(0, 1)).clamp_min(1e-4)
    print("per-dim std:", sd_s.numpy().round(3))

    # ---- 模型 ----
    dcfg = DiTConfig(width=args.width, depth=args.depth, heads=args.heads, n_slots=args.k_max,
                     prim_dim=Z.shape[-1], text_len=args.text_len, text_width=args.text_width,
                     text_depth=args.text_depth, vocab_size=len(vocab))
    tenc = TextEncoder(len(vocab), max_len=args.text_len, width=args.text_width,
                       depth=args.text_depth, heads=args.heads)
    model = MMDiTMicro(dcfg, tenc).to(dev)
    print(f"generator params = {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01,
                            fused=(dev.type == "cuda"))
    ema = EMA(model, decay=0.9995)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    Zd = Z.to(dev)
    mu_s_d = mu_s.to(dev)
    sd_s_d = sd_s.to(dev)
    LAB_np = LAB.numpy()
    text_rng = np.random.default_rng(args.seed + 12345)

    def make_texts(idx):
        return render_batch(LAB_np[idx.numpy()], vocab, args.omit_prob, args.text_drop,
                            text_rng, omit_mode=args.omit_mode)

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

            ids_np, msk_np = make_texts(idx)
            ids = torch.from_numpy(ids_np).to(dev)
            msk = torch.from_numpy(msk_np).to(dev)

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

    os.makedirs(args.out, exist_ok=True)
    save_ckpt(os.path.join(args.out, "gen.pt"), model, ema=ema, step=step,
              extra={"dcfg": dcfg.__dict__, "vocab": vocab.itos, "stats": (mu_s, sd_s),
                     "fcfg": fcfg.__dict__, "args": vars(args)})
    print("saved", os.path.join(args.out, "gen.pt"))


if __name__ == "__main__":
    main()
