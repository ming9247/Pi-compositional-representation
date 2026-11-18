"""诊断：文本交叉注意力里，padding token 吃掉了多少注意力质量。

背景：qwen15k 的 text_emb.npz 里 caption 平均只有 15.4 个有效 token（含 SOT/EOT），
77 个里 80% 是 padding。但 pi/models/arms_v2.py 的 CrossAttn / DiTBlock 从不接收
text_mask（DiTBackbone.forward 收下 text_mask 后完全没用）。本脚本只读权重，
量一下真实 checkpoint 的 cross-attn 有多少概率质量落在 padding 上。

用法：python runs/_diag_next/probe_text_attn.py [ckpt] [--n 16]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from pi.models.arms_v2 import ArmConfig, build_arm  # noqa: E402


def build_from_ckpt(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    import dataclasses
    fields = {f.name for f in dataclasses.fields(ArmConfig)}
    cfg = ArmConfig(**{k: v for k, v in ck["cfg"].items() if k in fields})
    for k, v in ck["cfg"].items():
        if k not in fields:
            setattr(cfg, k, v)
    arm = (ck.get("args") or {}).get("arm", "pi")
    model = build_arm(arm, cfg).to(dev).eval()
    model.load_state_dict(ck["model"])
    return arm, cfg, model, ck


@torch.no_grad()
def attn_mass(m, x, ctx, h):
    """复算 CrossAttn 的 softmax 权重，返回每个 query 在 pad 位置的注意力质量。"""
    b, n, c = x.shape
    q = m.q(x).view(b, n, h, c // h).transpose(1, 2)
    k, _v = m.kv(ctx).chunk(2, dim=-1)
    mm = ctx.shape[1]
    k = k.view(b, mm, h, c // h).transpose(1, 2)
    logits = (q @ k.transpose(-1, -2)) * (c // h) ** -0.5   # (b,h,n,mm)
    p = logits.softmax(-1)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", default=r"runs/genfloor/dit_base_s0/model_best.pt")
    ap.add_argument("--npz", default=r"runs/real/qwen15k/text_emb.npz")
    ap.add_argument("--n", type=int, default=16)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arm, cfg, model, ck = build_from_ckpt(args.ckpt, dev)
    print(f"ckpt={args.ckpt} arm={arm} params={sum(p.numel() for p in model.parameters())/1e6:.1f}M "
          f"step={ck.get('steps_done')}")

    z = np.load(args.npz)
    emb = torch.from_numpy(z["emb"][: args.n]).to(dev).float()
    mask = torch.from_numpy(z["mask"][: args.n]).to(dev).bool()
    L = emb.shape[1]
    valid = mask.sum(1).float()
    print(f"有效 token: mean {valid.mean():.1f} / {L}  (padding 占比 {100*(1-mask.float().mean()):.1f}%)")

    g = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn(args.n, cfg.n_tokens, cfg.token_dim, generator=g).to(dev)
    t = torch.rand(args.n, generator=g).to(dev)

    # 找到第一个带 cross_attn 的 block，抓它实际收到的 x / ctx
    cap = {}
    blk = model.blocks[0]
    if not hasattr(blk, "cross_attn"):
        print("该臂没有 CrossAttn，跳过")
        return

    def hook_x(mod, inp, out):
        cap.setdefault("h", []).append(inp[0].detach())

    hd = blk.nx.register_forward_hook(hook_x)
    _ = model(x, t, emb)
    hd.remove()
    hx = cap["h"][0].float()
    ctx = model.text_proj(emb).float()
    heads = blk.cross_attn.h
    p = attn_mass(blk.cross_attn, hx, ctx, heads)          # (b,h,n,L)
    pad = (~mask).float()                                   # (b,L)
    pad_mass = (p * pad[:, None, None, :]).sum(-1)          # (b,h,n)
    valid_n = mask.float().sum(1).clamp_min(1)              # (b,)
    # 归一化：每 token 平均分到的质量 → 与实际"按 token 数比例"比较
    pad_frac_uniform = pad.sum(1) / L
    print(f"\nblock0 cross-attn, 平均每 query 落在 padding 上的质量：{pad_mass.mean():.3f}")
    print(f"若注意力完全均匀，应为：{pad_frac_uniform.mean():.3f}")
    print(f"相对放大倍数：{float(pad_mass.mean()/pad_frac_uniform.mean()):.2f}x")
    # 每个 head 单独看
    print("per-head pad mass:", [round(float(v), 3) for v in pad_mass.mean(dim=(0, 2))])

    # 如果按 mask 归一化（正确做法），有效 token 的平均权重会放大多少
    eff = (p * mask[:, None, None, :]).sum(-1) / valid_n[:, None, None]
    print(f"\n正确做法（mask 后）每个有效 token 的平均权重：{float(eff.mean()):.4f}")
    print(f"现状每个有效 token 的平均权重：{float(((p*mask[:,None,None,:]).sum(-1)/valid_n[:,None,None]).mean()):.4f}"
          f"（注意：现状是 pad 抢走了质量，所以有效 token 权重被压到 {float(eff.mean()):.4f} 以下是关键）")

    # 更直接：有效 token 拿到的总质量
    valid_mass = (p * mask[:, None, None, :]).sum(-1)
    print(f"\n有效 token 拿到的总注意力质量：{float(valid_mass.mean()):.3f} （理想=1.0）")


if __name__ == "__main__":
    main()
