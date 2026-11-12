"""v2 采样：支持 CFG（文本条件 vs 无条件）与无 VAE 的 token 直出（冒烟）。

本地（无 CLIP）用 --text_mode none/rand；云端文本用 --caption + --cfg>1。
需要 diffusers 解码 ⇒ 用 ComfyUI python。

    $CP sample_v2.py --ckpt runs/.../model.pt --n 16 --steps 50 --out runs/.../samples

CFG 仅在 ckpt 记录为 clip 且提供 --caption 时启用；否则退化为无条件。
"""

from __future__ import annotations

import argparse
import json
import math
import os

import torch
from PIL import Image

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pi.models.arms_v2 import ArmConfig, build_arm
from pi.models.latent_patch import unpatchify


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--arm", default="")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--cfg", type=float, default=0.0)
    ap.add_argument("--caption", default="")
    ap.add_argument("--clip_model", default="openai/clip-vit-large-patch14")
    ap.add_argument("--clip_path", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ArmConfig(**ck["cfg"])
    cargs = ck.get("args", {})
    arm = args.arm or cargs.get("arm", "pi")
    model = build_arm(arm, cfg).to(dev).eval()
    model.load_state_dict(ck["model"])
    man = ck.get("data_manifest", {})
    outdir = args.out or os.path.join(os.path.dirname(args.ckpt), "samples")
    os.makedirs(outdir, exist_ok=True)
    print(f"ckpt={args.ckpt} arm={arm} steps={ck.get('steps_done')} n={args.n} cfg={args.cfg}")

    n = args.n
    # ---- 文本 ----
    txt_c = txt_u = None
    mask_c = mask_u = None
    if cargs.get("text_mode") == "clip" and args.caption:
        from pi.models.text_encoder_clip import FrozenCLIPText
        cliper = FrozenCLIPText(model_name=args.clip_model, local_path=args.clip_path or None, device=str(dev))
        e_c, _, m_c = cliper.encode([args.caption] * n)
        e_u, _, m_u = cliper.encode([""] * n)
        txt_c, mask_c = e_c, m_c
        txt_u, mask_u = e_u, m_u
    else:
        z = torch.zeros(n, cfg.text_len, cfg.text_dim, device=dev)
        txt_c = txt_u = z

    # ---- 采样 ----
    z = torch.randn(n, cfg.n_tokens, cfg.token_dim, device=dev)
    use_cfg = bool(args.cfg and args.cfg > 0 and txt_c is not txt_u)
    # 推理提速①：CFG 把条件/无条件拼成一个 batch 前向（原本每步 2 次前向）
    # 推理提速②：bf16 autocast
    with torch.no_grad():
        for i in range(args.steps):
            t = torch.full((n,), i / args.steps, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                if use_cfg:
                    z2 = torch.cat([z, z], 0)
                    t2 = torch.cat([t, t], 0)
                    txt2 = torch.cat([txt_c, txt_u], 0)
                    m2 = torch.cat([mask_c, mask_u], 0) if mask_c is not None else None
                    vv = model(z2, t2, txt2, text_mask=m2)
                    v_c, v_u = vv.chunk(2, 0)
                    v = v_u + args.cfg * (v_c - v_u)
                else:
                    v = model(z, t, txt_c, text_mask=mask_c)
            z = z + v.float() / args.steps
        lat = unpatchify(z)

    # ---- 解码（需 diffusers）----
    if man.get("synthetic") or "latent_channel_mean" not in man:
        print("synthetic ckpt: 跳过 VAE 解码，保存末帧 latent 统计")
        print("latent", tuple(lat.shape), "mean", float(lat.mean()), "std", float(lat.std()))
        return

    from pi.models.vae_io import load_sd_vae
    vae, sf = load_sd_vae(str(dev))
    cmean = torch.tensor(man["latent_channel_mean"]).view(1, 4, 1, 1).to(dev)
    cstd = torch.tensor(man["latent_channel_std"]).view(1, 4, 1, 1).to(dev)
    with torch.no_grad():
        imgs = vae.decode(((lat * cstd + cmean) / sf)).sample.clamp(-1, 1)
    imgs = ((imgs + 1) / 2).clamp(0, 1).cpu()

    cols = min(4, n); rows = math.ceil(n / cols)
    H, W = imgs.shape[2], imgs.shape[3]
    grid = Image.new("RGB", (cols * W, rows * H))
    for i in range(n):
        im = Image.fromarray((imgs[i].permute(1, 2, 0).numpy() * 255).astype("uint8"))
        grid.paste(im, ((i % cols) * W, (i // cols) * H))
    gp = os.path.join(outdir, "grid.png"); grid.save(gp)
    print("saved", gp, grid.size)


if __name__ == "__main__":
    main()
