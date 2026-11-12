"""v3 采样：三臂真实文本条件采样 + SD-VAE 解码 + 横向对比网格。

与 train_v2_fast.py 的流匹配约定一致：z1=latent, z0=noise, zt=(1-t)z0+t z1, 模型预测 v≈z1-z0，
采样 z += v/steps，t 从 0→1。文本用冻结 CLIP-L（本地 .cache），**纯条件采样（cfg=1.0）**，
因为训练未做 null 文本丢弃，CFG guidance 无校准。

用 **ComfyUI python** 运行（需要 diffusers 解码 + transformers CLIP）：
  D:\ComfyUI-aki-v1.4\ComfyUI-aki-v1.4\python\python.exe scripts\sample_v3.py ^
    --ckpt pi=D:\Pi\runs\cloud\pi\model.pt ^
    --ckpt dit=D:\Pi\runs\cloud\dit\model.pt ^
    --ckpt mmdit=D:\Pi\runs\cloud\mmdit\model.pt ^
    --caption "there is a woman that is standing in the middle of a forest, traditional Chinese guofeng style, intricate hanfu, highly detailed" ^
    --n 6 --steps 40 --seed 0 --out D:\Pi\runs\compare\step80k
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import torch
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pi.models.arms_v2 import ArmConfig, build_arm  # noqa: E402
from pi.models.latent_patch import unpatchify  # noqa: E402
from pi.models.text_encoder_clip import FrozenCLIPText  # noqa: E402
from pi.models.vae_io import load_sd_vae  # noqa: E402

CLIP_LOCAL = r"D:\Pi\.cache\clip-vit-large-patch14"


def load_arm(ckpt_path, dev):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ArmConfig(**ck["cfg"])
    arm = ck.get("args", {}).get("arm", "pi")
    model = build_arm(arm, cfg).to(dev).eval()
    model.load_state_dict(ck["model"])
    return arm, cfg, model, ck


@torch.no_grad()
def gen(model, cfg, txt, mask, n, steps, seed, dev):
    g = torch.Generator(device=dev).manual_seed(seed)
    z = torch.randn(n, cfg.n_tokens, cfg.token_dim, device=dev, generator=g)
    for i in range(steps):
        t = torch.full((n,), i / steps, device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            v = model(z, t, txt, text_mask=mask)
        z = z + v.float() / steps
    return unpatchify(z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True, help="arm=path，可多次")
    ap.add_argument("--caption", action="append", required=True, help="可多次，每条一行")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=r"D:\Pi\runs\compare\out")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    pairs = []
    for spec in args.ckpt:
        arm, path = spec.split("=", 1)
        pairs.append((arm, path))

    cliper = FrozenCLIPText(local_path=CLIP_LOCAL, device=str(dev))
    caps = args.caption
    emb, pooled, mask = cliper.encode(caps)  # (C,77,768),(C,768),(C,77)

    vae, sf = load_sd_vae(str(dev))

    arm_imgs = {}  # arm -> list over captions of (n,H,W,3) uint8 tensors
    for arm, path in pairs:
        a_arm, cfg, model, ck = load_arm(path, dev)
        print("loaded", arm, "ckpt_arm=", a_arm, "params=%.2fM" %
              (sum(p.numel() for p in model.parameters()) / 1e6),
              "step=", ck.get("steps_done"), flush=True)
        imgs = []
        for ci, cap in enumerate(caps):
            # same seed across arms -> identical noise, fair comparison
            lat = gen(model, cfg, emb[ci:ci + 1].expand(args.n, -1, -1),
                      mask[ci:ci + 1].expand(args.n, -1), args.n, args.steps, args.seed, dev)
            cmean = torch.tensor(ck["data_manifest"]["latent_channel_mean"]).view(1, 4, 1, 1).to(dev)
            cstd = torch.tensor(ck["data_manifest"]["latent_channel_std"]).view(1, 4, 1, 1).to(dev)
            with torch.no_grad():
                out = vae.decode(((lat * cstd + cmean) / sf)).sample.clamp(-1, 1)
            out = ((out + 1) / 2).clamp(0, 1).mul(255).byte().permute(0, 2, 3, 1).cpu()  # (n,H,W,3)
            imgs.append(out)
            for j in range(args.n):
                Image.fromarray(out[j].numpy()).save(
                    os.path.join(args.out, "%s_c%d_%02d.png" % (arm, ci, j)))
        arm_imgs[arm] = imgs
        # per-arm grid: rows=captions, cols=n
        H, W = imgs[0].shape[1], imgs[0].shape[2]
        grid = Image.new("RGB", (args.n * W, len(caps) * H))
        for ci in range(len(caps)):
            for j in range(args.n):
                grid.paste(Image.fromarray(imgs[ci][j].numpy()), (j * W, ci * H))
        grid.save(os.path.join(args.out, "%s_grid.png" % arm))
        print("saved", os.path.join(args.out, "%s_grid.png" % arm), grid.size, flush=True)

    # combined comparison: for caption 0 -> stack arms vertically with labels
    arms = [a for a, _ in pairs]
    if arms:
        H, W = arm_imgs[arms[0]][0].shape[1], arm_imgs[arms[0]][0].shape[2]
        lab_h = 22
        comp = Image.new("RGB", (args.n * W, len(arms) * (H + lab_h)), (255, 255, 255))
        d = ImageDraw.Draw(comp)
        for r, arm in enumerate(arms):
            y = r * (H + lab_h)
            d.text((4, y + 4), "%s  (caption[0])" % arm, fill=(0, 0, 0))
            for j in range(args.n):
                comp.paste(Image.fromarray(arm_imgs[arm][0][j].numpy()), (j * W, y + lab_h))
        cp = os.path.join(args.out, "compare_caption0.png")
        comp.save(cp)
        print("saved", cp, comp.size, flush=True)
    print("DONE sample_v3")


if __name__ == "__main__":
    main()
