"""A 组评测：KID(KID-CLIP) + CLIP-score + 多样性（同 prompt 换 seed 的 CLIP 余弦距离）。

用 ComfyUI python 运行（需 diffusers 解 VAE + transformers CLIP）：
  D:\\ComfyUI-aki-v1.4\\ComfyUI-aki-v1.4\\python\\python.exe scripts\\eval_kid_clip.py ^
    --gen pi=D:\\Pi\\runs\\eval\\gen\\pi --gen dit=D:\\Pi\\runs\\eval\\gen\\dit ^
    --val_latents D:\\Pi\\runs\\real\\guofeng2430\\latents.npy ^
    --split_json D:\\Pi\\runs\\real\\guofeng2430\\split.json ^
    --out D:\\Pi\\runs\\eval\\metrics.json

说明（诚实标注口径）：
- 由于本机/云端不保证有 Inception 权重，KID 改用 **CLIP-L 图像特征** 上的多项式核 MMD（记作 KID-CLIP），
  与"生成分布 vs 留出真实分布"的初衷一致，但数值不可与标准 Inception-KID 直接跨论文比较。
- CLIP-score = 生成图 CLIP 图像特征 与 其 caption 的 CLIP 文本特征 的余弦。
- 多样性 = 同一 caption 不同 seed 生成图的 1 余弦 的均值（防"塌成一张脸"；用 CLIP 空间代理 LPIPS）。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pi.models.vae_io import load_sd_vae  # noqa: E402

CLIP_LOCAL = r"D:\Pi\.cache\clip-vit-large-patch14"


def to_tensor(img: Image.Image, size=224):
    img = img.convert("RGB").resize((size, size), Image.BICUBIC)
    a = np.asarray(img, dtype=np.float32) / 255.0
    a = (a - np.array([0.48145466, 0.4578275, 0.40821073])) / np.array([0.26862954, 0.26130258, 0.27577711])
    return torch.from_numpy(a).permute(2, 0, 1)


@torch.no_grad()
def clip_image_feats(model, imgs, dev, bs=32):
    outs = []
    for i in range(0, len(imgs), bs):
        batch = torch.stack([to_tensor(im) for im in imgs[i:i + bs]]).to(dev)
        f = model.get_image_features(pixel_values=batch)
        outs.append(f.float().cpu())
    return torch.cat(outs)


@torch.no_grad()
def clip_text_feats(model, caps, dev, bs=64):
    outs = []
    for i in range(0, len(caps), bs):
        tok = model.__class__  # placeholder
        tk = clip_tokenizer
        enc = tk(caps[i:i + bs], padding="max_length", truncation=True, max_length=77, return_tensors="pt").to(dev)
        f = model.get_text_features(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        outs.append(f.float().cpu())
    return torch.cat(outs)


def kid_mmd(x, y, degree=3):
    """多项式核 KID（unbiased）。x:(m,d) y:(n,d) torch float。"""
    d = x.shape[1]
    def kern(a, b):
        return (a @ b.t() / d + 1.0) ** degree
    m, n = x.shape[0], y.shape[0]
    kxx = kern(x, x); kyy = kern(y, y); kxy = kern(x, y)
    sx = (kxx.sum() - kxx.diag().sum()) / (m * (m - 1))
    sy = (kyy.sum() - kyy.diag().sum()) / (n * (n - 1))
    return float(sx + sy - 2 * kxy.mean())


@torch.no_grad()
def decode_val_images(val_latents, split_json, vae, sf, dev):
    man = json.load(open(os.path.join(os.path.dirname(val_latents), "manifest.json"), encoding="utf-8"))
    cmean = torch.tensor(man["latent_channel_mean"]).view(1, 4, 1, 1).to(dev)
    cstd = torch.tensor(man["latent_channel_std"]).view(1, 4, 1, 1).to(dev)
    Ld = torch.from_numpy(np.load(val_latents)).float()[torch.tensor(json.load(open(split_json))["val"])]
    imgs = []
    for i in range(0, Ld.shape[0], 8):
        lat = Ld[i:i + 8].to(dev)
        out = vae.decode((lat * cstd + cmean) / sf).sample.clamp(-1, 1)
        out = ((out + 1) / 2).clamp(0, 1).mul(255).byte().permute(0, 2, 3, 1).cpu().numpy()
        imgs += [Image.fromarray(x) for x in out]
        torch.cuda.empty_cache()
    return imgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", action="append", required=True, help="arm=dir（dir 含 meta.json 与 png）")
    ap.add_argument("--val_latents", default=r"D:\Pi\runs\real\guofeng2430\latents.npy")
    ap.add_argument("--split_json", default=r"D:\Pi\runs\real\guofeng2430\split.json")
    ap.add_argument("--clip_dir", default=CLIP_LOCAL)
    ap.add_argument("--out", default=r"D:\Pi\runs\eval\metrics.json")
    args = ap.parse_args()

    from transformers import CLIPModel, CLIPTokenizer
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip = CLIPModel.from_pretrained(args.clip_dir).to(dev).eval()
    global clip_tokenizer
    clip_tokenizer = CLIPTokenizer.from_pretrained(args.clip_dir)

    # 真实 val 图 + 特征
    vae, sf = load_sd_vae(str(dev))
    real_imgs = decode_val_images(args.val_latents, args.split_json, vae, sf, dev)
    del vae
    torch.cuda.empty_cache()
    real_feat = clip_image_feats(clip, real_imgs, dev)
    print(f"real val imgs {len(real_imgs)} feat {tuple(real_feat.shape)}", flush=True)

    results = {}
    for spec in args.gen:
        arm, gdir = spec.split("=", 1)
        meta = json.load(open(os.path.join(gdir, "meta.json"), encoding="utf-8"))
        imgs, caps = [], []
        for m in meta:
            p = os.path.join(gdir, m["file"])
            if not os.path.exists(p):
                continue
            imgs.append(Image.open(p)); caps.append(m["caption"])
        if not imgs:
            print(f"!! {arm}: no images"); continue
        gf = clip_image_feats(clip, imgs, dev)
        # KID vs real val
        kid = kid_mmd(gf.float(), real_feat.float())
        # CLIP-score
        uniq = sorted(set(caps))
        tf = clip_text_feats(clip, uniq, dev)
        idx = {c: i for i, c in enumerate(uniq)}
        gn = torch.nn.functional.normalize(gf.float(), dim=-1)
        tn = torch.nn.functional.normalize(tf.float(), dim=-1)
        cs = torch.tensor([float(gn[i] @ tn[idx[c]]) for i, c in enumerate(caps)])
        # diversity: same caption across seeds
        divs = []
        bycap = {}
        for i, c in enumerate(caps):
            bycap.setdefault(c, []).append(i)
        for c, ids in bycap.items():
            if len(ids) >= 2:
                v = gn[ids]
                sim = v @ v.t()
                iu = torch.triu_indices(len(ids), len(ids), offset=1)
                divs.append(float((1 - sim[iu[0], iu[1]]).mean()))
        results[arm] = {"n": len(imgs), "kid_clip": kid,
                        "clip_score": float(cs.mean()),
                        "diversity": float(np.mean(divs)) if divs else None,
                        "n_captions": len(bycap)}
        print(f"[{arm}] n={len(imgs)} KID={kid:.5f} CLIPscore={float(cs.mean()):.4f} "
              f"div={results[arm]['diversity']}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(results, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n| arm | n | KID↓ | CLIP↑ | diversity↑ |")
    print("|---|---|---|---|---|")
    for a, r in results.items():
        dv = f"{r['diversity']:.4f}" if r['diversity'] is not None else "-"
        print(f"| {a} | {r['n']} | {r['kid_clip']:.5f} | {r['clip_score']:.4f} | {dv} |")
    print("\nsaved", args.out)


if __name__ == "__main__":
    main()
