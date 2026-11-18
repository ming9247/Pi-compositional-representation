"""预计算 DINOv2-base CLS 特征，供 REPA 对齐训练用。

输入：runs/real/qwen15k/images_256.npy  (15000,256,256,3) uint8
输出：runs/real/qwen15k/dino_feat_dinov2base.npy  (15000,768) float16（CLS，ImageNet 归一化，resize 224）
      行序与 images_256 / split_v2 / latents 一致（全局 0..14999）。

用法：
  D:\\Pi\\.venv\\Scripts\\python.exe scripts\\precompute_dino_feat.py
"""
from __future__ import annotations
import argparse, os, sys
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DINO_LOCAL = r"D:\Pi\.cache\hf\hub\models--facebook--dinov2-base\snapshots\f9e44c814b77203eaa57a6bdbbd535f21ede1415"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=os.path.join(ROOT, "runs/real/qwen15k/images_256.npy"))
    ap.add_argument("--out", default=os.path.join(ROOT, "runs/real/qwen15k/dino_feat_dinov2base.npy"))
    ap.add_argument("--dino_path", default=DINO_LOCAL)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    from transformers import Dinov2Model
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Dinov2Model.from_pretrained(args.dino_path).to(dev).eval()
    mean, std = MEAN.to(dev), STD.to(dev)

    imgs = np.load(args.images, mmap_mode="r")
    N = int(imgs.shape[0])
    print(f"images {imgs.shape} dtype {imgs.dtype} -> N={N}", flush=True)
    feats = np.empty((N, 768), dtype=np.float16)
    with torch.no_grad():
        for s in range(0, N, args.batch):
            b = np.asarray(imgs[s:s + args.batch])                      # (B,256,256,3) uint8
            x = torch.from_numpy(b).to(dev).permute(0, 3, 1, 2).float() / 255.0
            x = F.interpolate(x, size=(224, 224), mode="bicubic", antialias=True)
            x = (x - mean) / std
            out = model(pixel_values=x).last_hidden_state[:, 0]         # CLS (B,768)
            feats[s:s + len(b)] = out.float().cpu().numpy().astype(np.float16)
            if (s // args.batch) % 20 == 0:
                print(f"  {s}/{N}", flush=True)
    np.save(args.out, feats)
    print(f"saved {args.out} {feats.shape} {feats.dtype}", flush=True)


if __name__ == "__main__":
    main()
