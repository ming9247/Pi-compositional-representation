"""固定网格 + 每格 π 的"接缝"探针：物体跨 64² 格边界 vs 落在格内时，
铺图(tile-64² cropTok)重建在边界带 vs 内部带的误差。验证"每格独立 π"的边界不连续问题。
"""
import sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, r"D:\Pi")
from pi.data.multiobject_hard import render_objs  # noqa: E402
from scripts.tiled_tok import load_tok  # noqa: E402
from pi.utils.common import device  # noqa: E402

RES = 128; TOK = r"D:\Pi\runs\pi_transfer_diag\cropTok64\tokenizer.pt"


@torch.no_grad()
def tiled_recon(enc, dec, img):
    X = torch.from_numpy(img[None]).permute(0, 3, 1, 2).float().to(dev)  # (1,3,128,128)
    rec = torch.zeros_like(X)
    for r in range(2):
        for c in range(2):
            tile = X[:, :, r*64:(r+1)*64, c*64:(c+1)*64]
            rec[:, :, r*64:(r+1)*64, c*64:(c+1)*64] = dec(enc(tile))
    return rec.clamp(0, 1)


def band_err(rec, tgt, x0, x1):
    e = (rec - tgt) ** 2
    band = e[:, :, :, x0:x1].mean().item()
    from math import log10
    return 10 * log10(1.0 / max(band, 1e-12))


def main():
    global dev
    dev = device()
    enc, dec, KT, DIM = load_tok(TOK, dev, "func")
    cases = {
        "object_INSIDE_left_tile (cx=0.23)": [(3, 2, 0.23, 0.60, 7)],
        "object_ON_boundary x=64 (cx=0.50)": [(3, 2, 0.50, 0.60, 7)],
    }
    for name, objs in cases.items():
        img = render_objs(objs, RES)                     # (128,128,3) float
        rec = tiled_recon(enc, dec, img)
        tgt = torch.from_numpy(img[None]).permute(0, 3, 1, 2).float().to(dev)
        full = (rec - tgt) ** 2
        from math import log10
        psnr = 10 * log10(1.0 / max(full.mean().item(), 1e-12))
        # boundary band around x=64 vs interior band
        bend = band_err(rec, tgt, 56, 72)
        inner = band_err(rec, tgt, 8, 40)
        print(f"{name:38s} PSNR={psnr:5.2f}dB  boundaryBand(x56-72)={bend:5.2f}dB  interiorBand(x8-40)={inner:5.2f}dB")


if __name__ == "__main__":
    main()
