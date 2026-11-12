"""临时原型：验证 C1(单物体居中) / C2(3 物体) 的渲染，并检查已有 tokenizer_mo2 /
tokenizer_patch_mo2 对这两类场景的重建保真（决定是否需要为任务重训表征）。

仅用于设计决策，不产出正式数据。
"""
from __future__ import annotations
import sys, os
import numpy as np
import torch

sys.path.insert(0, r"D:\Pi")
from pi.data.multiobject import (MO_HUE_RGB, MO_ORIENT, MO_BG, MO_GRAD_AMP, MO_CY,
                                 background_map, _object_mask_at)
from pi.data.synthetic import _shade
from pi.models.func_tokenizer import FuncConfig, FuncTokenizer
from pi.models.patch_ae import PatchAE, PatchAEConfig

RES = 64


def draw_object(img, hue, shape, size, cx, cy, res=RES):
    mask, nx, depth = _object_mask_at(int(shape), int(size), MO_ORIENT, cx * res, cy * res, res)
    base = MO_HUE_RGB[int(hue)]
    shaded = _shade(base[None, None, :], 0.0)
    shaded = shaded * (0.65 + 0.35 * depth)[..., None]
    img[mask] = shaded[mask]


def render_objs(objs, res=RES, rng=None):
    rng = rng or np.random.default_rng(0)
    img = background_map(res).copy()
    for (hue, shape, size, cx, cy) in objs[::-1]:
        draw_object(img, hue, shape, size, cx, cy, res)
    img = img + rng.normal(0, 0.005, img.shape).astype(np.float32)
    return np.clip(img, 0, 1)


def grid_coords(n, dev):
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, n, device=dev),
                            torch.linspace(-1, 1, n, device=dev), indexing="ij")
    return torch.stack([xs, ys], dim=-1).reshape(-1, 2)


@torch.no_grad()
def tok_roundtrip(tok, imgs, dev):
    x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float().to(dev)
    mu, sigma, h, _ = tok.encode(x)
    g = grid_coords(RES, dev)[None].expand(x.shape[0], -1, -1)
    rgb, _ = tok.decode((mu, sigma, h), g, None)
    n = x.shape[0]
    return rgb.clamp(0, 1).reshape(n, RES, RES, 3).float().cpu().numpy()


def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return 10 * np.log10(1.0 / max(mse, 1e-12))


def make_scenes(kind, n=24, seed=0):
    rng = np.random.default_rng(seed)
    imgs, labs = [], []
    for _ in range(n):
        if kind == "C1":   # 单物体居中
            hue = int(rng.integers(0, 10)); shape = int(rng.integers(0, 4))
            objs = [(hue, shape, 7, 0.50, MO_CY)]
            labs.append((hue, shape))
        else:              # C2 三物体
            objs = []
            for cx in (0.17, 0.50, 0.83):
                hue = int(rng.integers(0, 10)); shape = int(rng.integers(0, 4))
                objs.append((hue, shape, 5, cx, MO_CY))
            labs.append(tuple(sum([(h, s) for h, s, *_ in objs], ())))
        imgs.append(render_objs(objs, RES, rng))
    return np.stack(imgs), labs


def save_pairs(name, orig, recon, path):
    from PIL import Image
    rows = []
    for i in range(min(8, len(orig))):
        o = (np.clip(orig[i], 0, 1) * 255).astype(np.uint8)
        r = (np.clip(recon[i], 0, 1) * 255).astype(np.uint8)
        rows.append(np.concatenate([o, np.full((RES, 3, 3), 255, np.uint8), r], axis=1))
    Image.fromarray(np.concatenate(rows, 0)).save(path)
    print("saved", path)


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("dev", dev)
    tck = torch.load(r"D:\Pi\runs\tokenizer_mo2\tokenizer.pt", map_location="cpu", weights_only=False)
    tok = FuncTokenizer(FuncConfig(**tck["cfg"])).to(dev); tok.load_state_dict(tck["model"]); tok.eval()
    ack = torch.load(r"D:\Pi\runs\tokenizer_patch_mo2\patch_ae.pt", map_location="cpu", weights_only=False)
    ae = PatchAE(PatchAEConfig(**ack["cfg"])).to(dev); ae.load_state_dict(ack["model"]); ae.eval()

    for kind in ("C1", "C2"):
        imgs, labs = make_scenes(kind, n=24, seed=0)
        rec_pi = tok_roundtrip(tok, imgs, dev)
        with torch.no_grad():
            x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float().to(dev)
            rec_ae = ae(x).permute(0, 2, 3, 1).float().cpu().numpy()
        print(f"[{kind}] π tokenizer_mo2 PSNR={psnr(imgs, rec_pi):.2f} dB   "
              f"patch_mo2 PSNR={psnr(imgs, rec_ae):.2f} dB")
        save_pairs(kind, imgs, rec_pi, rf"D:\Pi\runs\_proto_{kind}_pi.png")
        save_pairs(kind, imgs, rec_ae, rf"D:\Pi\runs\_proto_{kind}_patch.png")


if __name__ == "__main__":
    main()
