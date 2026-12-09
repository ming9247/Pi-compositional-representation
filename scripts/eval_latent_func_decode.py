"""方向二 PoC 解码评测（ComfyUI python，需 diffusers）：多变体并排对比。

用法：
  & "D:\\ComfyUI-aki-v1.4\\ComfyUI-aki-v1.4\\python\\python.exe" scripts\\eval_latent_func_decode.py ^
      --out D:\\Pi\\runs\\latent_func_gate --tags patch,func,func_k64_f6,func_k64_f16_x2,func_fine_e,func_fine_x2
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, r"D:\Pi")
from pi.models.vae_io import load_sd_vae  # noqa: E402


def to_nchw(a):
    return torch.from_numpy(np.asarray(a, dtype=np.float32))


@torch.no_grad()
def decode(vae, sf, z_scaled):
    return vae.decode(z_scaled / sf).sample.clamp(-1, 1)


def psnr(a, b):
    mse = torch.mean((a - b) ** 2).item()
    return 10.0 * np.log10(4.0 / max(mse, 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"D:\Pi\runs\latent_func_gate")
    ap.add_argument("--tags", default="patch,func")
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()
    tags = [t.strip() for t in args.tags.split(",") if t.strip()]

    man = json.load(open(os.path.join(r"D:\Pi\runs\real\qwen15k", "manifest.json"), encoding="utf-8"))
    cmean = torch.tensor(man["latent_channel_mean"]).view(1, 4, 1, 1)
    cstd = torch.tensor(man["latent_channel_std"]).view(1, 4, 1, 1)

    # 找一个存在的 dir 取 orig（各 dir 的 orig_val 相同）
    orig = None
    for t in tags:
        p = os.path.join(args.out, t, "orig_val.npy")
        if os.path.exists(p):
            orig = to_nchw(np.load(p)); break
    if orig is None:
        raise SystemExit("找不到任何 orig_val.npy")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae, sf = load_sd_vae(str(dev))
    print(f"dev={dev} sf={sf} tags={tags}", flush=True)

    n = min(args.n, orig.shape[0])
    denorm = lambda z: z * cstd + cmean
    orig_d = decode(vae, sf, denorm(orig[:n]).to(dev))

    results = {}
    decoded = {}
    for t in tags:
        p = os.path.join(args.out, t, "recon_val.npy")
        if not os.path.exists(p):
            print(f"[skip] {t} (no recon_val.npy)"); continue
        rec = to_nchw(np.load(p))[:n]
        d = decode(vae, sf, denorm(rec).to(dev))
        decoded[t] = d
        results[t] = float(np.mean([psnr(orig_d[i], d[i]) for i in range(n)]))
        print(f"  {t:16s} pixel_psnr_vs_orig = {results[t]:.3f}", flush=True)

    results["_manifest_vae_floor_psnr"] = man.get("recon_psnr_mean")
    json.dump(results, open(os.path.join(args.out, "decode_metrics_all.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("RESULT", json.dumps(results, ensure_ascii=False), flush=True)

    H, W = orig_d.shape[-2], orig_d.shape[-1]
    def to_img(t):
        return ((t.clamp(-1, 1) + 1) / 2).mul(255).byte().permute(1, 2, 0).cpu().numpy()

    cols = ["orig"] + list(decoded.keys())
    gap = 4
    canvas = Image.new("RGB", (W * len(cols) + gap * (len(cols) - 1), H * n + gap * (n - 1)), (20, 20, 20))
    for i in range(n):
        y = i * (H + gap)
        canvas.paste(Image.fromarray(to_img(orig_d[i])), (0, y))
        for c, t in enumerate(decoded.keys(), start=1):
            canvas.paste(Image.fromarray(to_img(decoded[t][i])), (c * (W + gap), y))
    outpng = os.path.join(args.out, "compare_all.png")
    canvas.save(outpng)
    print("saved", outpng, canvas.size, "列:", cols, flush=True)


if __name__ == "__main__":
    main()
