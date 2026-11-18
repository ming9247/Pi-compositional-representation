"""Re-check the legacy guofeng 500-image VAE PSNR (23.19 dB, docs/31) if files still exist.

The old runs/real/guofeng/manifest.json stores paths as mojibake (created with a
legacy encoding bug), so paths are resolved by basename against D:\\图片\\古风.
Computes the same first-16 mean as the old script and, if resolvable, the 500 mean.
Writes runs/c2_go_no_go/guofeng_recheck.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
from PIL import Image

ROOT = r"D:\Pi"
sys.path.insert(0, ROOT)
from pi.data.real_images import list_images, load_image_tensor  # noqa: E402
from pi.models.vae_io import load_sd_vae  # noqa: E402

OLD_MANIFEST = os.path.join(ROOT, "runs", "real", "guofeng", "manifest.json")
FOLDER = r"D:\图片\古风"
OUT = os.path.join(ROOT, "runs", "c2_go_no_go", "guofeng_recheck.json")


def basename(p: str) -> str:
    return p.replace("/", "\\").rsplit("\\", 1)[-1]


@torch.no_grad()
def run(vae, sf, paths: list[str], device: str, batch: int = 16) -> dict:
    psnrs = []
    for i in range(0, len(paths), batch):
        x = torch.stack([load_image_tensor(p, 256) for p in paths[i:i + batch]]).to(device)
        x = x * 2 - 1
        z = vae.encode(x).latent_dist.mode() * sf
        rec = vae.decode(z / sf).sample.clamp(-1, 1)
        mse = torch.mean((rec - x) ** 2, dim=(1, 2, 3))
        psnrs.extend([float(v) for v in (10.0 * torch.log10(4.0 / mse)).tolist()])
    a = np.array(psnrs, dtype=np.float64)
    return {"n": len(a), "mean": float(a.mean()), "median": float(np.median(a)),
            "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "min": float(a.min()), "max": float(a.max())}


def main() -> None:
    raw = open(OLD_MANIFEST, "rb").read().decode("utf-8")
    old = json.loads(raw)
    old_paths = list(old["paths"])
    index: dict[str, list[str]] = {}
    for p in list_images(FOLDER):
        index.setdefault(os.path.basename(p), []).append(p)

    resolved, missing, ambiguous = [], [], []
    for op in old_paths:
        b = basename(op)
        cand = index.get(b, [])
        if len(cand) == 1:
            resolved.append(cand[0])
        elif len(cand) == 0:
            missing.append(op)
        else:
            ambiguous.append({"old": op, "candidates": cand})
            resolved.append(sorted(cand)[0])

    print(f"[guofeng] old n={len(old_paths)} resolved={len(resolved)} missing={len(missing)} ambiguous={len(ambiguous)}", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vae, sf = load_sd_vae(device)
    first16 = run(vae, sf, resolved[:16], device)
    print(f"[guofeng] first16 mean={first16['mean']:.4f} (old manifest {old['recon_psnr_mean']:.4f})", flush=True)
    all500 = run(vae, sf, resolved, device) if resolved else None
    if all500:
        print(f"[guofeng] all resolved mean={all500['mean']:.4f}", flush=True)
    report = {
        "old_manifest": {"n": old["n"], "recon_psnr_mean": old["recon_psnr_mean"],
                         "folder": old["folder"], "size": old["size"], "seed": old["seed"]},
        "path_resolution": {"old_n": len(old_paths), "resolved": len(resolved),
                            "missing": len(missing), "ambiguous": len(ambiguous),
                            "missing_examples": missing[:5]},
        "first16_recheck": first16,
        "first16_minus_old_db": first16["mean"] - float(old["recon_psnr_mean"]),
        "all_resolved_recheck": all500,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[guofeng] wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
