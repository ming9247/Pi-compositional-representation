"""批量采样：一次把一个 arm 的所有 (caption × seed) 作为 batch 生成，速度 ~20× 于 sample_v3 的逐条循环。

用法（ComfyUI python，需要 diffusers 解 VAE）：
  python scripts\fast_sample.py --ckpt pi_op=runs\_phase0\pi_op\model_best.pt ^
    --caps_npz runs\_phase0\eval_caps32.npz --seeds 0,1,2,3 --steps 40 --cfg 2.0 ^
    --save_latents --out runs\_phase0\gen_cfg20
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pi.models.arms_v2 import ArmConfig, build_arm
from pi.models.latent_patch import unpatchify
from pi.models.vae_io import load_sd_vae
from pi.models.text_encoder_clip import FrozenCLIPText

CLIP_LOCAL = r"D:\Pi\.cache\clip-vit-large-patch14"


def make_cfg(ck):
    cfg = ck["cfg"].copy()
    for k, v in {"v2_pos": "none", "v2_op_mode": "legacy", "v2_geo_cap": False}.items():
        cfg.setdefault(k, v)
    return ArmConfig(**cfg)


def load_arm(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    arm = ck.get("args", {}).get("arm", "pi_v2a")
    m = build_arm(arm, make_cfg(ck)).to(dev).eval()
    m.load_state_dict(ck["model"])
    return arm, m, ck


@torch.no_grad()
def gen_batch(m, emb, mask, null_emb, null_mask, seed, steps, cfg, dev):
    n = emb.shape[0]
    g = torch.Generator(device=dev).manual_seed(int(seed))
    z = torch.randn(n, 64, 64, device=dev, generator=g)
    for i in range(steps):
        t = torch.full((n,), i / steps, device=dev)
        if cfg == 1.0:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v = m(z, t, emb, text_mask=mask)
            v = v.float()
        else:
            zz = torch.cat([z, z], 0)
            tt = torch.cat([t, t], 0)
            ee = torch.cat([emb, null_emb.expand(n, -1, -1)], 0)
            mm = torch.cat([mask, null_mask.expand(n, -1)], 0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                vv = m(zz, tt, ee, text_mask=mm)
            vc, vu = vv.float().chunk(2, 0)
            v = vu + cfg * (vc - vu)
        z = z + v / steps
    return z  # (n,64,64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True)
    ap.add_argument("--caps_npz", required=True)
    ap.add_argument("--seeds", default="0,1,2,3")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--save_latents", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    zz = np.load(args.caps_npz, allow_pickle=True)
    caps = [str(x) for x in zz["caps"]]
    emb = torch.from_numpy(zz["emb"]).float().to(dev)
    mask = torch.from_numpy(zz["mask"]).to(dev)
    null_emb = torch.from_numpy(zz["null_emb"]).float().to(dev)
    null_mask = torch.from_numpy(zz["null_mask"]).to(dev)
    ncap = len(caps)
    vae, sf = load_sd_vae(str(dev))
    os.makedirs(args.out, exist_ok=True)

    for spec in args.ckpt:
        name, path = spec.split("=", 1)
        arm, m, ck = load_arm(path, dev)
        d = os.path.join(args.out, name); os.makedirs(d, exist_ok=True)
        man = ck["data_manifest"]
        cmean = torch.tensor(man["latent_channel_mean"]).view(1, 4, 1, 1).to(dev)
        cstd = torch.tensor(man["latent_channel_std"]).view(1, 4, 1, 1).to(dev)
        lat_all, meta = [], []
        for seed in seeds:
            lat = gen_batch(m, emb, mask, null_emb, null_mask, seed, args.steps, args.cfg, dev)  # (ncap,64,64)
            lat_all.append(lat.cpu())
            with torch.no_grad():
                for i in range(0, ncap, 16):
                    chunk = unpatchify(lat[i:i + 16])   # (n,64,64)->(n,4,32,32)
                    out = vae.decode(((chunk * cstd + cmean) / sf)).sample.clamp(-1, 1)
                    out = ((out + 1) / 2).clamp(0, 1).mul(255).byte().permute(0, 2, 3, 1).cpu().numpy()
                    for j in range(out.shape[0]):
                        fn = f"{name}_c{i+j}_s{seed}.png"
                        Image.fromarray(out[j]).save(os.path.join(d, fn))
                        meta.append({"file": fn, "arm": name, "caption": caps[i + j], "cap_idx": i + j, "seed": seed})
            print(f"  {name} seed{seed} done", flush=True)
        if args.save_latents:
            L = torch.stack(lat_all, 0).reshape(-1, 64, 64).float().numpy()  # (nseed*ncap,64,64)
            np.save(os.path.join(d, "latents.npy"), L)
            json.dump(meta, open(os.path.join(d, "latents_meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        json.dump(meta, open(os.path.join(d, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(f"[{name}] {len(meta)} images", flush=True)
        del m; torch.cuda.empty_cache()
    print("DONE fast_sample")


if __name__ == "__main__":
    main()
