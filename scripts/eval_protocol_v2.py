"""评测协议 v2：真留出 + 记忆化（NN 距离）+ CMMD + CLIP-score + 多样性。

相对 scripts/eval_kid_clip.py 的改动：
1. 参考集只用去重后 split_v2 的 val/test（不再用含 149 张泄漏的旧 val）；
2. 主分布距离改为 **CMMD**（CLIP 特征 + RBF 核 MMD，带宽取中位距离），并给 bootstrap 95% CI；
3. 新增 **到训练集的最近邻 latent 距离** 与 **复制率**（<0.5×真实参照）；
4. 支持读取 sample_v3.py --save_latents 产出的 <arm>/latents.npy。

运行（需要 diffusers + transformers，用 ComfyUI python）：
  D:\\ComfyUI-aki-v1.4\\ComfyUI-aki-v1.4\\python\\python.exe D:\\Pi\\scripts\\eval_protocol_v2.py ^
    --gen pi_baseline=D:\\Pi\\runs\\_phase0\\pi_baseline\\gen ^
    --out D:\\Pi\\runs\\_phase0\\metrics_v2.json
"""
from __future__ import annotations

import argparse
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
        outs.append(model.get_image_features(pixel_values=batch).float().cpu())
    return torch.cat(outs)


def rbf_mmd(x, y, sigma=None):
    """无偏 RBF-kernel MMD²。x:(m,d) y:(n,d)，均已 L2 归一化。"""
    d = x.shape[1]

    def sq(a, b):
        return (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * (a @ b.t())

    if sigma is None:
        z = torch.cat([x, y], 0)
        dd = sq(z, z)
        iu = torch.triu_indices(z.shape[0], z.shape[0], offset=1)
        med = dd[iu[0], iu[1]].median().clamp_min(1e-8)
        sigma = float(torch.sqrt(med / 2.0))
    k = lambda a, b: torch.exp(-sq(a, b) / (2 * sigma * sigma))
    m, n = x.shape[0], y.shape[0]
    kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
    sx = (kxx.sum() - kxx.diag().sum()) / (m * (m - 1))
    sy = (kyy.sum() - kyy.diag().sum()) / (n * (n - 1))
    return float(sx + sy - 2 * kxy.mean()), sigma


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", action="append", required=True, help="arm=dir（dir 含 meta.json 与 png；可选 latents.npy）")
    ap.add_argument("--real_latents", default=r"D:\Pi\runs\real\guofeng1529\latents.npy")
    ap.add_argument("--real_manifest", default=r"D:\Pi\runs\real\guofeng1529\manifest.json")
    ap.add_argument("--split_v2", default=r"D:\Pi\runs\real\guofeng1529\split_v2.json")
    ap.add_argument("--ref_split", default="val", choices=["val", "test"])
    ap.add_argument("--train_split", default="train")
    ap.add_argument("--clip_dir", default=CLIP_LOCAL)
    ap.add_argument("--n_boot", type=int, default=500)
    ap.add_argument("--out", default=r"D:\Pi\runs\_phase0\metrics_v2.json")
    args = ap.parse_args()

    from transformers import CLIPModel, CLIPTokenizer
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip = CLIPModel.from_pretrained(args.clip_dir).to(dev).eval()
    tok = CLIPTokenizer.from_pretrained(args.clip_dir)

    man = json.load(open(args.real_manifest, encoding="utf-8"))
    cmean = torch.tensor(man["latent_channel_mean"]).view(1, 4, 1, 1)
    cstd = torch.tensor(man["latent_channel_std"]).view(1, 4, 1, 1)
    sf = float(man["scaling_factor"])
    L = torch.from_numpy(np.load(args.real_latents)).float()
    sp = json.load(open(args.split_v2, encoding="utf-8"))
    ref_idx = sp[args.ref_split]; tr_idx = sp[args.train_split]

    # 解码参考真图
    vae, _sf = load_sd_vae(str(dev))
    ref_imgs = []
    for i in range(0, len(ref_idx), 8):
        lat = L[ref_idx[i:i + 8]].to(dev)
        out = vae.decode((lat * cstd.to(dev) + cmean.to(dev)) / sf).sample.clamp(-1, 1)
        out = ((out + 1) / 2).clamp(0, 1).mul(255).byte().permute(0, 2, 3, 1).cpu().numpy()
        ref_imgs += [Image.fromarray(x) for x in out]
        torch.cuda.empty_cache()
    del vae
    torch.cuda.empty_cache()
    ref_feat = clip_image_feats(clip, ref_imgs, dev)
    ref_n = torch.nn.functional.normalize(ref_feat.float(), dim=-1)

    # 真实参照：ref→train 的 NN latent 距离（只在双方无重叠时才有意义）
    Xtr = L[tr_idx].reshape(len(tr_idx), -1).to(dev)
    Xref = L[ref_idx].reshape(len(ref_idx), -1).to(dev)
    d = torch.cdist(Xref, Xtr) / (4 * 32 * 32) ** 0.5
    ref_nn = float(d.min(1).values.median())
    print(f"[ref] {args.ref_split}={len(ref_idx)} vs train={len(tr_idx)} | real ref→train NN RMS median={ref_nn:.4f}", flush=True)

    results = {}
    for spec in args.gen:
        arm, gdir = spec.split("=", 1)
        meta = json.load(open(os.path.join(gdir, "meta.json"), encoding="utf-8"))
        imgs, caps = [], []
        for m in meta:
            p = os.path.join(gdir, m["file"])
            if os.path.exists(p):
                imgs.append(Image.open(p)); caps.append(m["caption"])
        if not imgs:
            print(f"!! {arm}: no images"); continue
        gf = clip_image_feats(clip, imgs, dev)
        gn = torch.nn.functional.normalize(gf.float(), dim=-1)

        # CMMD
        cmmd, sigma = rbf_mmd(gn, ref_n)
        # bootstrap
        boots = []
        rng = np.random.default_rng(0)
        for _ in range(args.n_boot):
            gi = rng.integers(0, len(gn), len(gn))
            ri = rng.integers(0, len(ref_n), len(ref_n))
            try:
                boots.append(rbf_mmd(gn[gi], ref_n[ri], sigma)[0])
            except Exception:
                pass
        ci = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) if boots else None

        # CLIP-score
        uniq = sorted(set(caps))
        tk = tok(uniq, padding="max_length", truncation=True, max_length=77, return_tensors="pt").to(dev)
        with torch.no_grad():
            tf = clip.get_text_features(input_ids=tk["input_ids"], attention_mask=tk["attention_mask"]).float().cpu()
        tn = torch.nn.functional.normalize(tf, dim=-1)
        imap = {c: i for i, c in enumerate(uniq)}
        cs = torch.tensor([float(gn[i] @ tn[imap[c]]) for i, c in enumerate(caps)])

        # 多样性（同 caption 换 seed）
        bycap = {}
        for i, c in enumerate(caps):
            bycap.setdefault(c, []).append(i)
        divs = []
        for c, ids in bycap.items():
            if len(ids) >= 2:
                v = gn[ids]; sim = v @ v.t()
                iu = torch.triu_indices(len(ids), len(ids), offset=1)
                divs.append(float((1 - sim[iu[0], iu[1]]).mean()))

        rec = {"n": len(imgs), "n_captions": len(bycap),
               "cmmd": cmmd, "cmmd_ci95": ci, "cmmd_sigma": sigma,
               "clip_score": float(cs.mean()), "clip_score_std": float(cs.std()),
               "diversity_clip": float(np.mean(divs)) if divs else None}

        # 记忆化（需要 latents.npy）
        lp = os.path.join(gdir, "latents.npy")
        if os.path.exists(lp):
            G = torch.from_numpy(np.load(lp)).float().reshape(-1, 4 * 32 * 32).to(dev)
            dd = torch.cdist(G, Xtr) / (4 * 32 * 32) ** 0.5
            nn = dd.min(1).values
            rec["nn_train_rms_median"] = float(nn.median())
            rec["nn_train_over_real_ref"] = float(nn.median()) / max(ref_nn, 1e-6)
            rec["copy_rate(<0.5x_ref)"] = float((nn < 0.5 * ref_nn).float().mean())
            rec["gen_latent_std"] = float(G.std())
        results[arm] = rec
        print(f"[{arm}] n={rec['n']} CMMD={cmmd:.5f}{ci} CLIP={rec['clip_score']:.4f} "
              f"div={rec['diversity_clip']} NN={rec.get('nn_train_rms_median')}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"ref_split": args.ref_split, "ref_n": len(ref_idx), "real_ref_nn": ref_nn, "arms": results},
              open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("\n| arm | n | CMMD↓ | 95%CI | CLIP↑ | div↑ | NN_train↓ | copy_rate↓ |")
    print("|---|---|---|---|---|---|---|---|")
    for a, r in results.items():
        ci = r.get("cmmd_ci95")
        cis = f"[{ci[0]:.4f},{ci[1]:.4f}]" if ci else "-"
        nn = f"{r['nn_train_rms_median']:.4f}" if "nn_train_rms_median" in r else "-"
        cr = f"{r['copy_rate(<0.5x_ref)']:.3f}" if "copy_rate(<0.5x_ref)" in r else "-"
        print(f"| {a} | {r['n']} | {r['cmmd']:.5f} | {cis} | {r['clip_score']:.4f} | "
              f"{r['diversity_clip'] or 0:.4f} | {nn} | {cr} |")
    print("\nsaved", args.out)


if __name__ == "__main__":
    main()
