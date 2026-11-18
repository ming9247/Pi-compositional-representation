"""v3 采样：多臂真实文本条件采样 + SD-VAE 解码 + 抗记忆化评测所需产物。

在原版基础上扩展（A 轮评测需要）：
- --caps_file：从 json(list) 或 txt(每行一条) 读 caption（支持"留出 caption"组合泛化）。
- --seeds：逗号分隔多个 seed；同一 caption 换 seed 生成，用于多样性（同 prompt 换 seed）。
- 每个臂输出到 <out>/<arm>/ 并要求 meta.json：每张图 → {file, arm, caption, seed}；
  另存 <arm>_grid.png 与全部臂的 compare_caption0.png。
- 与 train_v2_fast 的流匹配约定一致：z1=latent, z0=noise, zt=(1-t)z0+t z1，模型预测 v≈z1-z0，
  采样 z += v/steps，t 从 0→1；默认纯条件 cfg=1.0，--cfg>1 时用无条件分支做 CFG。
- --save_latents：每个臂额外保存 (N,64,64) 的生成 latent（latents.npy + latents_meta.json），
  供后续在 latent 空间计算"到训练集最近邻距离"。
- 用 ComfyUI python 运行（需 diffusers 解码 + transformers CLIP）：
  D:\\ComfyUI-aki-v1.4\\ComfyUI-aki-v1.4\\python\\python.exe scripts\\sample_v3.py ^
    --ckpt pi=D:\\Pi\\runs\\cloud\\pi\\model.pt --ckpt dit=D:\\Pi\\runs\\cloud\\dit\\model.pt ^
    --caps_file D:\\Pi\\runs\\real\\guofeng2430\\val_caps.json ^
    --n 1 --seeds 0,1,2,3 --steps 40 --out D:\\Pi\\runs\\eval\\gen
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pi.models.arms_v2 import ArmConfig, build_arm  # noqa: E402
from pi.models.latent_patch import unpatchify  # noqa: E402
from pi.models.text_encoder_clip import FrozenCLIPText  # noqa: E402
from pi.models.vae_io import load_sd_vae  # noqa: E402

CLIP_LOCAL = r"D:\Pi\.cache\clip-vit-large-patch14"


def make_config(cfg_dict):
    """ArmConfig(**ckpt['cfg']) 的兼容版：忽略/兜底 ckpt 里多出的新字段。"""
    fields = {f.name for f in dataclasses.fields(ArmConfig)}
    cfg = ArmConfig(**{k: v for k, v in cfg_dict.items() if k in fields})
    for k, v in cfg_dict.items():
        if k not in fields:
            setattr(cfg, k, v)
    return cfg


def load_arm(ckpt_path, dev):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = make_config(ck["cfg"])
    arm = ck.get("args", {}).get("arm", "pi")
    model = build_arm(arm, cfg).to(dev).eval()
    model.load_state_dict(ck["model"])
    return arm, cfg, model, ck


def get_null_cond(args, npz_obj, emb, dev, cliper=None):
    """CFG 的无条件文本条件：优先 caps_npz 的 null_emb/null_mask，其次 CLIP 编码空串，最后 zeros。"""
    if npz_obj is not None and "null_emb" in npz_obj.files and "null_mask" in npz_obj.files:
        nemb = torch.from_numpy(npz_obj["null_emb"]).to(dev).float()
        nmask = torch.from_numpy(npz_obj["null_mask"]).to(dev).bool()
        if nemb.dim() == 2:
            nemb = nemb.unsqueeze(0)
        if nmask.dim() == 1:
            nmask = nmask.unsqueeze(0)
        print(f"[cfg] null cond 来自 caps_npz: emb {tuple(nemb.shape)}", flush=True)
        return nemb, nmask
    try:
        if cliper is None:
            cliper = FrozenCLIPText(local_path=CLIP_LOCAL, device=str(dev))
        nemb, _npool, nmask = cliper.encode([""])
        print("[cfg] null cond 用 FrozenCLIPText 编码空字符串", flush=True)
        return nemb.float(), nmask.bool()
    except Exception as e:
        L, W = int(emb.shape[1]), int(emb.shape[2])
        print(f"WARNING: 无法用 FrozenCLIPText 编码空字符串（{type(e).__name__}: {e}）；"
              f"退化为 zeros null 条件", flush=True)
        return (torch.zeros(1, L, W, device=dev, dtype=torch.float32),
                torch.ones(1, L, dtype=torch.bool, device=dev))


@torch.no_grad()
def gen(model, cfg, txt, mask, n, steps, seed, dev, guidance=1.0, null_txt=None, null_mask=None, pred="v",
        use_text_mask=False):
    """流匹配采样；guidance=1.0 时严格走原来的纯条件路径。
    pred="v"：模型输出速度 v（旧行为，严格不变）；pred="x"：模型输出干净 latent x=z1（JiT），
    v=(x_hat−z_t)/(1−t)。use_text_mask=True 时把 padding 屏蔽传给 cross-attention
    （仅对用 --text_mask 训练的 ckpt 打开，否则会与训练分布不一致）。"""
    g = torch.Generator(device=dev).manual_seed(int(seed))
    z = torch.randn(n, cfg.n_tokens, cfg.token_dim, device=dev, generator=g)
    txt = txt.float()
    use_cfg = float(guidance) != 1.0
    if use_cfg:
        if null_txt is None:
            null_txt = torch.zeros(1, txt.shape[1], txt.shape[2], device=txt.device)
        if null_txt.dim() == 2:
            null_txt = null_txt.unsqueeze(0)
        null_txt = null_txt.to(device=txt.device, dtype=txt.dtype).expand(n, -1, -1)
        if mask is None:
            mask = torch.ones(n, txt.shape[1], dtype=torch.bool, device=txt.device)
        if null_mask is None:
            null_mask = torch.ones(1, txt.shape[1], dtype=torch.bool, device=txt.device)
        if null_mask.dim() == 1:
            null_mask = null_mask.unsqueeze(0)
        null_mask = null_mask.to(device=txt.device).bool().expand(n, -1)
        txt_in = torch.cat([txt, null_txt], dim=0)
        mask_in = torch.cat([mask, null_mask], dim=0)
    for i in range(steps):
        t = torch.full((n,), i / steps, device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            if use_cfg:
                # cond/uncond 拼成一个 batch 前向（显存换速度），再按 CFG 组合
                z2 = torch.cat([z, z], dim=0)
                t2 = torch.cat([t, t], dim=0)
                o2 = model(z2, t2, txt_in, text_mask=(mask_in if use_text_mask else None))
                o_cond, o_uncond = o2[:n], o2[n:]
                o = o_uncond + float(guidance) * (o_cond - o_uncond)
            else:
                o = model(z, t, txt, text_mask=(mask if use_text_mask else None))
        if pred == "x":
            denom = (1.0 - t).clamp_min(1e-3).view(n, 1, 1)
            v = (o.float() - z) / denom
        else:
            v = o.float()
        z = z + v / steps
    # patch 边长由 token_dim 反推：token_dim = C(4) * patch^2（64→4, 16→2）
    _p = max(1, int(round(math.sqrt(float(cfg.token_dim) / 4.0))))
    return unpatchify(z, C=4, H=32, W=32, patch=_p), z


def read_caps(args):
    caps = list(args.caption or [])
    if args.caps_file:
        if args.caps_file.endswith(".json"):
            caps += list(json.load(open(args.caps_file, encoding="utf-8")))
        else:
            caps += [ln.strip() for ln in open(args.caps_file, encoding="utf-8") if ln.strip()]
    if not caps:
        raise SystemExit("需要 --caption 或 --caps_file")
    return caps


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True, help="arm=path，可多次")
    ap.add_argument("--caption", action="append", help="可多次")
    ap.add_argument("--caps_file", default="")
    ap.add_argument("--caps_npz", default="", help="预计算文本嵌入 npz（含 caps/emb/mask），云端无 CLIP 时用")
    ap.add_argument("--n", type=int, default=1, help="每个 (caption,seed) 出几张（同 seed 连续噪声）")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--cfg", type=float, default=1.0,
                    help="CFG guidance：v=v_uncond+cfg*(v_cond-v_uncond)；1.0=纯条件（默认，行为不变）")
    ap.add_argument("--pred", default="", choices=["", "v", "x"],
                    help="预测目标；空=自动读 ckpt 的 args.pred（默认 v）。x=直接预测 z1（JiT）")
    ap.add_argument("--save_latents", action="store_true",
                    help="每个 arm 保存生成 latent：<arm_dir>/latents.npy (N,64,64) + latents_meta.json")
    ap.add_argument("--seed", type=int, default=0, help="未给 --seeds 时用")
    ap.add_argument("--seeds", default="", help="逗号分隔，如 0,1,2,3,4,5,6,7")
    ap.add_argument("--out", default=r"D:\Pi\runs\eval\gen")
    args = ap.parse_args()
    if args.cfg < 0:
        ap.error("--cfg 必须 >= 0")

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] if args.seeds else [args.seed]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)

    pairs = []
    for spec in args.ckpt:
        arm, path = spec.split("=", 1)
        pairs.append((arm, path))

    zz = None
    cliper = None
    if args.caps_npz:
        zz = np.load(args.caps_npz, allow_pickle=True)
        caps = [str(x) for x in zz["caps"]]
        emb = torch.from_numpy(zz["emb"]).to(dev)
        mask = torch.from_numpy(zz["mask"]).to(dev)
        print(f"[caps_npz] {len(caps)} captions, emb {tuple(emb.shape)}", flush=True)
    else:
        caps = read_caps(args)
        cliper = FrozenCLIPText(local_path=CLIP_LOCAL, device=str(dev))
        emb, pooled, mask = cliper.encode(caps)
    null_txt = null_mask = None
    if args.cfg != 1.0:
        null_txt, null_mask = get_null_cond(args, zz, emb, dev, cliper)
    vae, sf = load_sd_vae(str(dev))

    all_arm_imgs = {}
    for arm, path in pairs:
        a_arm, cfg, model, ck = load_arm(path, dev)
        arm_dir = os.path.join(args.out, arm)
        os.makedirs(arm_dir, exist_ok=True)
        meta = []
        latents = []
        latents_meta = []
        pred_mode = args.pred or str((ck.get("args") or {}).get("pred", "v"))
        use_text_mask = bool((ck.get("args") or {}).get("text_mask", False))
        print(f"loaded {arm} ckpt_arm={a_arm} params={sum(p.numel() for p in model.parameters())/1e6:.2f}M "
              f"step={ck.get('steps_done')} cfg={args.cfg} pred={pred_mode} text_mask={use_text_mask}", flush=True)
        man = ck.get("data_manifest") or {}
        # 合成 ckpt 没有真实 latent 统计；用 0/1 兜底只为冒烟可跑，不影响真实数据路径
        cmean = torch.tensor(man.get("latent_channel_mean", [0.0] * 4)).view(1, 4, 1, 1).to(dev)
        cstd = torch.tensor(man.get("latent_channel_std", [1.0] * 4)).view(1, 4, 1, 1).to(dev)
        grids = {}
        for ci, cap in enumerate(caps):
            row = []
            for seed in seeds:
                lat, z_tok = gen(model, cfg, emb[ci:ci + 1].expand(args.n, -1, -1),
                                  mask[ci:ci + 1].expand(args.n, -1), args.n, args.steps, seed, dev,
                                  guidance=args.cfg, null_txt=null_txt, null_mask=null_mask, pred=pred_mode,
                                  use_text_mask=use_text_mask)
                with torch.no_grad():
                    out = vae.decode(((lat * cstd + cmean) / sf)).sample.clamp(-1, 1)
                out = ((out + 1) / 2).clamp(0, 1).mul(255).byte().permute(0, 2, 3, 1).cpu()
                for j in range(args.n):
                    fn = f"{arm}_c{ci}_s{seed}_{j}.png"
                    Image.fromarray(out[j].numpy()).save(os.path.join(arm_dir, fn))
                    meta.append({"file": fn, "arm": arm, "caption": cap, "cap_idx": ci, "seed": seed})
                    row.append(out[j].numpy())
                    if args.save_latents:
                        latents.append(z_tok[j].detach().float().cpu().numpy())
                        latents_meta.append({"index": len(latents) - 1, "file": fn,
                                             "caption": cap, "seed": seed})
            grids[ci] = row
            print(f"  {arm} cap{ci} done ({len(seeds)} seeds x {args.n})", flush=True)
        json.dump(meta, open(os.path.join(arm_dir, "meta.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=2)
        if args.save_latents:
            arr = (np.stack(latents, axis=0).astype(np.float32) if latents
                   else np.zeros((0, cfg.n_tokens, cfg.token_dim), dtype=np.float32))
            np.save(os.path.join(arm_dir, "latents.npy"), arr)
            json.dump(latents_meta, open(os.path.join(arm_dir, "latents_meta.json"), "w", encoding="utf-8"),
                      ensure_ascii=False, indent=2)
            print(f"  saved {arm_dir}/latents.npy {tuple(arr.shape)} + latents_meta.json", flush=True)
        # 每臂网格：行=caption，列=seed
        H, W = grids[0][0].shape[0], grids[0][0].shape[1]
        cols = len(seeds) * args.n
        grid = Image.new("RGB", (cols * W, len(caps) * H))
        for ci in range(len(caps)):
            for k, arr in enumerate(grids[ci]):
                grid.paste(Image.fromarray(arr), (k * W, ci * H))
        grid.save(os.path.join(arm_dir, "grid.png"))
        all_arm_imgs[arm] = grids
        print("  saved", os.path.join(arm_dir, "grid.png"), grid.size, flush=True)

    # 合并对比图（caption0，所有臂纵排）
    arms = [a for a, _ in pairs]
    if arms:
        H, W = all_arm_imgs[arms[0]][0][0].shape[0], all_arm_imgs[arms[0]][0][0].shape[1]
        cols = len(seeds) * args.n
        lab = 22
        comp = Image.new("RGB", (cols * W, len(arms) * (H + lab)), (255, 255, 255))
        d = ImageDraw.Draw(comp)
        for r, arm in enumerate(arms):
            y = r * (H + lab)
            d.text((4, y + 4), f"{arm} (caption0)", fill=(0, 0, 0))
            for k, arr in enumerate(all_arm_imgs[arm][0]):
                comp.paste(Image.fromarray(arr), (k * W, y + lab))
        comp.save(os.path.join(args.out, "compare_caption0.png"))
        print("saved compare_caption0", comp.size, flush=True)
    print("DONE sample_v3")


if __name__ == "__main__":
    main()
