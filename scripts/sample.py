"""从训练好的生成模型采样，并渲染成图。

顺便演示 π 架构的三个特点：
1. **任意分辨率**：基元定义了一个连续函数，可以在任意坐标网格上求值
2. **可组合**：多个文本条件的速度场线性相加 ⇒ 概念"求交"
3. **自适应长度**：按显著性截断基元，看图像如何随 token 数变化
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r"D:\Pi")
from pi.data.shapes3d import SimpleVocab, render_text
from pi.models.func_tokenizer import FuncConfig, FuncTokenizer
from pi.models.dit import DiTConfig, MMDiTMicro
from pi.models.dit_improved import MMDiTMicroRouting, build_pi_route_mask, build_route_mask
from pi.models.text_encoder import TextEncoder
from pi.utils.common import device, set_seed


def grid_coords(n, dev):
    ys, xs = torch.meshgrid(
        torch.linspace(-1, 1, n, device=dev),
        torch.linspace(-1, 1, n, device=dev),
        indexing="ij",
    )
    return torch.stack([xs, ys], dim=-1).reshape(-1, 2)   # (n*n, 2)


def load_models(gen_path, tok_path, dev):
    ck = torch.load(gen_path, map_location="cpu", weights_only=False)
    fcfg = FuncConfig(**ck["fcfg"])
    tck = torch.load(tok_path, map_location="cpu", weights_only=False)
    tok = FuncTokenizer(fcfg).to(dev)
    tok.load_state_dict(tck["model"])
    tok.eval()

    vocab = SimpleVocab([w for w in ck["vocab"] if not w.startswith("<")])
    vocab.itos = ck["vocab"]
    vocab.stoi = {w: i for i, w in enumerate(vocab.itos)}

    dcfg_dict = dict(ck["dcfg"])
    route_mask = bool(dcfg_dict.pop("route_mask", False))
    route_kind = dcfg_dict.pop("route_kind", ck.get("route_kind", None))
    route_filter = dcfg_dict.pop("route_filter", ck.get("route_filter", "all"))
    dcfg = DiTConfig(**dcfg_dict)
    dcfg.route_mask = route_mask
    dcfg.route_kind = route_kind
    dcfg.route_filter = route_filter
    dcfg.slot_mu_x = ck.get("slot_mu_x", None)
    tenc = TextEncoder(len(vocab), max_len=dcfg.text_len, width=dcfg.text_width,
                       depth=dcfg.text_depth, heads=dcfg.heads)
    model_cls = MMDiTMicroRouting if route_mask else MMDiTMicro
    model = model_cls(dcfg, tenc).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    mu_s, sd_s = ck["stats"]
    return tok, model, vocab, mu_s.to(dev), sd_s.to(dev), dcfg


@torch.no_grad()
def sample(model, vocab, cond_texts, mu_s, sd_s, dev, steps=50, cfg_scale=3.0,
           uncond_text="a shape", batch=None, seed=0, use_cfg=True):
    g = torch.Generator(device=dev).manual_seed(seed)
    n = batch if batch is not None else len(cond_texts)
    k = model.cfg.n_slots
    z = torch.randn(n, k, model.cfg.prim_dim, device=dev, generator=g)

    def embed(texts):
        ids, masks = [], []
        for t in texts:
            i, m = vocab.encode(t, max_len=model.cfg.text_len)
            ids.append(i)
            masks.append(m)
        return torch.tensor(ids, device=dev), torch.tensor(masks, device=dev)

    c_ids, c_msk = embed(cond_texts)
    u_ids, u_msk = embed([uncond_text] * n)
    with torch.no_grad():
        c_emb = model.text_encoder(c_ids, c_msk)
        u_emb = model.text_encoder(u_ids, u_msk)

    # GEN-2/3/4：若 ckpt 的 dcfg.route_mask=True（eval/load_models 会构建
    # MMDiTMicroRouting），采样时也要传同样的左右文本路由 mask，否则路由被静默关掉。
    # route_kind == "pi_grid" 时改用 A2-CB 的 μ_x 左右划分（P3）；否则保持 P2 的
    # T-VAE 8×8 grid 路由（build_route_mask），两条路径互不影响。
    use_route = bool(getattr(model.cfg, "route_mask", False))
    route_kind = getattr(model.cfg, "route_kind", None)
    if use_route and not isinstance(model, MMDiTMicroRouting):
        raise TypeError("model.cfg.route_mask=True，但模型不是 MMDiTMicroRouting；"
                        "请用 eval_multiobject_res.load_ae_models 或 sample.load_models 加载。")
    if use_route:
        if len(cond_texts) != n:
            raise ValueError(f"route_mask 采样要求 len(cond_texts)={len(cond_texts)} 与 batch={n} 一致")
        if route_kind == "pi_grid":
            slot_mu_x = getattr(model.cfg, "slot_mu_x", None)
            if slot_mu_x is None:
                raise ValueError("route_kind='pi_grid' 但 model.cfg.slot_mu_x 为空")
            phrase_filter = getattr(model.cfg, "route_filter", "all") or "all"
            c_route = build_pi_route_mask(cond_texts, vocab, model.cfg.text_len,
                                          slot_mu_x, device=dev, phrase_filter=phrase_filter)
            u_route = build_pi_route_mask([uncond_text] * n, vocab, model.cfg.text_len,
                                          slot_mu_x, device=dev, phrase_filter=phrase_filter)
        else:
            c_route = build_route_mask(cond_texts, vocab, model.cfg.text_len,
                                       model.cfg.n_slots, device=dev)
            u_route = build_route_mask([uncond_text] * n, vocab, model.cfg.text_len,
                                       model.cfg.n_slots, device=dev)
    else:
        c_route = u_route = None

    def _fwd(emb, route_mask):
        kwargs = {"text_emb": emb}
        if use_route:
            kwargs["route_mask"] = route_mask
        return model(z, t, **kwargs)

    dt = 1.0 / steps
    for i in range(steps):
        t = torch.full((n,), i * dt, device=dev)
        if use_cfg:
            v_c = _fwd(c_emb, c_route)
            v_u = _fwd(u_emb, u_route)
            v = v_u + cfg_scale * (v_c - v_u)
        else:
            v = _fwd(c_emb, c_route)
        z = z + dt * v

    z = z * sd_s + mu_s
    return z


@torch.no_grad()
def sample_multi(model, vocab, cond_lists, mu_s, sd_s, dev, steps=50, cfg_scale=3.0,
                 uncond_text="a shape", seed=0):
    """概念求交：多个条件的速度场按 CFG 形式相加。

        v = v_∅ + Σ_i w_i · (v_{c_i} − v_∅)

    这是 Composable Diffusion 的做法，等价于各条件密度相乘（取交集）。
    与"latent 平均"不同，这是真正的生成过程层面的组合。
    """
    g = torch.Generator(device=dev).manual_seed(seed)
    n = 1
    k = model.cfg.n_slots
    z = torch.randn(n, k, model.cfg.prim_dim, device=dev, generator=g)

    def embed(texts):
        ids, masks = [], []
        for t in texts:
            i, m = vocab.encode(t, max_len=model.cfg.text_len)
            ids.append(i); masks.append(m)
        return torch.tensor(ids, device=dev), torch.tensor(masks, device=dev)

    embs = []
    for texts in cond_lists:
        ids, msk = embed(texts)
        embs.append(model.text_encoder(ids, msk))
    u_ids, u_msk = embed([uncond_text] * n)
    u_emb = model.text_encoder(u_ids, u_msk)

    dt = 1.0 / steps
    for i in range(steps):
        t = torch.full((n,), i * dt, device=dev)
        v_u = model(z, t, text_emb=u_emb)
        delta = 0.0
        for e in embs:
            delta = delta + (model(z, t, text_emb=e) - v_u)
        v = v_u + cfg_scale * delta
        z = z + dt * v
    return z * sd_s + mu_s


@torch.no_grad()
def decode(tok, z, size=64, k=None):
    mu = z[..., 0:2]
    sigma = z[..., 2:4].clamp(1e-3, 1.0)
    h = z[..., 4:4 + tok.cfg.feat_dim]
    g = grid_coords(size, z.device)[None].expand(z.shape[0], -1, -1)
    valid = None
    if k is not None:
        valid = torch.zeros(z.shape[0], z.shape[1], dtype=torch.bool, device=z.device)
        valid[:, :k] = True
    rgb, _ = tok.decode((mu, sigma, h), g, valid)
    return rgb.clamp(0, 1).reshape(-1, size, size, 3).permute(0, 3, 1, 2)


def save_grid(rows, path, pad=2):
    from PIL import Image
    h = max(r.shape[0] for r in rows)
    w = sum(r.shape[1] + pad for r in rows) - pad
    canvas = np.ones((h, w, 3), dtype=np.float32)
    x = 0
    for r in rows:
        canvas[:r.shape[0], x:x + r.shape[1]] = r
        x += r.shape[1] + pad
    Image.fromarray((canvas * 255).astype(np.uint8)).save(path)
    print("saved", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=r"D:\Pi\runs\gen\gen.pt")
    ap.add_argument("--tokenizer", type=str, default=r"D:\Pi\runs\tokenizer\tokenizer.pt")
    ap.add_argument("--out", type=str, default=r"D:\Pi\runs\gen\samples.png")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--cfg", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)
    dev = device()
    tok, model, vocab, mu_s, sd_s, dcfg = load_models(args.ckpt, args.tokenizer, dev)

    # 1) 文本条件采样
    #    注意：朝向必须用 rot0..rot14 离散 token（见 shapes3d.orientation_phrase），
    #    不能写 "facing 180 degrees"——那不在数据范围（−30..30）内，也会变成 <unk>。
    from pi.data.shapes3d import render_text as _rt

    def P(floor, wall, obj, scale, shape, orient):
        return _rt({"floor_hue": floor, "wall_hue": wall, "object_hue": obj,
                    "scale": scale, "shape": shape, "orientation": orient}, 0.0, None)

    prompts = [
        P(5, 8, 0, 4, 0, 7),    # medium red cube, blue floor, gray wall, facing front
        P(5, 8, 3, 4, 1, 10),   # medium green sphere
        P(2, 0, 4, 0, 2, 4),    # tiny cyan cylinder, yellow floor, red wall
        P(3, 1, 6, 7, 3, 12),   # huge purple capsule, green floor, orange wall
        P(0, 5, 2, 2, 0, 7),    # small yellow cube, red floor, blue wall
        P(8, 9, 5, 4, 1, 0),    # medium blue sphere, gray floor, brown wall
    ]
    z = sample(model, vocab, prompts, mu_s, sd_s, dev, steps=args.steps,
               cfg_scale=args.cfg, seed=args.seed)
    imgs = decode(tok, z, 64)
    arr = imgs.permute(0, 2, 3, 1).cpu().numpy()
    save_grid([arr[i] for i in range(arr.shape[0])], args.out)

    # 2) 任意分辨率：同一个 π 在 128×128 网格上求值
    z2 = sample(model, vocab, prompts[:4], mu_s, sd_s, dev, steps=args.steps,
                cfg_scale=args.cfg, seed=args.seed + 1)
    hi = decode(tok, z2, 128)
    hi = F.interpolate(hi, size=(64, 64), mode="bilinear", align_corners=False)
    save_grid([hi[i].permute(1, 2, 0).cpu().numpy() for i in range(4)],
              args.out.replace(".png", "_arbitrary_res.png"))

    # 3) 自适应长度：同一个 π，截断到前 k 个基元
    rows = []
    for k in (4, 8, 16, 32):
        im = decode(tok, z2[:4], 64, k=k)
        a = im.permute(0, 2, 3, 1).cpu().numpy()
        rows.extend([a[i] for i in range(4)])
    save_grid(rows, args.out.replace(".png", "_token_budget.png"))

    # 4) 概念求交：两个条件的速度场相加（真正的组合生成）
    #    对照组：只用 c1 / 只用 c2 / 求交（c1∩c2）
    c1 = P(5, 8, 0, 4, 0, 7)   # 红立方
    c2 = P(5, 8, 4, 4, 1, 7)   # 青球（同场景，只换物体 色/形状）
    zs = []
    for seed in range(3):
        zs.append(sample(model, vocab, [c1], mu_s, sd_s, dev, steps=args.steps,
                         cfg_scale=args.cfg, seed=seed))
        zs.append(sample(model, vocab, [c2], mu_s, sd_s, dev, steps=args.steps,
                         cfg_scale=args.cfg, seed=seed))
        zs.append(sample_multi(model, vocab, [[c1], [c2]], mu_s, sd_s, dev,
                               steps=args.steps, cfg_scale=args.cfg, seed=seed))
    zcat = torch.cat(zs, dim=0)
    im = decode(tok, zcat, 64)
    a = im.permute(0, 2, 3, 1).cpu().numpy()
    save_grid([a[i] for i in range(a.shape[0])], args.out.replace(".png", "_compose.png"))
    print("compose 布局：每 3 张一组 = [仅 c1, 仅 c2, c1∩c2]，共 3 个种子")


if __name__ == "__main__":
    main()
