"""v2 统一训练入口：三臂 × 文本模式 × 辅助损失（π）。

- 数据：真实 VAE latent（--data），或 --synthetic 随机 token（冒烟/自检）。
- 文本：none（无条件，零向量）/ rand（随机嵌入，冒烟算子通路）/ clip（冻结 CLIP，云端用）。
- 辅助（仅 π）：--aux con,gc（对比 + 概念）；op（成对编辑）需配对数据，暂不自动开。
- 参数对齐：--match_params_to N 会自动搜 width 使总参数接近 N。
- 时间红线：按实测 it/s 外推，若单次 > --max_hours（默认 10h）则停止并打印 OVER_TIME。

示例（云端真实训练）：
    python train_v2.py --data latents.npy --arm pi --text_mode clip --captions caps.json \
        --aux con,gc --steps 300000 --batch 32 --match_params_to 60000000 --out runs/...
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pi.models.arms_v2 import ArmConfig, build_arm, count_params
from pi.models.latent_patch import patchify
from pi.models.param_match import match_width
from pi.train.losses_v2 import total_loss, pcgrad_backward
from pi.utils.common import EMA, set_seed

AUX_KEYS = ("con", "gc", "op")


def make_text_source(args, cfg, n, device):
    """返回 (get_batch_text, dims)，get_batch_text(idx)->(txt, txt_pooled, mask, null)."""
    if args.text_mode == "clip":
        from pi.models.text_encoder_clip import FrozenCLIPText
        caps = json.load(open(args.captions_file, encoding="utf-8"))
        cliper = FrozenCLIPText(model_name=args.clip_model,
                                local_path=args.clip_path or None, device=str(device))
        cfg.text_dim = cliper.width
        cfg.text_len = 77
        emb, pooled, mask = cliper.encode(caps)
        null_emb, null_pooled, null_mask = cliper.encode([""] * 1)
        null_emb = null_emb.expand(1, -1, -1)

        def get(idx):
            return emb[idx], pooled[idx], mask[idx], (null_emb, null_pooled, null_mask)

        return get, cfg

    # none / rand：用随机嵌入池（无 CLIP）；none 全部置零
    L = cfg.text_len
    if args.text_mode == "none":
        pool = torch.zeros(n, L, cfg.text_dim, device=device)
    else:
        g = torch.Generator(device="cpu").manual_seed(args.seed + 7)
        pool = torch.randn(n, L, cfg.text_dim, generator=g).to(device) * 0.5
    pooled = pool.mean(1)
    null = (torch.zeros(1, L, cfg.text_dim, device=device), torch.zeros(1, cfg.text_dim, device=device), None)

    def get(idx):
        return pool[idx], pooled[idx], None, null

    return get, cfg


def concept_targets_for(n, c, seed=0, device="cpu"):
    g = torch.Generator(device="cpu").manual_seed(seed)
    return (torch.rand(n, c, generator=g) > 0.5).float().to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="pi", choices=["dit", "mmdit", "pi"])
    ap.add_argument("--data", default="")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--text_mode", default="none", choices=["none", "rand", "clip"])
    ap.add_argument("--captions_file", default="")
    ap.add_argument("--clip_model", default="openai/clip-vit-large-patch14")
    ap.add_argument("--clip_path", default="")
    ap.add_argument("--aux", default="", help="comma list of con,gc（op 需配对，暂不自动开）")
    ap.add_argument("--w_con", type=float, default=0.1)
    ap.add_argument("--w_gc", type=float, default=0.2)
    ap.add_argument("--pcgrad", action="store_true")
    ap.add_argument("--out", default=r"D:\Pi\runs\v2\pi")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--n_concepts", type=int, default=8)
    ap.add_argument("--match_params_to", type=int, default=0, help=">0 则自动搜 width 对齐总参数")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_hours", type=float, default=10.0)
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--log_every", type=int, default=500)
    args = ap.parse_args()

    set_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)

    # ---- 数据 token ----
    if args.synthetic:
        N = args.limit or 256
        Tok = torch.randn(N, 64, 64)
        man = {"synthetic": True, "n": N}
        print(f"[synthetic] tokens {tuple(Tok.shape)}")
    else:
        man = json.load(open(os.path.join(os.path.dirname(args.data), "manifest.json"), encoding="utf-8"))
        L = torch.from_numpy(np.load(args.data)).float()
        cmean = torch.tensor(man["latent_channel_mean"]).view(1, 4, 1, 1)
        cstd = torch.tensor(man["latent_channel_std"]).view(1, 4, 1, 1)
        Tok = patchify((L - cmean) / cstd)
        if args.limit > 0:
            Tok = Tok[:args.limit]
        print(f"tokens {tuple(Tok.shape)} from {args.data}")
    Tok = Tok.to(dev)
    N = Tok.shape[0]

    # ---- config / 可选参数对齐 ----
    cfg = ArmConfig(n_tokens=64, token_dim=64, text_dim=768, text_len=16,
                    width=args.width, depth=args.depth, heads=args.heads,
                    n_concepts=args.n_concepts)
    if args.match_params_to > 0:
        best_w, best_n = match_width(
            lambda w: build_arm(args.arm, ArmConfig(**{**cfg.__dict__, "width": w})),
            args.match_params_to)
        cfg.width = best_w
        if cfg.width % cfg.heads != 0:            # 搜出的宽度要能被 heads 整除
            for h in range(cfg.heads, 0, -1):
                if cfg.width % h == 0:
                    cfg.heads = h
                    break
        print(f"[param-match] {args.arm} width→{best_w} params≈{best_n/1e6:.2f}M (target {args.match_params_to/1e6:.2f}M)")

    # ---- text source（clip 会改 cfg.text_dim/len）----
    get_text, cfg = make_text_source(args, cfg, N, dev)

    model = build_arm(args.arm, cfg).to(dev)
    print(f"arm={args.arm} params={count_params(model)/1e6:.2f}M w{cfg.width} L{cfg.depth} "
          f"text={args.text_mode}(dim{cfg.text_dim},len{cfg.text_len}) aux={args.aux or '-'} pcgrad={args.pcgrad}")

    aux_on = set(x.strip() for x in args.aux.split(",") if x.strip())
    if aux_on and args.arm != "pi":
        print("WARNING: aux 损失只对 pi 生效，忽略。"); aux_on = set()
    concept_tgt = concept_targets_for(N, cfg.n_concepts, seed=args.seed, device=dev)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=(dev.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    ema = EMA(model, decay=args.ema_decay)

    loss_hist = []
    t0 = time.time()
    stopped = False
    step = 0
    while step < args.steps:
        idx = torch.randint(0, N, (args.batch,), device=dev)
        z1 = Tok[idx]
        z0 = torch.randn_like(z1)
        t = torch.sigmoid(torch.randn(args.batch, device=dev)).clamp(1e-3, 1 - 1e-3)
        tt = t[:, None, None]
        zt = (1 - tt) * z0 + tt * z1
        target = z1 - z0
        txt, txt_pool, txt_mask, _null = get_text(idx)

        want_aux = bool(aux_on) and args.arm == "pi"
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            if want_aux:
                v, info = model(zt, t, txt, text_mask=txt_mask, return_aux=True)
            else:
                v = model(zt, t, txt, text_mask=txt_mask)

        if want_aux:
            from pi.train.losses_v2 import flow_loss, siglip_pairwise, concept_bce
            l_flow = flow_loss(v, target)
            loss = l_flow
            parts = {"flow": float(l_flow.detach())}
            if "con" in aux_on:
                txt_pool_w = model.text_proj(txt_pool.float())
                l_con = siglip_pairwise(info["tokens"].mean(1), txt_pool_w)
                loss = loss + args.w_con * l_con
                parts["con"] = float(l_con.detach())
            if "gc" in aux_on:
                l_gc = concept_bce(info["g"], concept_tgt[idx])
                loss = loss + args.w_gc * l_gc
                parts["gc"] = float(l_gc.detach())
        else:
            loss, parts = total_loss(v, target)

        opt.zero_grad(set_to_none=True)
        if args.pcgrad and want_aux:
            from pi.train.losses_v2 import flow_loss, siglip_pairwise, concept_bce
            ls = [flow_loss(v, target)]
            if "con" in aux_on:
                ls.append(args.w_con * siglip_pairwise(info["tokens"].mean(1), model.text_proj(txt_pool.float())))
            if "gc" in aux_on:
                ls.append(args.w_gc * concept_bce(info["g"], concept_tgt[idx]))
            pcgrad_backward(ls, [p for p in model.parameters() if p.requires_grad])
        else:
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        ema.update(model)
        step += 1
        loss_hist.append(float(loss.detach()))

        if step % args.log_every == 0 or step == 1:
            el = time.time() - t0
            its = step / el
            print(f"step {step:7d}/{args.steps} loss {np.mean(loss_hist[-args.log_every:]):.4f} "
                  f"parts={ {k:round(v,3) for k,v in parts.items()} } {el:.0f}s {its:.1f}it/s "
                  f"ETA_total≈{args.steps/max(its,1e-9)/3600:.2f}h")
            if step >= 3 * args.log_every and its and args.steps / its / 3600.0 > args.max_hours:
                print(f"!! WARNING: 外推 > {args.max_hours}h，按约定停止上报。")
                stopped = True
                break

    ema.store(model); ema.copy_to(model)
    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "data_manifest": man,
                "steps_done": step, "args": vars(args)}, os.path.join(args.out, "model.pt"))
    with open(os.path.join(args.out, "loss.csv"), "w", encoding="utf-8") as f:
        f.write("step,loss\n")
        for i, l in enumerate(loss_hist, 1):
            f.write(f"{i},{l:.6f}\n")
    dt = time.time() - t0
    print(f"\nsaved {args.out}\\model.pt ({step} steps, {dt:.0f}s, {step/max(dt,1e-9):.2f} it/s)")
    print("RESULT:", "STOPPED_OVER_TIME" if stopped else "OK")


if __name__ == "__main__":
    main()
