"""v2 统一训练入口（提速版）：与 train_v2.py 逻辑一致，仅做性能优化。

优化点（不改训练语义）：
1) 去掉每步 GPU→CPU 同步：loss 写入预分配的 GPU 缓冲，仅在记录步 `.item()`。
2) EMA 降频（--ema_every，默认 10 步更新一次）。
3) cudnn.benchmark + TF32（float32_matmul high）。
4) 可选 torch.compile（--compile），编译模型用于前向，EMA/保存仍用原模型。
5) 可选 channels_last 不需要（无卷积）。

其余参数/产物（model.pt / loss.csv / RESULT 行）与 train_v2.py 完全一致，便于对比。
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


def make_text_source(args, cfg, n, device):
    if getattr(args, "text_npz", ""):
        z = np.load(args.text_npz)
        emb = torch.from_numpy(z["emb"]).to(device)
        pooled = torch.from_numpy(z["pooled"]).to(device)
        mask = torch.from_numpy(z["mask"]).to(device)
        nel = torch.from_numpy(z["null_emb"]).to(device)
        npo = torch.from_numpy(z["null_pooled"]).to(device)
        nmk = torch.from_numpy(z["null_mask"]).to(device)
        cfg.text_dim = int(emb.shape[-1])
        cfg.text_len = int(emb.shape[1])

        def get(idx):
            return emb[idx].float(), pooled[idx].float(), mask[idx], (nel.float(), npo.float(), nmk)

        return get, cfg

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
    ap.add_argument("--text_npz", default="", help="预计算文本嵌入 npz（提供则跳过 CLIP 编码）")
    ap.add_argument("--aux", default="")
    ap.add_argument("--w_con", type=float, default=0.1)
    ap.add_argument("--w_gc", type=float, default=0.2)
    ap.add_argument("--pcgrad", action="store_true")
    ap.add_argument("--out", default="runs/v2/pi")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--n_concepts", type=int, default=8)
    ap.add_argument("--match_params_to", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_hours", type=float, default=10.0)
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--ema_every", type=int, default=10, help="每 N 步更新一次 EMA")
    ap.add_argument("--compile", action="store_true", help="torch.compile 模型前向")
    ap.add_argument("--log_every", type=int, default=500)
    ap.add_argument("--ckpt_every", type=int, default=0, help="每 N 步存一次可续训 checkpoint（0=不存）")
    ap.add_argument("--resume", default="", help="从 ckpt.pt 续训")
    args = ap.parse_args()

    set_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    if args.synthetic:
        N = args.limit or 256
        Tok = torch.randn(N, 64, 64)
        man = {"synthetic": True, "n": N}
    else:
        man = json.load(open(os.path.join(os.path.dirname(args.data), "manifest.json"), encoding="utf-8"))
        Ld = torch.from_numpy(np.load(args.data)).float()
        cmean = torch.tensor(man["latent_channel_mean"]).view(1, 4, 1, 1)
        cstd = torch.tensor(man["latent_channel_std"]).view(1, 4, 1, 1)
        Tok = patchify((Ld - cmean) / cstd)
        if args.limit > 0:
            Tok = Tok[:args.limit]
    Tok = Tok.to(dev)
    N = Tok.shape[0]

    cfg = ArmConfig(n_tokens=64, token_dim=64, text_dim=768, text_len=16,
                    width=args.width, depth=args.depth, heads=args.heads,
                    n_concepts=args.n_concepts)
    if args.match_params_to > 0:
        best_w, best_n = match_width(
            lambda w: build_arm(args.arm, ArmConfig(**{**cfg.__dict__, "width": w})),
            args.match_params_to)
        cfg.width = best_w
        if cfg.width % cfg.heads != 0:
            for h in range(cfg.heads, 0, -1):
                if cfg.width % h == 0:
                    cfg.heads = h
                    break
        print(f"[param-match] {args.arm} width→{best_w} params≈{best_n/1e6:.2f}M (target {args.match_params_to/1e6:.2f}M)")

    get_text, cfg = make_text_source(args, cfg, N, dev)

    model = build_arm(args.arm, cfg).to(dev)
    print(f"arm={args.arm} params={count_params(model)/1e6:.2f}M w{cfg.width} L{cfg.depth} "
          f"text={args.text_mode}(dim{cfg.text_dim},len{cfg.text_len}) aux={args.aux or '-'} "
          f"pcgrad={args.pcgrad} compile={args.compile} ema_every={args.ema_every}")

    fwd = model
    if args.compile:
        fwd = torch.compile(model)

    aux_on = set(x.strip() for x in args.aux.split(",") if x.strip())
    if aux_on and args.arm != "pi":
        print("WARNING: aux 损失只对 pi 生效，忽略。"); aux_on = set()
    concept_tgt = concept_targets_for(N, cfg.n_concepts, seed=args.seed, device=dev)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=(dev.type == "cuda"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    ema = EMA(model, decay=args.ema_decay)

    start_step = 0
    resume_loss = None
    if args.resume and os.path.exists(args.resume):
        _p = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(_p["model"])
        if "opt" in _p:
            try: opt.load_state_dict(_p["opt"])
            except Exception as e: print("[resume] opt load skipped:", e, flush=True)
        if "sched" in _p:
            try: sched.load_state_dict(_p["sched"])
            except Exception as e: print("[resume] sched load skipped:", e, flush=True)
        for k, v in _p.get("ema_shadow", {}).items():
            if k in ema.shadow:
                ema.shadow[k].copy_(v.float())
        start_step = int(_p.get("step", 0))
        resume_loss = _p.get("loss", None)
        print(f"[resume] from {args.resume} start_step={start_step}", flush=True)

    def save_ckpt_now(step, loss_cpu=None):
        payload = {"model": model.state_dict(), "opt": opt.state_dict(),
                   "sched": sched.state_dict(),
                   "ema_shadow": {k: v for k, v in ema.shadow.items()}, "step": step}
        if loss_cpu is not None:
            payload["loss"] = loss_cpu
        tmp = os.path.join(args.out, "ckpt.pt.tmp")
        torch.save(payload, tmp)
        os.replace(tmp, os.path.join(args.out, "ckpt.pt"))

    from pi.train.losses_v2 import flow_loss, siglip_pairwise, concept_bce

    # 关键①：loss 曲线写 GPU 缓冲，避免每步 .item() 同步
    loss_buf = torch.zeros(args.steps, device=dev)
    if resume_loss is not None and start_step > 0:
        _k = min(start_step, int(resume_loss.numel()))
        loss_buf[:_k] = resume_loss[:_k].to(dev)
    t0 = time.time()
    stopped = False
    step = start_step
    last_parts = {}          # 仅在记录步转 float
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
                v, info = fwd(zt, t, txt, text_mask=txt_mask, return_aux=True)
            else:
                v = fwd(zt, t, txt, text_mask=txt_mask)

        if want_aux:
            l_flow = flow_loss(v, target)
            loss = l_flow
            if "con" in aux_on:
                txt_pool_w = model.text_proj(txt_pool.float())
                l_con = siglip_pairwise(info["tokens"].mean(1), txt_pool_w)
                loss = loss + args.w_con * l_con
            if "gc" in aux_on:
                l_gc = concept_bce(info["g"], concept_tgt[idx])
                loss = loss + args.w_gc * l_gc
        else:
            loss, _parts = total_loss(v, target)
            l_flow = loss

        opt.zero_grad(set_to_none=True)
        if args.pcgrad and want_aux:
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
        if step % args.ema_every == 0:      # 关键②：EMA 降频
            ema.update(model)

        # 关键①：无同步写入
        loss_buf[step] = loss.detach()
        step += 1

        if args.ckpt_every and step % args.ckpt_every == 0:
            save_ckpt_now(step, loss_buf[:step].detach().cpu())

        if step % args.log_every == 0 or step == 1:
            el = time.time() - t0
            its = step / el
            win = loss_buf[max(0, step - args.log_every):step].mean().item()   # 仅此处同步
            # 组件 loss 仅在此处转 float
            parts = {"flow": float(l_flow.detach())}
            if want_aux and "con" in aux_on:
                parts["con"] = float(l_con.detach())
            if want_aux and "gc" in aux_on:
                parts["gc"] = float(l_gc.detach())
            print(f"step {step:7d}/{args.steps} loss {win:.4f} "
                  f"parts={ {k:round(v,3) for k,v in parts.items()} } {el:.0f}s {its:.1f}it/s "
                  f"ETA_total≈{args.steps/max(its,1e-9)/3600:.2f}h", flush=True)
            if step >= 3 * args.log_every and its and args.steps / its / 3600.0 > args.max_hours:
                print(f"!! WARNING: 外推 > {args.max_hours}h，按约定停止上报。")
                stopped = True
                break

    ema.store(model); ema.copy_to(model)
    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "data_manifest": man,
                "steps_done": step, "args": vars(args)}, os.path.join(args.out, "model.pt"))
    losses = loss_buf[:step].cpu().numpy()
    with open(os.path.join(args.out, "loss.csv"), "w", encoding="utf-8") as f:
        f.write("step,loss\n")
        for i, l in enumerate(losses, 1):
            f.write(f"{i},{l:.6f}\n")
    dt = time.time() - t0
    print(f"\nsaved {args.out}/model.pt ({step} steps, {dt:.0f}s, {step/max(dt,1e-9):.2f} it/s)")
    print("RESULT:", "STOPPED_OVER_TIME" if stopped else "OK")


if __name__ == "__main__":
    main()
