"""P3 π generator 适配：A2-CB π-native tokenizer（32 slots × 20 维）。

对应 docs/72 预注册。固定 A2-CB tokenizer，训练 MMDiT-Micro 生成器：

- piG0：当前 MMDiT-Micro，无路由（baseline）
- piG1：MMDiTMicroRouting + build_pi_route_mask（按每个 slot 的 μ_x<0 / >=0 分左右）
- piG2：piG1 + condition-role 消融。A2-CB 的 token 是 [mu2,sigma2,h_s8,h_c8]，
  h_s/h_c 在同一个 token 内无法在 token 级分流；按任务允许的简化实现为
  **shape-only + 左右路由**（slot 只看本侧短语中的 shape 词 cube/cylinder/
  sphere/capsule；颜色词不看）。若短语无 shape 词（"a shape"）退回全部 token。
  这一简化会在 train_log/消息中明确标注。

训练细节与 scripts/train_gen_improved.py 一致：AdamW lr2e-4 wd0.01 cosine、
EMA0.9995、bf16 autocast、grad clip 1.0、batch64、text_drop0.1、omit_prob0。
P3 三臂均**不使用 probe loss**（probe 参数只为 CLI 兼容而保留）。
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pi.data.multiobject import (  # noqa: E402
    MultiObjectDataset,
    build_mo_vocab,
    render_text_mo,
)
from pi.models.ae_registry import load_ae  # noqa: E402
from pi.models.dit import DiTConfig, MMDiTMicro  # noqa: E402
from pi.models.dit_improved import (  # noqa: E402
    MMDiTMicroRouting,
    build_pi_route_mask,
    unit_check_pi_route_mask,
)
from pi.models.text_encoder import TextEncoder  # noqa: E402
from pi.utils.common import EMA, device, save_ckpt, set_seed  # noqa: E402

ARM_SPECS = {
    "piG0": dict(route=False, phrase_filter="all"),
    "piG1": dict(route=True, phrase_filter="all"),
    # piG2：见模块 docstring 的简化说明（shape-only + 左右路由）
    "piG2": dict(route=True, phrase_filter="shape"),
}


def render_batch(labels, vocab, text_len, omit_prob, text_drop, rng):
    texts, ids, msks = [], [], []
    for lab in labels:
        if text_drop > 0 and rng.random() < text_drop:
            text = "a shape"
        else:
            text = render_text_mo(lab, omit_prob, rng)
        i, m = vocab.encode(text, max_len=text_len)
        texts.append(text)
        ids.append(i)
        msks.append(m)
    return texts, np.asarray(ids, dtype=np.int64), np.asarray(msks, dtype=bool)


def encode_all(ae, imgs, labels, vocab, dev, batch=64):
    ds = MultiObjectDataset(imgs, labels, vocab, omit_prob=0.0, train=False, seed=0)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False, num_workers=0)
    zs, labs = [], []
    with torch.no_grad():
        for x, _, _, lab in dl:
            zs.append(ae.encode(x.to(dev)).cpu())
            labs.append(lab)
    return torch.cat(zs), torch.cat(labs)


def standardize(Z, mu_s, sd_s):
    return (Z - mu_s.view(1, 1, -1)) / sd_s.view(1, 1, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", type=str, default="piG0", choices=list(ARM_SPECS.keys()))
    ap.add_argument("--ae", type=str,
                    default=os.path.join(ROOT, "runs", "factorization", "tokenizers",
                                         "a2cb", "a2cb_ae.pt"))
    ap.add_argument("--steps", type=int, default=22000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--pref", type=str, default="data/prepared")
    ap.add_argument("--prefix", type=str, default="mo2_128")
    ap.add_argument("--width", type=int, default=None, help="默认 256")
    ap.add_argument("--depth", type=int, default=None, help="默认 8")
    ap.add_argument("--heads", type=int, default=None, help="默认 4")
    ap.add_argument("--text_len", type=int, default=24)
    ap.add_argument("--text_width", type=int, default=192)
    ap.add_argument("--text_depth", type=int, default=3)
    ap.add_argument("--omit_prob", type=float, default=0.0)
    ap.add_argument("--text_drop", type=float, default=0.1)
    ap.add_argument("--log_every", type=int, default=500)
    ap.add_argument("--train_limit", type=int, default=0)
    ap.add_argument("--val_limit", type=int, default=0)
    # 保留 train_gen_improved 的 probe 参数以便统一调度；P3 三臂不使用 probe loss。
    ap.add_argument("--probe_lambda", type=float, default=0.1)
    ap.add_argument("--probe_steps", type=int, default=1000)
    args = ap.parse_args()

    spec = ARM_SPECS[args.arm]
    width = args.width if args.width is not None else 256
    depth = args.depth if args.depth is not None else 8
    heads = args.heads if args.heads is not None else 4
    out = args.out or os.path.join("runs", "pi_adapt", f"{args.arm}_s{args.seed}")
    out = out if os.path.isabs(out) else os.path.join(ROOT, out)
    pref = args.pref if os.path.isabs(args.pref) else os.path.join(ROOT, args.pref)
    use_route = bool(spec["route"])
    phrase_filter = str(spec["phrase_filter"])
    os.makedirs(out, exist_ok=True)

    if use_route:
        unit_check_pi_route_mask()

    set_seed(args.seed)
    dev = device()
    tr_i = np.load(os.path.join(pref, f"{args.prefix}_train_imgs.npy"))
    tr_l = np.load(os.path.join(pref, f"{args.prefix}_train_labels.npy"))
    va_i = np.load(os.path.join(pref, f"{args.prefix}_val_imgs.npy"))
    va_l = np.load(os.path.join(pref, f"{args.prefix}_val_labels.npy"))
    if args.train_limit > 0:
        tr_i, tr_l = tr_i[:args.train_limit], tr_l[:args.train_limit]
    if args.val_limit > 0:
        va_i, va_l = va_i[:args.val_limit], va_l[:args.val_limit]

    vocab = build_mo_vocab()
    print(f"arm = {args.arm}  route={use_route}  phrase_filter={phrase_filter}  "
          f"train={len(tr_i)} val={len(va_i)}  device={dev}  vocab={len(vocab)}  seed={args.seed}")
    print(f"capacity: width={width} depth={depth} heads={heads}  (probe loss disabled)")

    ae, kind, acfg, mu_s, sd_s = load_ae(args.ae, dev)
    print(f"[ae] kind={kind} cfg={acfg}")
    Z, LAB = encode_all(ae, tr_i, tr_l, vocab, dev)
    Zva, LABva = encode_all(ae, va_i, va_l, vocab, dev)
    if Z.shape[0] < args.batch:
        raise ValueError(f"训练样本数 {Z.shape[0]} < batch {args.batch}，无法形成完整 batch")
    Zstd = standardize(Z, mu_s, sd_s)
    print(f"latent train {tuple(Z.shape)} val {tuple(Zva.shape)} "
          f"mean={Z.mean().item():.4f} std={Z.std().item():.4f}")

    # slot μ_x：真实 train latent 的 mu[:,k,0] 对样本取均值，常数 (K,) 缓存。
    slot_mu_x = Z[:, :, 0].mean(dim=0).float()
    left_n = int((slot_mu_x < 0).sum().item())
    right_n = int((slot_mu_x >= 0).sum().item())
    print(f"[slot_mu_x] K={slot_mu_x.numel()} left(μx<0)={left_n} right(μx>=0)={right_n} "
          f"range=[{slot_mu_x.min().item():.3f},{slot_mu_x.max().item():.3f}]")
    slot_path = os.path.join(out, "slot_mu_x.pt")
    torch.save({"slot_mu_x": slot_mu_x, "n_slots": int(slot_mu_x.numel()),
                "source": "mean(encode(train_imgs)[:, :, 0])",
                "n_train": int(Z.shape[0])}, slot_path)
    print(f"[slot_mu_x] saved {slot_path}")

    dcfg = DiTConfig(width=width, depth=depth, heads=heads, n_slots=Z.shape[1],
                     prim_dim=Z.shape[-1], text_len=args.text_len, text_width=args.text_width,
                     text_depth=args.text_depth, vocab_size=len(vocab))
    # 运行时元信息，供 eval/sample 识别路由类型；DiTConfig 本身没有这些字段。
    # pi_grid 表示 A2-CB π-native tokenizer 家族；route_mask 决定是否真的启用路由。
    dcfg.route_mask = bool(use_route)
    dcfg.route_kind = "pi_grid"
    dcfg.route_filter = phrase_filter if use_route else "all"

    tenc = TextEncoder(len(vocab), max_len=args.text_len, width=args.text_width,
                       depth=args.text_depth, heads=heads)
    model_cls = MMDiTMicroRouting if use_route else MMDiTMicro
    model = model_cls(dcfg, tenc).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"generator params = {n_params/1e6:.2f}M  n_slots={dcfg.n_slots} "
          f"prim_dim={dcfg.prim_dim} text_len={dcfg.text_len}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01,
                            fused=(dev.type == "cuda"))
    ema = EMA(model, decay=0.9995)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.steps, 1))

    Zd = Zstd.to(dev)
    LAB_np = LAB.numpy()
    text_rng = np.random.default_rng(args.seed + 12345)
    route_cache = {}

    def route_batch(texts):
        rows = []
        for tx in texts:
            key = (tx, phrase_filter)
            row = route_cache.get(key)
            if row is None:
                row = build_pi_route_mask([tx], vocab, args.text_len, slot_mu_x,
                                          device="cpu", phrase_filter=phrase_filter)[0]
                route_cache[key] = row
            rows.append(row)
        return torch.stack(rows, 0).to(dev)

    step = 0
    t0 = time.time()
    loss_acc = 0.0
    loss_n = 0
    last_flow = float("nan")
    while step < args.steps:
        perm = torch.randperm(Z.shape[0])
        for b0 in range(0, Z.shape[0] - args.batch + 1, args.batch):
            if step >= args.steps:
                break
            idx = perm[b0:b0 + args.batch]
            z1 = Zd[idx].float()
            b = z1.shape[0]
            texts, ids_np, msk_np = render_batch(
                LAB_np[idx.numpy()], vocab, args.text_len, args.omit_prob, args.text_drop, text_rng)
            ids = torch.from_numpy(ids_np).to(dev)
            msk = torch.from_numpy(msk_np).to(dev)
            z0 = torch.randn_like(z1)
            t = torch.sigmoid(torch.randn(b, device=dev) * 1.0).clamp(1e-3, 1 - 1e-3)
            tt = t[:, None, None]
            zt = (1 - tt) * z0 + tt * z1
            target = z1 - z0
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                if use_route:
                    v = model(zt, t, ids, msk, route_mask=route_batch(texts))
                else:
                    v = model(zt, t, ids, msk)
                loss = F.mse_loss(v.float(), target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model)
            sched.step()
            step += 1
            last_flow = float(loss.item())
            loss_acc += last_flow
            loss_n += 1
            if step % args.log_every == 0 or step == 1 or step == args.steps:
                el = max(time.time() - t0, 1e-6)
                print(f"step {step:6d}/{args.steps} flow {loss_acc/max(loss_n,1):.4f} "
                      f"{el:.0f}s ({step/el:.2f} it/s)", flush=True)
                loss_acc = 0.0
                loss_n = 0

    extra = {
        "dcfg": dcfg.__dict__,
        "vocab": vocab.itos,
        "stats": (mu_s, sd_s),
        "ae": args.ae,
        "ae_cfg": acfg,
        "ae_kind": kind,
        "args": vars(args),
        "arm": args.arm,
        "route_mask": bool(use_route),
        "route_kind": dcfg.route_kind,
        "route_filter": dcfg.route_filter,
        "slot_mu_x": slot_mu_x,
        "slot_mu_x_path": os.path.abspath(slot_path),
        "params": int(n_params),
        "final_loss": last_flow,
        "final_flow_loss": last_flow,
        "repr": f"{kind}_ae",
    }
    gen_path = os.path.join(out, "gen.pt")
    save_ckpt(gen_path, model, ema=ema, step=step, extra=extra)
    print(f"final loss = {last_flow:.4f}")
    print("saved", gen_path)

    log = {
        "arm": args.arm,
        "params": int(n_params),
        "route_mask": bool(use_route),
        "route_kind": dcfg.route_kind,
        "route_filter": dcfg.route_filter,
        "slot_mu_x_left": left_n,
        "slot_mu_x_right": right_n,
        "final_loss": last_flow,
        "dcfg": dcfg.__dict__,
        "args": vars(args),
    }
    with open(os.path.join(out, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
