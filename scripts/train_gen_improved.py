"""P2 G1 生成器消融训练：probe loss / 左右文本路由 / 容量对照（docs/65 §6.2）。

固定 T-VAE tokenizer（128², 8×8×10=640 latent），数据 mo2_128，MMDiT-Micro baseline。

臂定义
------
- gen0: 当前 MMDiT baseline（对照，G2=0.441）
- gen1: + 冻结 shape/hue 线性 probe 的 auxiliary latent loss（λ=--probe_lambda）
- gen2: + 左右物体文本路由（MMDiTMicroRouting + build_route_mask）
- gen3: gen1 + gen2
- gen4: gen3 + 容量对照（默认 w384/d12/heads4，参数约 2× baseline）

probe loss（GEN-1/3/4）
-----------------------
在**真实训练 latent**（按 ae ckpt stats 标准化后的 Z）上离线训练 4 个线性 probe：
left_shape(4) / right_shape(4) / left_hue(10) / right_hue(10)，输入为展平 640 维。
训练 generator 时每步：
    v = model(zt, t, text)
    x1_hat = zt + (1-t) * v          # rectified flow: zt=(1-t)z0+t z1, target=z1-z0
    CE(probe(x1_hat), 目标属性) × 4 取平均 × λ
probe 权重冻结，梯度只流回 generator。

产物
----
<out>/probes.pt（probe state + 精度）、<out>/gen.pt（兼容 eval_multiobject_res.py 的
dcfg/vocab/stats/ae/ae_kind/args 字段；state_dict 与 MMDiTMicro 严格同构）。

用法
----
    D:\\Pi\\.venv\\Scripts\\python.exe scripts\\train_gen_improved.py --arm gen3 \
        --out runs/gen_improve/gen3_s0
smoke:
    ... --arm gen0 --steps 3 --batch 4 --train_limit 32 --val_limit 8 \
        --out runs/p2_smoke/gen0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pi.data.multiobject import (  # noqa: E402
    MO_HUE_N,
    MO_SHAPE_N,
    MultiObjectDataset,
    build_mo_vocab,
    render_text_mo,
)
from pi.models.ae_registry import load_ae  # noqa: E402
from pi.models.dit import DiTConfig, MMDiTMicro  # noqa: E402
from pi.models.dit_improved import MMDiTMicroRouting, build_route_mask, unit_check_route_mask  # noqa: E402
from pi.models.text_encoder import TextEncoder  # noqa: E402
from pi.utils.common import EMA, device, save_ckpt, set_seed  # noqa: E402

# 每个臂的配置：probe loss / 文本路由 / 默认容量
ARM_SPECS = {
    "gen0": dict(probe=False, route=False, width=256, depth=8, heads=4),
    "gen1": dict(probe=True, route=False, width=256, depth=8, heads=4),
    "gen2": dict(probe=False, route=True, width=256, depth=8, heads=4),
    "gen3": dict(probe=True, route=True, width=256, depth=8, heads=4),
    "gen4": dict(probe=True, route=True, width=384, depth=12, heads=4),
}
PROBE_NAMES = ("left_shape", "right_shape", "left_hue", "right_hue")
PROBE_CLASSES = {"left_shape": MO_SHAPE_N, "right_shape": MO_SHAPE_N,
                 "left_hue": MO_HUE_N, "right_hue": MO_HUE_N}
PROBE_LABEL_COLS = {"left_shape": 1, "right_shape": 3, "left_hue": 0, "right_hue": 2}


class ProbeBank(nn.Module):
    """4 个独立线性 probe：输入 = 标准化 latent 的 flatten。"""

    def __init__(self, in_dim: int):
        super().__init__()
        self.left_shape = nn.Linear(in_dim, MO_SHAPE_N)
        self.right_shape = nn.Linear(in_dim, MO_SHAPE_N)
        self.left_hue = nn.Linear(in_dim, MO_HUE_N)
        self.right_hue = nn.Linear(in_dim, MO_HUE_N)

    def forward(self, x):
        return {name: getattr(self, name)(x) for name in PROBE_NAMES}


def render_batch(labels, vocab, text_len, omit_prob, text_drop, rng):
    """按 train_gen_ae.py 同款规则生成文本，并返回 texts（路由 mask 需要）。"""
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
    """离线 encode 图片 → (N, K, C) 后验均值（train_gen_ae.py 同款）。"""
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


def train_probes(Zstd, LAB, dev, steps=1000, lr=1e-3, seed=0, batch=256, verbose=True):
    """在冻结的真实 latent 上训练 4 个线性 probe（Adam，固定 steps）。"""
    X = Zstd.reshape(Zstd.shape[0], -1).float().to(dev)
    targets = {k: torch.from_numpy(np.ascontiguousarray(LAB[:, PROBE_LABEL_COLS[k]])).long().to(dev)
               for k in PROBE_NAMES}
    probe = ProbeBank(X.shape[1]).to(dev)
    opt = torch.optim.Adam(probe.parameters(), lr=lr)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n = X.shape[0]
    bs = min(batch, n)
    last = float("nan")
    for it in range(steps):
        idx = torch.randint(0, n, (bs,), generator=gen).to(dev)
        logits = probe(X[idx])
        loss = sum(F.cross_entropy(logits[k], targets[k][idx]) for k in PROBE_NAMES) / len(PROBE_NAMES)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        last = float(loss.item())
    for p in probe.parameters():
        p.requires_grad_(False)
    probe.eval()
    if verbose:
        print(f"[probe] trained {steps} steps (Adam lr={lr}, batch={bs})  final CE={last:.4f}")
    return probe, last


@torch.no_grad()
def probe_metrics(probe, Zstd, LAB, dev):
    X = Zstd.reshape(Zstd.shape[0], -1).float().to(dev)
    logits = probe(X)
    out = {}
    for k in PROBE_NAMES:
        y = torch.from_numpy(np.ascontiguousarray(LAB[:, PROBE_LABEL_COLS[k]])).long().to(dev)
        pred = logits[k].argmax(dim=-1)
        out[k] = float((pred == y).float().mean().item())
    out["mean"] = float(np.mean([out[k] for k in PROBE_NAMES]))
    return out


def make_model(arm, args, dcfg, tenc, dev):
    cls = MMDiTMicroRouting if ARM_SPECS[arm]["route"] else MMDiTMicro
    return cls(dcfg, tenc).to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", type=str, default="gen0", choices=list(ARM_SPECS.keys()))
    ap.add_argument("--ae", type=str,
                    default=os.path.join(ROOT, "runs", "controlled_bench", "tokenizers", "128",
                                         "tvae", "tvae_ae.pt"))
    ap.add_argument("--steps", type=int, default=22000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--pref", type=str, default="data/prepared")
    ap.add_argument("--prefix", type=str, default="mo2_128")
    ap.add_argument("--probe_lambda", type=float, default=0.1)
    ap.add_argument("--probe_steps", type=int, default=1000)
    ap.add_argument("--probe_lr", type=float, default=1e-3)
    ap.add_argument("--probe_batch", type=int, default=256)
    ap.add_argument("--width", type=int, default=None, help="默认 gen0-3=256，gen4=384")
    ap.add_argument("--depth", type=int, default=None, help="默认 gen0-3=8，gen4=12")
    ap.add_argument("--heads", type=int, default=None, help="默认 4")
    ap.add_argument("--text_len", type=int, default=24)
    ap.add_argument("--text_width", type=int, default=192)
    ap.add_argument("--text_depth", type=int, default=3)
    ap.add_argument("--omit_prob", type=float, default=0.0)
    ap.add_argument("--text_drop", type=float, default=0.1)
    ap.add_argument("--log_every", type=int, default=500)
    ap.add_argument("--train_limit", type=int, default=0, help="smoke 用：只用前 N 张训练图（0=全部）")
    ap.add_argument("--val_limit", type=int, default=0, help="smoke 用：只用前 N 张验证图（0=全部）")
    args = ap.parse_args()

    spec = ARM_SPECS[args.arm]
    width = args.width if args.width is not None else spec["width"]
    depth = args.depth if args.depth is not None else spec["depth"]
    heads = args.heads if args.heads is not None else spec["heads"]
    out = args.out or os.path.join("runs", "gen_improve", f"{args.arm}_s{args.seed}")
    out = out if os.path.isabs(out) else os.path.join(ROOT, out)
    pref = args.pref if os.path.isabs(args.pref) else os.path.join(ROOT, args.pref)
    use_probe = bool(spec["probe"])
    use_route = bool(spec["route"])
    os.makedirs(out, exist_ok=True)

    if use_route:
        # 启动即验证路由 mask 语义（左 slot→右短语 -inf、左 slot→左短语 0）。
        unit_check_route_mask()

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
    print(f"arm = {args.arm}  probe_loss={use_probe}  route_mask={use_route}  "
          f"train={len(tr_i)} val={len(va_i)}  device={dev}  vocab={len(vocab)}  seed={args.seed}")
    print(f"capacity: width={width} depth={depth} heads={heads}")

    ae, kind, acfg, mu_s, sd_s = load_ae(args.ae, dev)
    print(f"[ae] kind={kind} cfg={acfg}")

    Z, LAB = encode_all(ae, tr_i, tr_l, vocab, dev)
    Zva, LABva = encode_all(ae, va_i, va_l, vocab, dev)
    if Z.shape[0] < args.batch:
        raise ValueError(f"训练样本数 {Z.shape[0]} < batch {args.batch}，无法形成完整 batch")
    Zstd = standardize(Z, mu_s, sd_s)
    Zva_std = standardize(Zva, mu_s, sd_s)
    print(f"latent train {tuple(Z.shape)}  val {tuple(Zva.shape)}  "
          f"mean={Z.mean().item():.4f} std={Z.std().item():.4f}")

    # ---- 离线训练 4 个线性 probe（冻结；gen0/gen2 也训练，用于统一诊断/落盘）----
    probe_path = os.path.join(out, "probes.pt")
    probe, probe_final_ce = train_probes(
        Zstd, LAB, dev, steps=args.probe_steps, lr=args.probe_lr, seed=args.seed,
        batch=args.probe_batch)
    tr_acc = probe_metrics(probe, Zstd, LAB, dev)
    va_acc = probe_metrics(probe, Zva_std, LABva, dev)
    print("[probe] train acc " + "  ".join(f"{k}={tr_acc[k]:.3f}" for k in PROBE_NAMES) +
          f"  mean={tr_acc['mean']:.3f}")
    print("[probe] val   acc " + "  ".join(f"{k}={va_acc[k]:.3f}" for k in PROBE_NAMES) +
          f"  mean={va_acc['mean']:.3f}")
    torch.save({
        "state": probe.state_dict(),
        "in_dim": int(Zstd.shape[1] * Zstd.shape[2]),
        "classes": PROBE_CLASSES,
        "label_cols": PROBE_LABEL_COLS,
        "probe_steps": args.probe_steps,
        "probe_lr": args.probe_lr,
        "probe_final_ce": probe_final_ce,
        "train_acc": tr_acc,
        "val_acc": va_acc,
        "ae": args.ae,
        "stats": (mu_s, sd_s),
        "note": "输入 = ae stats 标准化后的 latent flatten；probe 权重冻结。",
    }, probe_path)
    print(f"[probe] saved {probe_path}")

    # ---- generator ----
    dcfg = DiTConfig(width=width, depth=depth, heads=heads, n_slots=Z.shape[1],
                     prim_dim=Z.shape[-1], text_len=args.text_len, text_width=args.text_width,
                     text_depth=args.text_depth, vocab_size=len(vocab))
    # 供 eval/sample 识别采样时是否需要构造路由 mask（DiTConfig 之外的运行时元信息）。
    dcfg.route_mask = bool(use_route)
    tenc = TextEncoder(len(vocab), max_len=args.text_len, width=args.text_width,
                       depth=args.text_depth, heads=heads)
    model = make_model(args.arm, args, dcfg, tenc, dev)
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

    # 路由 mask 按文本字符串缓存（同一文本的 mask 完全相同，避免每步重复构造）。
    route_cache = {}
    def route_batch(texts):
        rows = []
        for tx in texts:
            row = route_cache.get(tx)
            if row is None:
                row = build_route_mask([tx], vocab, args.text_len, dcfg.n_slots,
                                       device="cpu")[0]
                route_cache[tx] = row
            rows.append(row)
        return torch.stack(rows, 0).to(dev)

    step = 0
    t0 = time.time()
    flow_acc = 0.0
    probe_ce_acc = 0.0
    loss_acc = 0.0
    loss_n = 0
    last_flow = last_probe = last_total = float("nan")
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
                flow_loss = F.mse_loss(v.float(), target)

            loss = flow_loss
            probe_ce = None
            if use_probe:
                # rectified flow: zt=(1-t)z0+t z1, target=z1-z0 → x1_hat=zt+(1-t)v
                x1_hat = zt.float() + (1 - t.float())[:, None, None] * v.float()
                logits = probe(x1_hat.reshape(b, -1))
                ce = sum(F.cross_entropy(logits[k], torch.from_numpy(
                    np.ascontiguousarray(LAB_np[idx.numpy()][:, PROBE_LABEL_COLS[k]])).long().to(dev))
                    for k in PROBE_NAMES) / len(PROBE_NAMES)
                probe_ce = ce
                loss = flow_loss + args.probe_lambda * ce

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model)
            sched.step()
            step += 1
            last_flow = float(flow_loss.item())
            if probe_ce is not None:
                last_probe = float(probe_ce.item())
            last_total = float(loss.item())
            flow_acc += last_flow
            probe_ce_acc += 0.0 if probe_ce is None else last_probe
            loss_acc += last_total
            loss_n += 1
            if step % args.log_every == 0 or step == 1 or step == args.steps:
                el = max(time.time() - t0, 1e-6)
                msg = (f"step {step:6d}/{args.steps} flow {flow_acc/max(loss_n,1):.4f}")
                if use_probe:
                    msg += f" probe_ce {probe_ce_acc/max(loss_n,1):.4f} total {loss_acc/max(loss_n,1):.4f}"
                msg += f" {el:.0f}s ({step/el:.2f} it/s)"
                print(msg, flush=True)
                flow_acc = probe_ce_acc = loss_acc = 0.0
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
        "probes_path": os.path.abspath(probe_path),
        "params": int(n_params),
        "final_loss": last_total,
        "final_flow_loss": last_flow,
        "final_probe_ce": None if not use_probe else last_probe,
        "probe_lambda": args.probe_lambda if use_probe else 0.0,
        "repr": f"{kind}_ae",
    }
    gen_path = os.path.join(out, "gen.pt")
    save_ckpt(gen_path, model, ema=ema, step=step, extra=extra)
    print(f"final loss = {last_total:.4f}  (flow={last_flow:.4f}"
          + (f", probe_ce={last_probe:.4f}" if use_probe else "") + ")")
    print("saved", gen_path)

    log = {
        "arm": args.arm,
        "route_mask": bool(use_route),
        "params": int(n_params),
        "final_loss": last_total,
        "final_flow_loss": last_flow,
        "final_probe_ce": None if not use_probe else last_probe,
        "probe": {"final_ce": probe_final_ce, "train_acc": tr_acc, "val_acc": va_acc},
        "dcfg": dcfg.__dict__,
        "args": vars(args),
    }
    with open(os.path.join(out, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
