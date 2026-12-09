"""docs/29 C1/C2 生成器训练（统一 π / patch-AE 两种表征，其余完全对齐 mo2 配方）。

与 scripts/train_gen_mo.py / train_gen_tpatch.py 相同：MMDiT-Micro(width256/depth8/heads4)、
22000 步 / batch64 / lr2e-4 / text_drop0.1 / omit_prob0 / EMA、flow-matching。
唯一差别：数据换成 {prefix}_train（C1 单物体 / C2 三物体），文本用
pi.data.multiobject_v4.render_text_task。

用法::
  π:      & $py scripts\\train_gen_v4.py --task c1 --repr pi  --prefix c1 --tokenizer runs/tokenizer_c1/tokenizer.pt --out runs/gen_c1_pi_s0 --seed 0
  patch:  & $py scripts\\train_gen_v4.py --task c1 --repr patch --prefix c1 --ae runs/tokenizer_patch_c1/patch_ae.pt --out runs/gen_c1_b2_s0 --seed 0
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r"D:\Pi")
from pi.data.multiobject import build_mo_vocab  # noqa: E402
from pi.data.multiobject_v4 import TaskDataset, render_text_task  # noqa: E402
from pi.models.dit import DiTConfig, MMDiTMicro  # noqa: E402
from pi.models.func_tokenizer import FuncConfig, FuncTokenizer  # noqa: E402
from pi.models.patch_ae import PatchAE, PatchAEConfig  # noqa: E402
from pi.models.text_encoder import TextEncoder  # noqa: E402
from pi.utils.common import EMA, device, save_ckpt, set_seed  # noqa: E402


def pack(mu, sigma, h):
    return torch.cat([mu, sigma, h], dim=-1)


def render_batch(task, labels, vocab, omit_prob, text_drop, rng):
    ids, msks = [], []
    for lab in labels:
        if text_drop > 0 and rng.random() < text_drop:
            text = "a shape"
        else:
            text = render_text_task(task, lab, omit_prob, rng)
        i, m = vocab.encode(text)
        ids.append(i); msks.append(m)
    return np.asarray(ids, dtype=np.int64), np.asarray(msks, dtype=bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["c1", "c2"], required=True)
    ap.add_argument("--repr", choices=["pi", "patch", "a2cb"], required=True)
    ap.add_argument("--prefix", type=str, required=True)
    ap.add_argument("--tokenizer", type=str, default=None)
    ap.add_argument("--ae", type=str, default=None)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--steps", type=int, default=22000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--text_len", type=int, default=24)
    ap.add_argument("--text_width", type=int, default=192)
    ap.add_argument("--text_depth", type=int, default=3)
    ap.add_argument("--omit_prob", type=float, default=0.0)
    ap.add_argument("--text_drop", type=float, default=0.1)
    ap.add_argument("--prep", type=str, default=r"D:\Pi\data\prepared")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)
    dev = device()
    tr_i = np.load(os.path.join(args.prep, f"{args.prefix}_train_imgs.npy"))
    tr_l = np.load(os.path.join(args.prep, f"{args.prefix}_train_labels.npy"))
    vocab = build_mo_vocab()
    ds = TaskDataset(args.task, tr_i, tr_l, vocab, omit_prob=args.omit_prob,
                     train=True, seed=args.seed)
    print(f"train images={len(ds)} dev={dev} vocab={len(vocab)} task={args.task} "
          f"repr={args.repr} seed={args.seed}")

    if args.repr == "pi":
        assert args.tokenizer, "π repr 需要 --tokenizer"
        ck = torch.load(args.tokenizer, map_location="cpu", weights_only=False)
        fcfg = FuncConfig(**ck["cfg"])
        tok = FuncTokenizer(fcfg).to(dev); tok.load_state_dict(ck["model"]); tok.eval()
        for p in tok.parameters():
            p.requires_grad_(False)

        def encode_all(dataset):
            zs, labs = [], []
            dl = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=False)
            with torch.no_grad():
                for x, _, _, lab in dl:
                    mu, sigma, h, _ = tok.encode(x.to(dev))
                    zs.append(pack(mu, sigma, h).cpu()); labs.append(lab)
            return torch.cat(zs), torch.cat(labs)

        Z, LAB = encode_all(ds)
        mu_s = Z.mean(dim=(0, 1)); sd_s = Z.std(dim=(0, 1)).clamp_min(1e-4)
        extra_common = {"fcfg": fcfg.__dict__, "repr": "pi_func"}
    elif args.repr == "patch":
        assert args.ae, "patch repr 需要 --ae"
        ack = torch.load(args.ae, map_location="cpu", weights_only=False)
        acfg = PatchAEConfig(**ack["cfg"])
        ae = PatchAE(acfg).to(dev); ae.load_state_dict(ack["model"]); ae.eval()
        for p in ae.parameters():
            p.requires_grad_(False)
        mu_s, sd_s = ack["stats"]
        mu_s = mu_s if isinstance(mu_s, torch.Tensor) else torch.tensor(mu_s)
        sd_s = sd_s if isinstance(sd_s, torch.Tensor) else torch.tensor(sd_s)

        def encode_all(dataset):
            zs, labs = [], []
            dl = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=False)
            with torch.no_grad():
                for x, _, _, lab in dl:
                    zs.append(ae.encode(x.to(dev)).cpu()); labs.append(lab)
            return torch.cat(zs), torch.cat(labs)

        Z, LAB = encode_all(ds)
        extra_common = {"ae": args.ae, "ae_cfg": acfg.__dict__, "repr": "patch_ae"}
    else:  # a2cb：任意 AE（走 ae_registry，按 ckpt 的 kind 分派）
        from pi.models.ae_registry import load_ae
        assert args.ae, "a2cb repr 需要 --ae"
        ae, _akind, _acfg, mu_s, sd_s = load_ae(args.ae, dev)

        def encode_all(dataset):
            zs, labs = [], []
            dl = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=False)
            with torch.no_grad():
                for x, _, _, lab in dl:
                    zs.append(ae.encode(x.to(dev)).cpu()); labs.append(lab)
            return torch.cat(zs), torch.cat(labs)

        Z, LAB = encode_all(ds)
        extra_common = {"ae": args.ae, "ae_cfg": _acfg, "repr": "a2cb", "ae_kind": _akind}

    print("latent", tuple(Z.shape), "mean", round(Z.mean().item(), 4),
          "std", round(Z.std().item(), 4))

    dcfg = DiTConfig(width=args.width, depth=args.depth, heads=args.heads,
                     n_slots=Z.shape[1], prim_dim=Z.shape[2], text_len=args.text_len,
                     text_width=args.text_width, text_depth=args.text_depth,
                     vocab_size=len(vocab))
    tenc = TextEncoder(len(vocab), max_len=args.text_len, width=args.text_width,
                       depth=args.text_depth, heads=args.heads)
    model = MMDiTMicro(dcfg, tenc).to(dev)
    print(f"generator params={sum(p.numel() for p in model.parameters())/1e6:.2f}M "
          f"n_slots={dcfg.n_slots} prim_dim={dcfg.prim_dim}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01,
                            fused=(dev.type == "cuda"))
    ema = EMA(model, decay=0.9995)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    Zd = Z.to(dev); mu_s_d = mu_s.to(dev); sd_s_d = sd_s.to(dev)
    LAB_np = LAB.numpy()
    text_rng = np.random.default_rng(args.seed + 12345)

    step = 0; t0 = time.time(); loss_acc = 0.0; loss_n = 0
    while step < args.steps:
        perm = torch.randperm(Z.shape[0])
        for b0 in range(0, Z.shape[0] - args.batch + 1, args.batch):
            if step >= args.steps:
                break
            idx = perm[b0:b0 + args.batch]
            z1 = ((Zd[idx] - mu_s_d) / sd_s_d).float()
            b = z1.shape[0]
            ids_np, msk_np = render_batch(args.task, LAB_np[idx.numpy()], vocab,
                                          args.omit_prob, args.text_drop, text_rng)
            ids = torch.from_numpy(ids_np).to(dev); msk = torch.from_numpy(msk_np).to(dev)
            z0 = torch.randn_like(z1)
            t = torch.sigmoid(torch.randn(b, device=dev) * 1.0).clamp(1e-3, 1 - 1e-3)
            tt = t[:, None, None]
            zt = (1 - tt) * z0 + tt * z1
            target = z1 - z0
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                v = model(zt, t, ids, msk)
                loss = F.mse_loss(v.float(), target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); ema.update(model); sched.step()
            step += 1
            loss_acc += float(loss.item()); loss_n += 1
            if step % 500 == 0 or step == 1:
                el = time.time() - t0
                print(f"step {step:6d}/{args.steps} loss {loss_acc/max(loss_n,1):.4f} "
                      f"{el:.0f}s ({step/el:.2f} it/s) lr {sched.get_last_lr()[0]:.2e}",
                      flush=True)
                loss_acc = 0.0; loss_n = 0

    os.makedirs(args.out, exist_ok=True)
    extra = {"dcfg": dcfg.__dict__, "vocab": vocab.itos, "stats": (mu_s, sd_s),
             "args": vars(args), **extra_common}
    save_ckpt(os.path.join(args.out, "gen.pt"), model, ema=ema, step=step, extra=extra)
    print("saved", os.path.join(args.out, "gen.pt"))


if __name__ == "__main__":
    main()
