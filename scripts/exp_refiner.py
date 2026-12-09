"""解码端 conv refiner 实验（cross-cell 感受野）。

思路：铺图 + 重叠融合后仍残留接缝/高频损失。用一个**全卷积残差精修器**（感受野跨格，
天然跨 cell）在 train 场景上学习 tiled_recon → GT 的映射，val 上测泛化。
对照：baseline(非重叠) / overlap_s16 / baseline+refiner / overlap_s16+refiner。

诚实前提：这是"数据驱动修复"，需 train/val 分离看是否泛化（不是纯记忆）。
诊断器全程打点，存 JSON + 对比图。
"""
import sys, os, time, json, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
sys.path.insert(0, r"D:\Pi")
from pi.utils.common import device
from scripts.tiled_tok import load_tok
from scripts.exp_griddecode import decode_tiled, to_t
from scripts.diag_probe import psnr_t, hf_ratio, seam_scan, save_error_panel, Diag

OUT = r"D:\Pi\runs\griddecode_diag"
RES = 128


def _gn(ch):
    return nn.GroupNorm(8 if ch % 8 == 0 else 1, ch)


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.n1 = _gn(cin); self.c1 = nn.Conv2d(cin, cout, 3, 1, 1)
        self.n2 = _gn(cout); self.c2 = nn.Conv2d(cout, cout, 3, 1, 1)
    def forward(self, x):
        h = F.silu(self.c1(F.silu(self.n1(x))))
        h = self.c2(F.silu(self.n2(h)))
        return h


class Refiner(nn.Module):
    """小 U-Net 残差精修：out = x + net(x)。全卷积，任意分辨率。"""
    def __init__(self, ch=48):
        super().__init__()
        self.e1 = ConvBlock(3, ch)
        self.d1 = nn.Conv2d(ch, ch * 2, 3, 2, 1)
        self.e2 = ConvBlock(ch * 2, ch * 2)
        self.d2 = nn.Conv2d(ch * 2, ch * 4, 3, 2, 1)
        self.mid = ConvBlock(ch * 4, ch * 4)
        self.u2 = nn.ConvTranspose2d(ch * 4, ch * 2, 2, 2)
        self.de2 = ConvBlock(ch * 4, ch * 2)
        self.u1 = nn.ConvTranspose2d(ch * 2, ch, 2, 2)
        self.de1 = ConvBlock(ch * 2, ch)
        self.out = nn.Conv2d(ch, 3, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.d1(e1))
        m = self.mid(self.d2(e2))
        y = self.de2(torch.cat([self.u2(m), e2], 1))
        y = self.de1(torch.cat([self.u1(y), e1], 1))
        return (x + self.out(y)).clamp(0, 1)


def grad_loss(p, t):
    dx = (p[..., 1:] - p[..., :-1]).abs().mean()
    dy = (p[..., 1:, :] - p[..., :-1, :]).abs().mean()
    tx = (t[..., 1:] - t[..., :-1]).abs().mean()
    ty = (t[..., 1:, :] - t[..., :-1, :]).abs().mean()
    return (dx + dy) + 0.5 * (tx + ty)


@torch.no_grad()
def precompute(enc, dec, imgs, stride, dev, tag, diag):
    """imgs: (N,128,128,3) uint8 → recon (N,3,128,128)."""
    X = to_t(imgs, dev)
    outs = []
    for i in range(0, X.shape[0], 16):
        outs.append(decode_tiled(enc, dec, X[i:i + 16], 64, stride, dev, diag if i == 0 else None, tag))
    return torch.cat(outs, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", default=r"D:\Pi\runs\pi_transfer_diag\cropTok64_long\tokenizer.pt")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--refine_stride", type=int, default=16, help="refiner 输入用哪种铺图重建")
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--n_val", type=int, default=48)
    args = ap.parse_args()
    res = args.res
    dev = device()
    enc, dec, KT, DIM = load_tok(args.tok, dev, "func")
    diag = Diag("refiner", OUT)

    tr = np.load(rf"D:\Pi\data\prepared\mo2_{res}_train_imgs.npy")
    va = np.load(rf"D:\Pi\data\prepared\mo2_{res}_val_imgs.npy")[:args.n_val]
    print(f"train={tr.shape} val={va.shape} res={res}")

    print("precompute train recon (overlap_s16)...", flush=True)
    t0 = time.time()
    Rtr = precompute(enc, dec, tr, args.refine_stride, dev, "train_pre", diag)
    Gtr = to_t(tr, dev)
    print(f"  done {time.time()-t0:.0f}s  Rtr std={Rtr.std():.4f}", flush=True)

    Rva = {"baseline": precompute(enc, dec, va, 64, dev, "va_base", diag),
           "overlap_s16": precompute(enc, dec, va, 16, dev, "va_ov", diag)}
    Gva = to_t(va, dev)

    net = Refiner().to(dev)
    print(f"refiner params={sum(p.numel() for p in net.parameters())/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    N = Rtr.shape[0]
    t0 = time.time()
    net.train()
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, N, (args.batch,), device=dev)
        x = Rtr[idx]; t = Gtr[idx]
        y = net(x)
        loss = F.l1_loss(y, t) + 0.5 * grad_loss(y, t)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 500 == 0:
            print(f"  step {step}/{args.steps} loss {loss.item():.4f} {step/(time.time()-t0):.1f} it/s", flush=True)
    net.eval()
    # 清训练缓存，评估全放 CPU，refiner 分块前向，避免 8G 显存 OOM
    del Rtr, Gtr
    torch.cuda.empty_cache()
    Rva = {k: v.cpu() for k, v in Rva.items()}
    Gva = Gva.cpu()

    def apply_net(x, chunk=4):
        outs = []
        with torch.no_grad():
            for i in range(0, x.shape[0], chunk):
                outs.append(net(x[i:i + chunk].to(dev)).cpu())
        return torch.cat(outs, 0)

    # 评估
    print(f"\n=== conv refiner 结果 (res={res}, val n={len(va)}, refine_stride={args.refine_stride}) ===")
    print(f"{'arm':26s} {'PSNR':>7s} {'HFerr':>7s} {'interior':>8s} {'seam':>7s} {'contrast':>8s}")
    results = {}
    def ev(name, rec):
        p = psnr_t(rec, Gva); hf = hf_ratio(rec, Gva); ss = seam_scan(rec, Gva, res, 64, w=6)
        results[name] = dict(psnr=p, hf=hf, interior=ss["interior"], seam=ss["seam_mean"], contrast=ss["seam_contrast"])
        print(f"{name:26s} {p:7.2f} {hf:7.2f} {ss['interior']:8.2f} {ss['seam_mean']:7.2f} {ss['seam_contrast']:8.2f}")
    ev("baseline_nonoverlap", Rva["baseline"])
    ev("overlap_s16", Rva["overlap_s16"])
    ry = apply_net(Rva["baseline"]); diag.check("refined_base", ry); ev("baseline+refiner", ry)
    ry2 = apply_net(Rva["overlap_s16"]); diag.check("refined_ov", ry2); ev("overlap_s16+refiner", ry2)
    # 存对比图（前 4 张）
    k = min(4, Gva.shape[0])
    save_error_panel(Gva[0], {"baseline": Rva["baseline"][0], "overlap_s16": Rva["overlap_s16"][0],
                              "overlap+refiner": ry2[0]},
                     os.path.join(OUT, f"refiner_compare_{res}.png"), title=f"conv refiner @ {res}")
    diag.event(kind="refiner", res=res, results=results, steps=args.steps)
    print("\n" + diag.summary())
    diag.dump(os.path.join(OUT, f"refiner_{res}.json"))
    torch.save({"model": net.state_dict(), "res": res}, os.path.join(OUT, f"refiner_{res}.pt"))


if __name__ == "__main__":
    main()
