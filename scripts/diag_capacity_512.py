"""容量探针（去混淆）：单图过拟合，测 A2-CB 在不同 (res, n_slots) 下的表示容量上限。
排除样本量/欠训：只用 1 张图训练到过拟合。若 512/32 槽能到高 PSNR → 18dB 是欠训；若卡住 → 容量不足。
"""
import sys, math
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, r"D:\Pi")
from pi.utils.common import device, set_seed
from pi.models.ae_registry import build_ae
from pi.models.func_tokenizer import gradient_loss

BASE_CFG = torch.load(r"D:\Pi\runs\shape_source\lumnorm\a2cb_ae.pt", map_location="cpu", weights_only=False)["cfg"]


def overfit(res, n_slots, x, dev, steps=1500):
    cfg = dict(BASE_CFG); cfg["image_size"] = res; cfg["n_slots"] = n_slots
    m = build_ae("a2cb", cfg).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    tgt = x
    psnr = 0.0
    for step in range(1, steps + 1):
        rec = m.decode(m.encode(x)).clamp(0, 1)
        loss = F.l1_loss(rec, tgt) + gradient_loss(rec.permute(0, 2, 3, 1), tgt.permute(0, 2, 3, 1))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step % 300 == 0:
            mse = F.mse_loss(rec, tgt).item(); psnr = 10 * math.log10(1.0 / max(mse, 1e-12))
            print(f"  res={res} n_slots={n_slots} step {step}/{steps}  L1 {loss.item():.4f}  PSNR {psnr:.2f} dB", flush=True)
    return psnr


def main():
    set_seed(0); dev = device()
    x512 = np.load(r"D:\Pi\data\prepared\mo2_512_train_imgs.npy")[0]
    x256 = np.load(r"D:\Pi\data\prepared\mo2_256_train_imgs.npy")[0]
    T = lambda a: torch.from_numpy(a).permute(2, 0, 1)[None].float().to(dev) / 255.
    print("== 单图过拟合容量探针 ==", flush=True)
    r = {}
    r["256/32"] = overfit(256, 32, T(x256), dev)
    r["512/32"] = overfit(512, 32, T(x512), dev)
    r["512/64"] = overfit(512, 64, T(x512), dev)
    print("\n== 汇总（单图过拟合 PSNR） ==")
    for k, v in r.items():
        print(f"  {k:>8s}: {v:.2f} dB")


if __name__ == "__main__":
    main()
