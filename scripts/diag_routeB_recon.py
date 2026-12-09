"""路线 B 重建侧对照：同数据(mo2_128 val)下，各'全局(非切格)表示'的 recon PSNR/HF。
回答：全局高分辨率重建能破平滑 π 的 27dB cliff 吗？哪些表示能、以及是否足以组合泛化。
"""
import sys, json
import numpy as np
import torch
sys.path.insert(0, r"D:\Pi")
from pi.utils.common import device
from pi.models.func_tokenizer import FuncConfig, FuncTokenizer
from pi.models.ae_registry import load_ae
from scripts.diag_probe import psnr_t, hf_ratio

VAL = r"D:\Pi\data\prepared\mo2_128_val_imgs.npy"
N = 48
CB = r"D:\Pi\runs\controlled_bench\tokenizers\128"


def load_val(dev, res):
    a = np.load(VAL)[:N]
    X = torch.from_numpy(a).permute(0, 3, 1, 2).float().to(dev)
    if X.max() > 1.5:
        X = X / 255.
    return X


@torch.no_grad()
def recon_func(tok_path, X, res, dev):
    ck = torch.load(tok_path, map_location="cpu", weights_only=False)
    cfg = FuncConfig(**ck["cfg"]); m = FuncTokenizer(cfg).to(dev); m.load_state_dict(ck["model"]); m.eval()
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, res, device=dev), torch.linspace(-1, 1, res, device=dev), indexing="ij")
    xy = torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1)[None].expand(X.shape[0], -1, -1)
    rgb, _, _ = m(X, xy=xy, k=cfg.n_slots)
    R = rgb.reshape(-1, res, res, 3).permute(0, 3, 1, 2).clamp(0, 1)
    return R


@torch.no_grad()
def recon_ae(ae_path, X, dev):
    ae, kind, cfgd, mu, sd = load_ae(ae_path, dev)
    out = []
    for i in range(0, X.shape[0], 16):
        out.append(ae.decode(ae.encode(X[i:i + 16])).float())
    return torch.cat(out, 0).clamp(0, 1)


def main():
    dev = device(); X = load_val(dev, 128)
    arms = [
        ("pi_t (smooth π 32slots)", CB + r"\pi_t\tokenizer.pt", "func"),
        ("patch (conv AE 8x8)", CB + r"\patch\patch_ae.pt", "ae"),
        ("tvae (conv VAE 8x8)", CB + r"\tvae\tvae_ae.pt", "ae"),
        ("A2-CB factorized (native128)", r"D:\Pi\runs\factorization\tokenizers\a2cb\a2cb_ae.pt", "ae"),
    ]
    rows = []
    print(f"{'representation':32s} {'recon PSNR':>10s} {'HFerr':>7s}")
    for name, path, mode in arms:
        try:
            R = recon_func(path, X, 128, dev) if mode == "func" else recon_ae(path, X, dev)
            p = psnr_t(R, X); hf = hf_ratio(R, X)
            rows.append(dict(rep=name, psnr=p, hf=hf))
            print(f"{name:32s} {p:10.2f} {hf:7.3f}")
        except Exception as e:
            print(f"{name:32s} ERR {e}")
    json.dump(rows, open(r"D:\Pi\runs\griddecode_diag\routeB_recon_128.json", "w"), ensure_ascii=False, indent=2)
    print("saved runs/griddecode_diag/routeB_recon_128.json")


if __name__ == "__main__":
    main()
