"""SetGen 本地冒烟测试（docs/51 Phase L 的 L3–L6 口径）。

实际运行并输出 `runs/setgen_prep/smoke/smoke.json`，每项打印 PASS/FAIL：
  L3  forward/backward shape、输出有限、梯度有限；参数量 vs 同 width/depth dit（±2%）
  L4  联合置换 (x, μ, σ) 后输出同序置换，max|diff| < 1e-4
  L5  geometry bias 有限、对称、对角为 0；σ∈[0.25,2.0]；bias_scale∈(0,0.2]
  L6  真实 qwen15k train 前 8 张 300 步 tiny overfit：末 50 步均值 < 首 10 步均值 ×0.5

用法：
    D:\\Pi\\.venv\\Scripts\\python.exe D:\\Pi\\scripts\\_setgen_smoke.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pi.models.arms_v2 import ArmConfig, build_arm, count_params  # noqa: E402
from pi.models.latent_patch import patchify  # noqa: E402
from pi.utils.common import set_seed  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "runs", "real", "qwen15k")
DEFAULT_OUT = os.path.join(ROOT, "runs", "setgen_prep", "smoke", "smoke.json")


# ----------------------------------------------------------------------------
# 工具
# ----------------------------------------------------------------------------
def _finite(x: torch.Tensor) -> bool:
    return bool(torch.isfinite(x).all().item())


def _read_npz_rows(npz_path: str, key: str, indices) -> np.ndarray:
    """从 .npy-in-.npz（ZIP_STORED）按行流式读取，避免 1.8GB text_emb 全量驻留内存。"""
    zf = zipfile.ZipFile(npz_path)
    try:
        f = zf.open(key + ".npy")
        try:
            np.lib.format.read_magic(f)
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
            if fortran:
                raise ValueError(f"{key}.npy is Fortran-order, streaming reader unsupported")
            row_bytes = int(np.prod(shape[1:])) * dtype.itemsize
            rows = []
            for i in indices:
                f.seek(int(i) * row_bytes)
                buf = f.read(row_bytes)
                if len(buf) != row_bytes:
                    raise IOError(f"short read for {key}[{i}]")
                rows.append(np.frombuffer(buf, dtype=dtype).reshape(shape[1:]).copy())
            return np.stack(rows)
        finally:
            f.close()
    finally:
        zf.close()


def load_real_overfit_batch(limit: int = 8):
    """真实 qwen15k：split train 前 limit 张 latent → 按 manifest 归一化 → patchify。"""
    man = json.load(open(os.path.join(DATA_DIR, "manifest.json"), encoding="utf-8"))
    split = json.load(open(os.path.join(DATA_DIR, "split_v2.json"), encoding="utf-8"))
    idx = split["train"][:limit]
    lat = np.load(os.path.join(DATA_DIR, "latents.npy"), mmap_mode="r")
    z = np.asarray(lat[idx], dtype=np.float32)                     # (K,4,32,32)
    cmean = np.asarray(man["latent_channel_mean"], dtype=np.float32).reshape(1, 4, 1, 1)
    cstd = np.asarray(man["latent_channel_std"], dtype=np.float32).reshape(1, 4, 1, 1)
    z = (z - cmean) / cstd
    tok = patchify(torch.from_numpy(z)).float()                    # (K,64,64)
    emb = torch.from_numpy(_read_npz_rows(os.path.join(DATA_DIR, "text_emb.npz"), "emb", idx).astype(np.float32))
    mask = torch.from_numpy(_read_npz_rows(os.path.join(DATA_DIR, "text_emb.npz"), "mask", idx).astype(bool))
    return tok, emb, mask, [int(i) for i in idx], man


def _summ(checks):
    return all(c["status"] == "PASS" for c in checks)


# ----------------------------------------------------------------------------
# L3a：forward / backward / 输出层零初始化
# ----------------------------------------------------------------------------
def check_forward_backward(device: torch.device) -> dict:
    set_seed(0)
    cfg = ArmConfig(n_tokens=64, token_dim=64, text_dim=768, text_len=77,
                    width=128, depth=4, heads=4, dropout=0.0)
    model = build_arm("setgen", cfg).to(device).train()
    b = 2
    x = torch.randn(b, 64, 64, device=device)
    t = torch.rand(b, device=device) * 0.8 + 0.1
    text = torch.randn(b, 77, 768, device=device) * 0.5
    mask = torch.ones(b, 77, dtype=torch.bool, device=device)

    with torch.no_grad():
        v_init = model(x, t, text, text_mask=mask)
    init_max = float(v_init.abs().max().item())

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        v = model(x, t, text, text_mask=mask)
        loss = F.mse_loss(v.float(), torch.randn_like(v.float()))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    grad_sq = 0.0
    n_grad = 0
    all_grad_finite = True
    for p in model.parameters():
        if p.grad is not None:
            n_grad += 1
            all_grad_finite &= _finite(p.grad)
            grad_sq += float(p.grad.detach().float().pow(2).sum().item())
    grad_norm = math.sqrt(grad_sq)
    opt.zero_grad(set_to_none=True)

    with torch.no_grad():
        v2, aux = model(x, t, text, text_mask=mask, return_aux=True)

    ok = (tuple(v.shape) == tuple(x.shape) and _finite(v)
          and all_grad_finite and n_grad == sum(1 for p in model.parameters() if p.requires_grad)
          and isinstance(aux, dict) and tuple(v2.shape) == tuple(x.shape))
    return {
        "name": "L3a forward/backward shape + finite",
        "status": "PASS" if ok else "FAIL",
        "detail": {
            "x_shape": list(x.shape), "v_shape": list(v.shape), "v_dtype": str(v.dtype),
            "output_finite": _finite(v), "init_output_absmax": init_max,
            "init_zero_ok": init_max < 1e-6,
            "grad_tensors": n_grad, "grad_all_finite": bool(all_grad_finite),
            "grad_norm": grad_norm, "return_aux_is_dict": isinstance(aux, dict),
            "aux_shape": list(v2.shape),
        },
    }


# ----------------------------------------------------------------------------
# L3b：参数量 vs 同 width/depth dit
# ----------------------------------------------------------------------------
def check_param_match() -> dict:
    rows = []
    ok_all = True
    for w, d, h in [(128, 4, 4), (384, 8, 6), (560, 12, 8)]:
        dit = count_params(build_arm("dit", ArmConfig(width=w, depth=d, heads=h, text_len=77)))
        sg = count_params(build_arm("setgen", ArmConfig(width=w, depth=d, heads=h, text_len=77)))
        rel = (sg - dit) / dit
        ok = abs(rel) <= 0.02
        ok_all &= ok
        rows.append({"width": w, "depth": d, "heads": h, "dit_params": dit,
                     "setgen_params": sg, "rel_diff_pct": rel * 100.0,
                     "status": "PASS" if ok else "FAIL"})
    return {"name": "L3b param match vs dit (±2%)", "status": "PASS" if ok_all else "FAIL",
            "detail": {"configs": rows}}


# ----------------------------------------------------------------------------
# L4：联合置换等变性
# ----------------------------------------------------------------------------
def check_permutation(device: torch.device) -> dict:
    set_seed(1)
    cfg = ArmConfig(n_tokens=64, token_dim=64, text_dim=768, text_len=16,
                    width=64, depth=2, heads=4, dropout=0.0)
    model = build_arm("setgen", cfg).to(device).eval()
    # 零初始化路径（Fourier 末层 / ada / out）会让输出恰为 0，置换测试将失去意义；
    # 这里给这些路径非零小扰动，确保 Fourier、几何 bias、自注意力都真实参与计算。
    with torch.no_grad():
        model.dmu.normal_(0.0, 0.15)
        model.log_sigma.normal_(math.log(0.5), 0.2)
        model.bias_raw.fill_(0.8)
        assert model.fourier is not None
        model.fourier.mlp[2].weight.normal_(0.0, 0.02)
        model.fourier.mlp[2].bias.normal_(0.0, 0.02)
        for blk in model.blocks:
            blk.ada[1].weight.normal_(0.0, 0.02)
            blk.ada[1].bias.normal_(0.0, 0.02)
        model.ada_out[1].weight.normal_(0.0, 0.02)
        model.ada_out[1].bias.normal_(0.0, 0.02)
        model.out.weight.normal_(0.0, 0.05)
        model.out.bias.normal_(0.0, 0.01)

    b = 2
    x = torch.randn(b, 64, 64, device=device)
    t = torch.rand(b, device=device) * 0.8 + 0.1
    text = torch.randn(b, 16, 768, device=device) * 0.5
    mu = model.get_mu()                                   # (N,2)
    sigma = model.get_sigma()                             # (N,2)
    perm = torch.randperm(64, device=device)
    mu_b = mu.unsqueeze(0).expand(b, -1, -1).contiguous()      # (B,N,2)
    sigma_b = sigma.unsqueeze(0).expand(b, -1, -1).contiguous()

    with torch.no_grad():
        y = model(x, t, text, mu=mu, sigma=sigma)
        yp = model(x[:, perm], t, text, mu=mu[perm], sigma=sigma[perm])
        diff_shared = float((yp - y[:, perm]).abs().max().item())

        y2 = model(x, t, text, mu=mu_b, sigma=sigma_b)
        yp2 = model(x[:, perm], t, text, mu=mu_b[:, perm], sigma=sigma_b[:, perm])
        diff_batched = float((yp2 - y2[:, perm]).abs().max().item())

        fourier_absmax = float(model.fourier(mu).abs().max().item())
        out_absmax = float(y.abs().max().item())

    ok = (diff_shared < 1e-4 and diff_batched < 1e-4
          and fourier_absmax > 1e-6 and out_absmax > 1e-6)
    return {
        "name": "L4 joint permutation equivariance (x, μ, σ)",
        "status": "PASS" if ok else "FAIL",
        "detail": {
            "threshold": 1e-4,
            "max_abs_diff_shared_mu_sigma": diff_shared,
            "max_abs_diff_batched_mu_sigma": diff_batched,
            "fourier_absmax": fourier_absmax,
            "output_absmax_nonzero": out_absmax,
        },
    }


# ----------------------------------------------------------------------------
# L5：几何健康
# ----------------------------------------------------------------------------
def check_geometry(device: torch.device) -> dict:
    set_seed(2)
    cfg = ArmConfig(n_tokens=64, token_dim=64, text_dim=768, text_len=16,
                    width=64, depth=2, heads=4)
    model = build_arm("setgen", cfg).to(device).eval()

    mu0 = model.mu0.detach().clone()
    mu = model.get_mu().detach()
    sigma = model.get_sigma().detach()
    bs = float(model.get_bias_scale().detach().item())
    bias = model.geometry_bias().detach()

    diag_max = float(bias.diagonal(dim1=-2, dim2=-1).abs().max().item())
    sym_max = float((bias - bias.transpose(-1, -2)).abs().max().item())
    finite = _finite(bias)

    # clamp 行为：极端 dmu / log_sigma 下仍满足范围约束
    with torch.no_grad():
        model.dmu.fill_(10.0)
        mu_hi = model.get_mu().detach()
        model.dmu.fill_(-10.0)
        mu_lo = model.get_mu().detach()
        model.dmu.zero_()
        model.log_sigma.fill_(5.0)
        sig_hi = model.get_sigma().detach()
        model.log_sigma.fill_(-5.0)
        sig_lo = model.get_sigma().detach()
        model.log_sigma.fill_(math.log(0.5))
    clamp_ok = (float(mu_hi.max()) <= 1.0 + 1e-6 and float(mu_lo.min()) >= -1.0 - 1e-6
                and float(sig_hi.max()) <= 2.0 + 1e-6 and float(sig_lo.min()) >= 0.25 - 1e-6)
    init_grid_ok = bool(torch.allclose(mu, mu0, atol=1e-6))

    range_ok = (bool((sigma >= 0.25 - 1e-6).all().item()) and bool((sigma <= 2.0 + 1e-6).all().item())
                and bool((mu >= -1.0 - 1e-6).all().item()) and bool((mu <= 1.0 + 1e-6).all().item()))
    scale_ok = 0.0 < bs <= 0.2 + 1e-9
    shape_ok = tuple(bias.shape) == (1, 1, 64, 64)
    ok = finite and diag_max < 1e-6 and sym_max < 1e-5 and range_ok and scale_ok and shape_ok \
        and clamp_ok and init_grid_ok
    return {
        "name": "L5 geometry health (bias finite/symmetric/diag0, σ & bias_scale ranges)",
        "status": "PASS" if ok else "FAIL",
        "detail": {
            "bias_shape": list(bias.shape), "bias_finite": finite,
            "bias_symmetry_max_abs": sym_max, "bias_diag_max_abs": diag_max,
            "sigma_min": float(sigma.min().item()), "sigma_max": float(sigma.max().item()),
            "mu_min": float(mu.min().item()), "mu_max": float(mu.max().item()),
            "bias_scale": bs, "bias_scale_in_(0,0.2]": scale_ok,
            "init_mu_equals_grid": init_grid_ok, "clamp_behavior_ok": clamp_ok,
        },
    }


# ----------------------------------------------------------------------------
# L6：真实数据 300 步 tiny overfit
# ----------------------------------------------------------------------------
def check_overfit(device: torch.device, steps: int = 300, batch: int = 8,
                  lr: float = 2e-3, seed: int = 0) -> dict:
    set_seed(seed)
    tok, text, mask, idx, _man = load_real_overfit_batch(limit=8)
    tok = tok.to(device)
    text = text.to(device)
    mask = mask.to(device)
    n = tok.shape[0]

    cfg = ArmConfig(n_tokens=64, token_dim=64, text_dim=768, text_len=77,
                    width=128, depth=4, heads=4, dropout=0.0)
    model = build_arm("setgen", cfg).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0,
                            fused=(device.type == "cuda"))
    losses = []
    curve = {}
    t0 = time.time()
    for step in range(1, steps + 1):
        ii = torch.randint(0, n, (batch,), device=device)
        z1 = tok[ii]
        z0 = torch.randn_like(z1)
        t = torch.sigmoid(torch.randn(batch, device=device)).clamp(1e-3, 1 - 1e-3)
        tt = t[:, None, None]
        zt = (1 - tt) * z0 + tt * z1
        target = z1 - z0
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            v = model(zt, t, text[ii], text_mask=mask[ii])
            loss = F.mse_loss(v.float(), target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach().item()))
        if step % 30 == 0 or step == steps:
            curve[step] = losses[-1]
    elapsed = time.time() - t0

    first10 = float(np.mean(losses[:10]))
    last50 = float(np.mean(losses[-50:]))
    ratio = last50 / max(first10, 1e-12)
    finite = bool(np.isfinite(np.asarray(losses)).all())
    ok = finite and ratio < 0.5
    return {
        "name": "L6 tiny overfit on real qwen15k train[:8] (300 steps)",
        "status": "PASS" if ok else "FAIL",
        "detail": {
            "train_indices": idx, "steps": steps, "batch": batch, "lr": lr,
            "width": 128, "depth": 4,
            "first10_mean": first10, "last50_mean": last50, "ratio_last50_over_first10": ratio,
            "threshold_ratio": 0.5, "first_loss": losses[0], "last_loss": losses[-1],
            "loss_all_finite": finite, "elapsed_sec": elapsed, "curve": curve,
        },
    }


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--skip_overfit", action="store_true")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={dev} torch={torch.__version__}")
    if dev.type == "cuda":
        print(f"gpu={torch.cuda.get_device_name(0)}")

    checks = [check_forward_backward(dev), check_param_match(), check_permutation(dev), check_geometry(dev)]
    if not args.skip_overfit:
        checks.append(check_overfit(dev, steps=args.steps))
    else:
        checks.append({"name": "L6 tiny overfit (skipped)", "status": "SKIP", "detail": {}})

    print("\n================ SetGen smoke ================")
    for c in checks:
        print(f"[{c['status']}] {c['name']}")
        print(f"       {json.dumps(c['detail'], ensure_ascii=False)}")
    all_pass = all(c["status"] == "PASS" for c in checks)
    result = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "device": str(dev),
        "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
        "torch": torch.__version__,
        "checks": checks,
        "all_pass": all_pass,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\nsaved {args.out}")
    print("RESULT:", "ALL PASS" if all_pass else "SOME FAILED")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
