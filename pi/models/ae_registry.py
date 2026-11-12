"""AE 表征注册表：统一按 kind 构建/加载 PatchAE / PatchAEWide / TVAE / T1DAE。

所有 AE 都提供同一接口：
  encode(x) -> (B, n_tokens, latent_ch)        # 生成器训练/评估用的确定性表征
  decode(tokens) -> (B, 3, 64, 64) ∈ [0,1]
checkpoint 约定：{"model": sd, "cfg": cfgdict, "step": int, "stats": (mu,sd), "kind": str}
旧 T-Patch ckpt 无 "kind" 字段 → 默认 "patch"。
"""
from __future__ import annotations

import torch


def build_ae(kind: str, cfgd: dict):
    kind = (kind or "patch").lower()
    if kind in ("patch", "tpatch", "patch_ae"):
        from pi.models.patch_ae import PatchAE, PatchAEConfig
        return PatchAE(PatchAEConfig(**cfgd))
    if kind in ("wide32", "patch_wide", "patchwide"):
        from pi.models.patch_ae_wide import PatchAEWide, PatchAEWideConfig
        return PatchAEWide(PatchAEWideConfig(**cfgd))
    if kind in ("tvae", "vae"):
        from pi.models.tvae import TVAE, TVAEConfig
        return TVAE(TVAEConfig(**cfgd))
    if kind in ("t1d", "titok"):
        from pi.models.t1d import T1DAE, T1DConfig
        return T1DAE(T1DConfig(**cfgd))
    raise ValueError(f"未知 AE kind: {kind}")


def load_ae(path: str, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    kind = ck.get("kind", "patch")
    cfgd = ck["cfg"]
    model = build_ae(kind, cfgd).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mu, sd = ck["stats"]
    mu = mu if isinstance(mu, torch.Tensor) else torch.tensor(mu)
    sd = sd if isinstance(sd, torch.Tensor) else torch.tensor(sd)
    return model, kind, cfgd, mu, sd
