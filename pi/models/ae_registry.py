"""AE 表征注册表：统一按 kind 构建/加载 PatchAE / PatchAEWide / TVAE / T1DAE /
A1(A1 强 decoder π-T) / A2(π-native factorized) / A2-CB(color-blind 双 encoder) /
A3(hybrid factorized)。

所有 AE 都提供同一接口：
  encode(x) -> (B, n_tokens, latent_ch)        # 生成器训练/评估用的确定性表征
  decode(tokens) -> (B, 3, H, W) ∈ [0,1]
checkpoint 约定：{"model": sd, "cfg": cfgdict, "step": int, "stats": (mu,sd), "kind": str}
旧 T-Patch ckpt 无 "kind" 字段 → 默认 "patch"。

A1/A2/A3 的 kind 取值（ckpt 内同样写这三个）：
  "a1" / "func_strong" -> FuncTokenizerStrongDecoder（32×20=640，decoder 加宽加深）
  "a2" / "pi_factorized" -> PiFactorizedTokenizer（32×20=640，π-native 形状/颜色因子化）
  "a2cb" / "pi_factorized_cb" -> PiFactorizedTokenizerCB（32×20=640，双 encoder color-blind）
  "a3" / "hybrid" -> HybridFactorizedTokenizer（80×8=640，shape VAE 512 + color field 128）
A1 的 cfg 复用 FuncConfig 平铺 dict（多 dec_width/dec_layers/refiner_ch 三个键）；
A2 复用 FuncConfig 平铺 dict；A2-CB 的 cfg 是 PiFactorCBConfig 平铺 dict（含 shape_in_ch /
color_in_ch / mask_thr / use_edge / color_width / color_depth）；
A3 的 cfg 是 HybridConfig 平铺 dict（含 shape_input / shape_in_ch / color_in_ch）。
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
    if kind in ("a1", "func_strong", "func_tokenizer_strong", "strongdec"):
        from pi.models.factorized_tokenizer import FuncTokenizerStrongDecoder, StrongFuncConfig
        return FuncTokenizerStrongDecoder(StrongFuncConfig(**cfgd))
    if kind in ("a2", "pi_factorized", "pifactor"):
        from pi.models.factorized_tokenizer import PiFactorizedTokenizer
        from pi.models.func_tokenizer import FuncConfig
        return PiFactorizedTokenizer(FuncConfig(**cfgd))
    if kind in ("a2cb", "pi_factorized_cb"):
        from pi.models.factorized_tokenizer import PiFactorCBConfig, PiFactorizedTokenizerCB
        return PiFactorizedTokenizerCB(PiFactorCBConfig(**cfgd))
    if kind in ("a3", "hybrid", "hybrid_factorized"):
        from pi.models.factorized_tokenizer import HybridFactorizedTokenizer, HybridConfig
        return HybridFactorizedTokenizer(HybridConfig(**cfgd))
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
