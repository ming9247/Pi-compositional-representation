"""P1 tokenizer heldout 评估：roundtrip / shape-hue 分解 / PSNR / mask IoU / hue 泄漏 probe / swap。

协议（docs/65 §4.2 §5.1 §5.2）
-----------------------------
· seen = mo2_128_test_seen（40，canonical×canonical）
· token-heldout = mo2_128_tokenheldout（200，每场景恰好一个 counter 配对物体）
· val = mo2_128_val（80，canonical，仅算 PSNR）
· roundtrip：encode → decode → SceneJudge.score；另报 per-image decode std / PSNR。
· SceneJudge 校准：用真值 seen+heldout 图评分，both_acc 必须 ≥0.99，否则 JUDGE-FAIL。
· 分解：counter 物体的 hue_acc / shape_acc / paired / snap-to-canonical。
· mask IoU：若 tokenizer 提供 predict_mask / decode_mask（A2/A3），与
  background_map 计算的真值前景 mask（|img-bg| 逐像素取通道最大 > 0.05）比较；否则 null。
· hue 泄漏 probe：shape 分支特征（A2 h_s 32×8；A3 shape_z 512；A1/π-T 无 shape 分支
  → full latent flatten）→ StandardScaler + LogisticRegression，train 600 训练，
  预测 left_hue / right_hue，评估 seen / heldout。
· swap fidelity：仅 A2/A3（encode_parts / decode_parts）。test_seen 40 场景两两配对
  i↔i+1（20 对），shape from A + color from B、shape from B + color from A，
  SceneJudge 评 shape fidelity（相对 shape 来源标签）与 color fidelity（相对 color 来源）。
· 输出 <outdir>/eval.json；gates.tokenizer_pass = seen≥0.95 & heldout≥0.90
  & (swap 适用时 shape≥0.80 & color≥0.90) & judge 校准通过。

用法::

    & D:\\Pi\\.venv\\Scripts\\python.exe scripts\\eval_tokenizer_heldout.py ^
        --ckpt runs\\controlled_bench\\tokenizers\\128\\pi_t\\tokenizer.pt ^
        --outdir runs\\factorization\\evals\\tokenheldout\\pi_t
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, r"D:\Pi")

try:  # Windows 控制台默认 GBK，统一成 UTF-8 避免中文/符号打印报错
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from pi.data.multiobject import (  # noqa: E402
    SceneJudge,
    background_map,
)
from pi.data.multiobject_v2 import canonical_pairs  # noqa: E402

# --------------------------------------------------------------------------
# 基础工具
# --------------------------------------------------------------------------
MASK_THRESHOLD = 0.05          # docs/66 §5.3 冻结口径：|img - background_map| 逐像素取通道最大 > 0.05
JUDGE_CALIB_MIN = 0.99
SEEN_MIN = 0.95
HELDOUT_MIN = 0.90
SWAP_SHAPE_MIN = 0.80
SWAP_COLOR_MIN = 0.90
# SF-1：A2/A3 必须实现并通过 swap 项；A0/A1/A4 才允许 N/A。
SWAP_REQUIRED_KINDS = ("a2", "a2cb", "a3", "pi_factorized", "pi_factorized_cb",
                       "pifactor", "hybrid", "hybrid_factorized")


def _bool(s):
    if isinstance(s, bool):
        return s
    return str(s).strip().lower() in ("1", "true", "yes", "y", "on")


def to_tensor(imgs: np.ndarray) -> torch.Tensor:
    """uint8 NHWC -> float [0,1] NCHW（CPU）。"""
    return torch.from_numpy(np.asarray(imgs, dtype=np.uint8)).permute(0, 3, 1, 2).float().div(255.0)


def to_numpy_imgs(rec: torch.Tensor) -> np.ndarray:
    """float NCHW -> float [0,1] NHWC numpy。"""
    return rec.detach().float().clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy()


def psnr_stats(rec: torch.Tensor, target: torch.Tensor) -> dict:
    """逐图 PSNR（[0,1] 口径 10·log10(1/MSE)）与 pooled MSE-PSNR。"""
    mse = (rec.detach().float() - target.detach().float()).pow(2).flatten(1).mean(1)
    ps = 10.0 * torch.log10(1.0 / mse.clamp_min(1e-12))
    return {
        "mean": float(ps.mean()),
        "std": float(ps.std()),
        "pooled": float(10.0 * math.log10(1.0 / max(float(mse.mean()), 1e-12))),
        "n": int(len(mse)),
    }


def decode_std(rec: torch.Tensor) -> float:
    """per-image decode std 的均值（每张图在全部像素/通道上的标准差）。"""
    return float(rec.detach().float().flatten(1).std(dim=1).mean())


def grid_coords(n: int, dev) -> torch.Tensor:
    ys, xs = torch.meshgrid(
        torch.linspace(-1, 1, n, device=dev),
        torch.linspace(-1, 1, n, device=dev),
        indexing="ij",
    )
    return torch.stack([xs, ys], dim=-1).reshape(-1, 2)


def _load_np(prep: str, name: str) -> np.ndarray:
    p = os.path.join(prep, name + ".npy")
    if not os.path.exists(p):
        raise FileNotFoundError(f"缺少数据文件：{p}")
    return np.load(p)


# --------------------------------------------------------------------------
# Tokenizer 适配器
# --------------------------------------------------------------------------
class PiTAdapter:
    """π-T（FuncTokenizer）适配：encode -> μ/σ/h 拼成 (B,32,20)；decode 走坐标查询。"""

    def __init__(self, tok, cfg, raw_ck=None):
        self.tok = tok
        self.cfg = cfg
        self.feat_dim = int(cfg.feat_dim)
        self.n_slots = int(cfg.n_slots)
        self.kind = "pi_t"
        self.native_size = int(cfg.image_size)

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        mu, sigma, h, _gate = self.tok.encode(x)
        return torch.cat([mu, sigma, h], dim=-1)          # (B,K,2+2+feat_dim)

    @torch.no_grad()
    def decode(self, tokens: torch.Tensor, size: int) -> torch.Tensor:
        mu = tokens[..., 0:2]
        sigma = tokens[..., 2:4].clamp(1e-3, 1.0)
        h = tokens[..., 4:4 + self.feat_dim]
        g = grid_coords(size, tokens.device)[None].expand(tokens.shape[0], -1, -1)
        rgb, _ = self.tok.decode((mu, sigma, h), g)
        return rgb.clamp(0, 1).reshape(-1, size, size, 3).permute(0, 3, 1, 2)

    def full_features(self, x):
        return self.encode(x).flatten(1)

    def shape_features(self, x):
        """π-T 无独立 shape 分支 → full latent。"""
        return self.encode(x).flatten(1), "full_latent"

    # ---- 可选接口（π-T 均无） ----
    def predict_mask(self, x):
        return None

    def swap_capable(self) -> bool:
        return False


class AEAdapter:
    """通用 AE 适配：encode(x)->(B,N,C)，decode(tokens)->(B,3,H,W)。

    A2/A3 额外提供 encode_parts / decode_parts / predict_mask（tok-dev 冻结接口）：
      A2: {"mu","sigma","h_s","h_c","gate"}
      A3: {"shape_z","color_z","shape_mu","shape_logvar"}
    """

    def __init__(self, model, kind: str, cfgd: dict):
        self.model = model
        self.kind = kind
        self.cfg = cfgd
        self.native_size = int(cfgd.get("image_size", 128)) if isinstance(cfgd, dict) else 128

    @torch.no_grad()
    def encode(self, x):
        return self.model.encode(x)

    @torch.no_grad()
    def decode(self, tokens, size: int | None = None):
        rec = self.model.decode(tokens)
        if rec.dim() == 3:
            rec = rec.unsqueeze(1)
        return rec

    def full_features(self, x):
        return self.encode(x).flatten(1)

    def shape_features(self, x):
        """优先 shape 分支（A2 h_s / A3 shape_z）；否则 full latent。"""
        if hasattr(self.model, "encode_parts"):
            try:
                parts = self.model.encode_parts(x)
                if isinstance(parts, dict):
                    if "h_s" in parts and torch.is_tensor(parts["h_s"]):
                        return parts["h_s"].flatten(1), "h_s"
                    if "shape_z" in parts and torch.is_tensor(parts["shape_z"]):
                        return parts["shape_z"].flatten(1), "shape_z"
            except Exception as e:  # 接口存在但调用失败 → 退回 full latent，并在 meta 记录
                print(f"[warn] encode_parts 失败，probe 退回 full_latent: {e}")
        return self.encode(x).flatten(1), "full_latent"

    # ---- mask ----
    @torch.no_grad()
    def predict_mask(self, x):
        # A1 明确没有 mask 分支；直接跳过，避免 NotImplementedError 噪声
        if str(self.kind).lower() in ("a1", "func_strong", "func_tokenizer_strong", "strongdec"):
            return None
        if hasattr(self.model, "predict_mask"):
            try:
                return self.model.predict_mask(x)
            except Exception as e:
                print(f"[warn] predict_mask 失败：{e}")
        if hasattr(self.model, "decode_mask"):
            try:
                return self.model.decode_mask(self.encode(x))
            except Exception as e:
                print(f"[warn] decode_mask 失败：{e}")
        if hasattr(self.model, "forward_mask"):
            try:
                return self.model.forward_mask(x)
            except Exception:
                try:
                    return self.model.forward_mask(self.encode(x))
                except Exception as e:
                    print(f"[warn] forward_mask 失败：{e}")
        return None

    # ---- swap ----
    def swap_capable(self) -> bool:
        if not (hasattr(self.model, "encode_parts") and hasattr(self.model, "decode_parts")):
            return False
        try:
            with torch.no_grad():
                dummy = torch.zeros(1, 3, self.native_size, self.native_size, device=next(self.model.parameters()).device)
                parts = self.model.encode_parts(dummy)
            if isinstance(parts, dict):
                return ("h_c" in parts) or ("color_z" in parts)
        except Exception as e:
            print(f"[warn] swap 能力探测失败：{e}")
        return False

    @torch.no_grad()
    def encode_parts(self, x):
        return self.model.encode_parts(x)

    @torch.no_grad()
    def decode_parts(self, parts):
        out = self.model.decode_parts(parts)
        return _as_image_tensor(out)


def _as_image_tensor(out):
    """把 decode_parts 的返回值统一成 (B,3,H,W) tensor。"""
    if torch.is_tensor(out):
        img = out
    elif isinstance(out, dict):
        img = None
        for k in ("img", "image", "recon", "rgb", "x"):
            if k in out and torch.is_tensor(out[k]):
                img = out[k]
                break
        if img is None:
            raise ValueError(f"decode_parts 返回 dict 但找不到图像键：{list(out.keys())}")
    elif isinstance(out, (tuple, list)):
        img = out[0]
    else:
        raise ValueError(f"无法识别的 decode_parts 返回值：{type(out)}")
    if img.dim() == 3:
        img = img.unsqueeze(0)
    if img.shape[1] != 3 and img.shape[-1] == 3:
        img = img.permute(0, 3, 1, 2)
    return img


def _try_dynamic_factorized(ck: dict, kind: str, cfgd: dict, dev):
    """ae_registry 尚未注册 a1/a2/a3 时的后备：从 pi.models.factorized_tokenizer 动态构建。"""
    mod = importlib.import_module("pi.models.factorized_tokenizer")
    errors = []

    # 1) 模块级 build 函数
    for fn_name in ("build_ae", "build_factorized_tokenizer", "build_factorized", "build_model", "build"):
        fn = getattr(mod, fn_name, None)
        if not callable(fn):
            continue
        for call in (lambda: fn(kind, cfgd), lambda: fn(cfgd), lambda: fn(kind=kind, cfg=cfgd)):
            try:
                model = call()
                if isinstance(model, torch.nn.Module):
                    model = model.to(dev)
                    model.load_state_dict(ck["model"])
                    model.eval()
                    for p in model.parameters():
                        p.requires_grad_(False)
                    return model, kind, cfgd
            except Exception as e:
                errors.append(f"{fn_name}: {e}")
                continue

    # 2) 按 kind 找类名 + Config 类名
    kind_l = kind.lower()
    class_names = [n for n in dir(mod)
                   if isinstance(getattr(mod, n), type) and n.lower().endswith(("tokenizer", "ae", "autoencoder"))]
    class_names.sort(key=lambda n: (kind_l not in n.lower(), len(n)))
    cfg_names = [n for n in dir(mod) if isinstance(getattr(mod, n), type) and n.endswith("Config")]
    for cn in class_names:
        cls = getattr(mod, cn)
        cfg_objs = []
        for fn_name in cfg_names:
            cfg_cls = getattr(mod, fn_name)
            try:
                cfg_objs.append(cfg_cls(**cfgd))
            except Exception:
                pass
        try:
            cfg_objs.append(cfgd)
        except Exception:
            pass
        for cfg_obj in cfg_objs:
            for call in (lambda: cls(kind, cfg_obj), lambda: cls(cfg_obj), lambda: cls(**cfgd)):
                try:
                    model = call()
                    if isinstance(model, torch.nn.Module):
                        model = model.to(dev)
                        model.load_state_dict(ck["model"])
                        model.eval()
                        for p in model.parameters():
                            p.requires_grad_(False)
                        return model, kind, cfgd
                except Exception as e:
                    errors.append(f"{cn}: {e}")
                    continue
    raise RuntimeError("无法动态构建 factorized tokenizer；尝试记录：" + " | ".join(errors[-8:]))


def load_any(ckpt: str, dev, res: int):
    """加载任意 tokenizer/AE ckpt，返回 (adapter, kind, cfgd, load_note)。"""
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict):
        raise ValueError(f"ckpt 不是 dict：{ckpt}")
    kind = ck.get("kind")
    cfgd = ck.get("cfg", {}) or {}
    load_note = ""

    # π-T：无 kind，cfg 里有 n_slots（FuncConfig），不是 ae_registry 格式
    if kind is None and isinstance(cfgd, dict) and "n_slots" in cfgd:
        from pi.models.func_tokenizer import FuncConfig, FuncTokenizer
        cfg = FuncConfig(**cfgd)
        tok = FuncTokenizer(cfg).to(dev)
        tok.load_state_dict(ck["model"])
        tok.eval()
        for p in tok.parameters():
            p.requires_grad_(False)
        load_note = "π-T FuncTokenizer（cfg.n_slots 判定）"
        return PiTAdapter(tok, cfg, ck), "pi_t", cfgd, load_note

    # 通用 AE：优先 ae_registry
    try:
        from pi.models.ae_registry import load_ae
        model, kind2, cfgd2, _mu, _sd = load_ae(ckpt, dev)
        load_note = "pi.models.ae_registry.load_ae"
        return AEAdapter(model, kind2, cfgd2), kind2, cfgd2, load_note
    except Exception as e_reg:
        if str(kind).lower() in ("a1", "a2", "a3"):
            model, kind2, cfgd2 = _try_dynamic_factorized(ck, str(kind).lower(), cfgd, dev)
            load_note = f"dynamic import pi.models.factorized_tokenizer（registry 失败：{e_reg}）"
            return AEAdapter(model, kind2, cfgd2), kind2, cfgd2, load_note
        raise RuntimeError(f"load_ae 失败：{e_reg}") from e_reg


# --------------------------------------------------------------------------
# Roundtrip
# --------------------------------------------------------------------------
@torch.no_grad()
def run_encode_decode(adapter, imgs: np.ndarray, res: int, batch: int = 16):
    """返回 (rec float32 NCHW CPU, tokens 首样本 shape 记录)。"""
    outs = []
    tok_shape = None
    for s in range(0, len(imgs), batch):
        x = to_tensor(imgs[s:s + batch]).to(next(iter(adapter.tok.parameters())).device
                                             if isinstance(adapter, PiTAdapter)
                                             else next(adapter.model.parameters()).device)
        tokens = adapter.encode(x)
        if tok_shape is None:
            tok_shape = tuple(tokens.shape[1:])
        rec = adapter.decode(tokens, res)
        outs.append(rec.detach().float().cpu())
    return torch.cat(outs, 0), tok_shape


def roundtrip_metrics(adapter, imgs, labels, judge: SceneJudge, res: int, batch: int = 16):
    rec, tok_shape = run_encode_decode(adapter, imgs, res, batch)
    target = to_tensor(imgs)
    sc = judge.score(to_numpy_imgs(rec), labels)
    return {
        "n": int(len(imgs)),
        "both_acc": float(sc["both_acc"]),
        "left_acc": float(sc["left_acc"]),
        "right_acc": float(sc["right_acc"]),
        "left_hue_acc": float(sc["left_hue_acc"]),
        "left_shape_acc": float(sc["left_shape_acc"]),
        "right_hue_acc": float(sc["right_hue_acc"]),
        "right_shape_acc": float(sc["right_shape_acc"]),
        "decode_std": decode_std(rec),
        "psnr": psnr_stats(rec, target),
        "token_shape": list(tok_shape) if tok_shape is not None else None,
    }, rec


# --------------------------------------------------------------------------
# 分解（counter / partner）
# --------------------------------------------------------------------------
def _canonical_shapes_by_hue(shapes_per_hue: int = 2) -> dict:
    out = {}
    for h, s in canonical_pairs(shapes_per_hue):
        out.setdefault(int(h), set()).add(int(s))
    return out


def counter_decomp(preds: dict, labels: np.ndarray, which: np.ndarray,
                   shapes_per_hue: int = 2) -> dict:
    """counter 物体 hue/shape/both 分解 + snap-to-canonical-shape 率（同 eval_multiobject_res）。"""
    can_shapes = _canonical_shapes_by_hue(shapes_per_hue)
    cat = {"both_ok": 0, "hue_ok_shape_bad": 0, "shape_ok_hue_bad": 0, "both_bad": 0}
    snap = 0
    n = 0
    hue_ok_n = shape_ok_n = both_n = 0
    for i in range(len(labels)):
        lab = labels[i]
        w = int(which[i])
        if w == 0:
            th, ts = int(lab[0]), int(lab[1])
            ph, ps = int(preds["left_hue"][i]), int(preds["left_shape"][i])
        else:
            th, ts = int(lab[2]), int(lab[3])
            ph, ps = int(preds["right_hue"][i]), int(preds["right_shape"][i])
        ho = bool(ph == th)
        so = bool(ps == ts)
        hue_ok_n += int(ho)
        shape_ok_n += int(so)
        both_n += int(ho and so)
        if ho and so:
            cat["both_ok"] += 1
        elif ho and not so:
            cat["hue_ok_shape_bad"] += 1
            if ps in can_shapes.get(th, set()):
                snap += 1
        elif (not ho) and so:
            cat["shape_ok_hue_bad"] += 1
        else:
            cat["both_bad"] += 1
        n += 1

    def frac(a, b):
        return float(a / b) if b else float("nan")

    return {
        "n": n,
        "hue_acc": frac(hue_ok_n, n),
        "shape_acc": frac(shape_ok_n, n),
        "paired_acc": frac(both_n, n),
        "cat_both_ok": frac(cat["both_ok"], n),
        "cat_hue_ok_shape_bad": frac(cat["hue_ok_shape_bad"], n),
        "cat_shape_ok_hue_bad": frac(cat["shape_ok_hue_bad"], n),
        "cat_both_bad": frac(cat["both_bad"], n),
        "snap_to_canonical_shape_rate": frac(snap, cat["hue_ok_shape_bad"])
        if cat["hue_ok_shape_bad"] else 0.0,
    }


def partner_decomp(preds: dict, labels: np.ndarray, which: np.ndarray) -> dict:
    n = len(labels)
    hue_ok = shape_ok = both = 0
    for i in range(n):
        lab = labels[i]
        w = int(which[i])
        if w == 0:      # partner 在右
            th, ts = int(lab[2]), int(lab[3])
            ph, ps = int(preds["right_hue"][i]), int(preds["right_shape"][i])
        else:           # partner 在左
            th, ts = int(lab[0]), int(lab[1])
            ph, ps = int(preds["left_hue"][i]), int(preds["left_shape"][i])
        ho, so = bool(ph == th), bool(ps == ts)
        hue_ok += int(ho)
        shape_ok += int(so)
        both += int(ho and so)

    def frac(a, b):
        return float(a / b) if b else float("nan")

    return {"n": n, "hue_acc": frac(hue_ok, n), "shape_acc": frac(shape_ok, n),
            "paired_acc": frac(both, n)}


# --------------------------------------------------------------------------
# Mask IoU
# --------------------------------------------------------------------------
def gt_mask_from_background(img_uint8: np.ndarray, res: int, threshold: float = MASK_THRESHOLD) -> np.ndarray:
    """由 background_map 计算真值前景 mask（docs/66 §5.3）：|x-bg| 通道最大 > 0.05。"""
    bg = background_map(res)
    diff = np.abs(np.asarray(img_uint8, dtype=np.float32) / 255.0 - bg).max(axis=-1)
    return diff > threshold


def gt_masks_batch(imgs: np.ndarray, res: int, threshold: float = MASK_THRESHOLD) -> np.ndarray:
    return np.stack([gt_mask_from_background(im, res, threshold) for im in imgs], 0).astype(np.float32)


@torch.no_grad()
def mask_iou_split(adapter, imgs: np.ndarray, res: int, batch: int = 16):
    """若 tokenizer 有 mask 输出则算 IoU；返回 (report or None)。"""
    if not hasattr(adapter, "predict_mask"):
        return None
    device = (next(iter(adapter.tok.parameters())).device
              if isinstance(adapter, PiTAdapter) else next(adapter.model.parameters()).device)
    gt = gt_masks_batch(imgs, res)
    ious = []
    got_any = False
    for s in range(0, len(imgs), batch):
        x = to_tensor(imgs[s:s + batch]).to(device)
        m = adapter.predict_mask(x)
        if m is None:
            return None
        got_any = True
        if isinstance(m, dict):
            for k in ("mask", "S", "occupancy", "shape_mask"):
                if k in m:
                    m = m[k]
                    break
        if not torch.is_tensor(m):
            return None
        m = m.float().cpu()
        if m.dim() == 3:
            m = m.unsqueeze(1)
        if m.shape[1] != 1:
            m = m[:, :1]
        if m.shape[-2:] != (res, res):
            m = torch.nn.functional.interpolate(m, size=(res, res), mode="nearest")
        pred = (m[:, 0] > 0.5).numpy().astype(np.float32)
        g = gt[s:s + batch]
        for i in range(len(g)):
            inter = float((pred[i] * g[i]).sum())
            union = float(((pred[i] + g[i]) > 0).sum())
            ious.append(inter / union if union > 0 else float("nan"))
    if not got_any or not ious:
        return None
    arr = np.asarray(ious, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean_iou": float(np.nanmean(arr)),
        "std_iou": float(np.nanstd(arr)),
        "min_iou": float(np.nanmin(arr)),
        "max_iou": float(np.nanmax(arr)),
        "threshold": float(MASK_THRESHOLD),
        "gt_mask_source": "background_map(|img-bg|.max(dim=1) > 0.05)",
        "pred_mask_source": "tokenizer.predict_mask/decode_mask (>0.5)",
    }


# --------------------------------------------------------------------------
# Linear probe（hue 泄漏）
# --------------------------------------------------------------------------
def _fit_probe(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=3000, C=1.0)
    clf.fit(scaler.transform(Xtr), ytr)
    return clf.predict(scaler.transform(Xte))


@torch.no_grad()
def _features_for(adapter, imgs: np.ndarray, batch: int, mode: str):
    feats = []
    fname = "full_latent"
    device = (next(iter(adapter.tok.parameters())).device
              if isinstance(adapter, PiTAdapter) else next(adapter.model.parameters()).device)
    for s in range(0, len(imgs), batch):
        x = to_tensor(imgs[s:s + batch]).to(device)
        if mode == "shape":
            f, fname = adapter.shape_features(x)
        else:
            f, fname = adapter.full_features(x), "full_latent"
        feats.append(f.detach().float().cpu().numpy())
    return np.concatenate(feats, 0), fname


def run_probe_hue(adapter, train_imgs, train_lab, seen_imgs, seen_lab,
                  ho_imgs, ho_lab, batch: int = 64) -> dict | None:
    Xtr, feature = _features_for(adapter, train_imgs, batch, "shape")
    Xseen, f2 = _features_for(adapter, seen_imgs, batch, "shape")
    Xho, f3 = _features_for(adapter, ho_imgs, batch, "shape")
    # 若不同 split 得到的特征名不一致（不应发生），取 train 的
    feature = feature if feature != "full_latent" else f2 if f2 != "full_latent" else f3
    out = {"feature": feature, "n_train": int(len(train_imgs)),
           "n_seen": int(len(seen_imgs)), "n_heldout": int(len(ho_imgs)),
           "dim": int(Xtr.shape[1])}
    accs = {}
    for target, col, key in (("left_hue", 0, "left_hue"), ("right_hue", 2, "right_hue")):
        ytr = train_lab[:, col].astype(np.int64)
        pred_seen = _fit_probe(Xtr, ytr, Xseen)
        pred_ho = _fit_probe(Xtr, ytr, Xho)
        acc_seen = float((pred_seen == seen_lab[:, col]).mean())
        acc_ho = float((pred_ho == ho_lab[:, col]).mean())
        out[key] = {"seen": acc_seen, "heldout": acc_ho}
        accs[key] = (acc_seen, acc_ho)
    out["mean"] = {
        "seen": float(np.mean([v[0] for v in accs.values()])),
        "heldout": float(np.mean([v[1] for v in accs.values()])),
    }
    return out


# --------------------------------------------------------------------------
# Swap fidelity（仅 A2/A3）
# --------------------------------------------------------------------------
def _merge_shape_color(shape_parts: dict, color_parts: dict) -> dict:
    """shape 部分取 shape_parts，颜色部分换成 color_parts（A2: h_c；A3: color_z）。"""
    out = dict(shape_parts)
    for k in ("h_c", "color_z", "color", "color_feat", "c"):
        if k in out and k in color_parts:
            out[k] = color_parts[k]
    for k in ("color_mu", "color_logvar"):
        if k in out and k in color_parts:
            out[k] = color_parts[k]
    return out


@torch.no_grad()
def run_swap(adapter, imgs: np.ndarray, labels: np.ndarray, judge: SceneJudge,
             res: int, batch: int = 16) -> dict | None:
    """test_seen 两两配对 i↔i+1，双向 swap shape/color。"""
    if not adapter.swap_capable():
        return {
            "available": False,
            "reason": "tokenizer 未提供 encode_parts/decode_parts（或缺少 h_c/color_z 颜色分支），"
                      "swap 不适用（A1/π-T/T-VAE）。",
        }
    n_pairs = len(imgs) // 2
    if n_pairs < 1:
        return {"available": False, "reason": "图像不足，无法配对"}
    idx_a = np.arange(0, 2 * n_pairs, 2)
    idx_b = np.arange(1, 2 * n_pairs, 2)
    device = next(adapter.model.parameters()).device

    def parts_of(idx):
        x = to_tensor(imgs[idx]).to(device)
        return adapter.encode_parts(x)

    parts_a = parts_of(idx_a)
    parts_b = parts_of(idx_b)
    directions = {}
    all_shape, all_color = [], []
    for name, shape_parts, color_parts, shape_labels, color_labels in (
        ("shapeA_colorB", parts_a, parts_b, labels[idx_a], labels[idx_b]),
        ("shapeB_colorA", parts_b, parts_a, labels[idx_b], labels[idx_a]),
    ):
        merged = _merge_shape_color(shape_parts, color_parts)
        rec = adapter.decode_parts(merged)
        rec = rec.detach().float().clamp(0, 1)
        pred_np = rec.permute(0, 2, 3, 1).cpu().numpy()
        sc = judge.score(pred_np, shape_labels)
        pr = sc["preds"]
        shape_ok = ((pr["left_shape"] == shape_labels[:, 1]) &
                    (pr["right_shape"] == shape_labels[:, 3]))
        color_ok = ((pr["left_hue"] == color_labels[:, 0]) &
                    (pr["right_hue"] == color_labels[:, 2]))
        directions[name] = {
            "n": int(len(shape_labels)),
            "shape_fidelity": float(shape_ok.mean()),
            "color_fidelity": float(color_ok.mean()),
            "shape_left_acc": float((pr["left_shape"] == shape_labels[:, 1]).mean()),
            "shape_right_acc": float((pr["right_shape"] == shape_labels[:, 3]).mean()),
            "color_left_acc": float((pr["left_hue"] == color_labels[:, 0]).mean()),
            "color_right_acc": float((pr["right_hue"] == color_labels[:, 2]).mean()),
        }
        all_shape.append(shape_ok)
        all_color.append(color_ok)
    shape_all = np.concatenate(all_shape)
    color_all = np.concatenate(all_color)
    return {
        "available": True,
        "n_pairs": int(n_pairs),
        "n": int(len(shape_all)),
        "shape_fidelity": float(shape_all.mean()),
        "color_fidelity": float(color_all.mean()),
        "directions": directions,
        "protocol": "test_seen 两两配对 i↔i+1；shape from 一图 + color from 另一图；"
                    "SceneJudge 评 shape/color 两物体同时命中。",
    }


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="AE/tokenizer ckpt 路径")
    ap.add_argument("--res", type=int, default=128)
    ap.add_argument("--prep", default=r"D:\Pi\data\prepared")
    ap.add_argument("--prefix", default="mo2_128")
    ap.add_argument("--heldout-prefix", default="mo2_128_tokenheldout")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--probe", type=_bool, default=True)
    ap.add_argument("--swap", type=_bool, default=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--judge-calib-min", type=float, default=JUDGE_CALIB_MIN)
    args = ap.parse_args()

    t0 = time.time()
    from pi.utils.common import device, set_seed
    set_seed(0)
    dev = device()
    if args.outdir is None:
        stem = os.path.splitext(os.path.basename(args.ckpt))[0]
        parent = os.path.basename(os.path.dirname(os.path.abspath(args.ckpt)))
        args.outdir = os.path.join(r"D:\Pi\runs\factorization\evals\tokenheldout",
                                   f"{parent}_{stem}")
    os.makedirs(args.outdir, exist_ok=True)
    print(f"device={dev}  res={args.res}  ckpt={args.ckpt}")
    print(f"outdir={args.outdir}")

    # ---- 数据 ----
    seen_imgs = _load_np(args.prep, f"{args.prefix}_test_seen_imgs")
    seen_lab = _load_np(args.prep, f"{args.prefix}_test_seen_labels").astype(np.int64)
    ho_imgs = _load_np(args.prep, f"{args.heldout_prefix}_imgs")
    ho_lab = _load_np(args.prep, f"{args.heldout_prefix}_labels").astype(np.int64)
    ho_which = _load_np(args.prep, f"{args.heldout_prefix}_which").astype(np.int64)
    val_imgs = _load_np(args.prep, f"{args.prefix}_val_imgs")
    val_lab = _load_np(args.prep, f"{args.prefix}_val_labels").astype(np.int64)
    print(f"seen={len(seen_imgs)}  token-heldout={len(ho_imgs)}  val={len(val_imgs)}")
    assert len(ho_imgs) == 200, f"token-heldout 应为 200，实际 {len(ho_imgs)}"

    # ---- 加载 tokenizer ----
    adapter, kind, cfgd, load_note = load_any(args.ckpt, dev, args.res)
    print(f"[load] kind={kind}  note={load_note}  native_size={adapter.native_size}")
    nparam = sum(p.numel() for p in (adapter.tok.parameters() if isinstance(adapter, PiTAdapter)
                                     else adapter.model.parameters()))
    print(f"[load] params={nparam/1e6:.3f}M")

    # ---- SceneJudge 校准：真值 seen+heldout ----
    judge = SceneJudge(res=args.res)
    cal = judge.score(np.concatenate([seen_imgs, ho_imgs], 0),
                      np.concatenate([seen_lab, ho_lab], 0))
    calibrated_ok = bool(cal["both_acc"] >= args.judge_calib_min)
    calibration = {
        "n": int(len(seen_imgs) + len(ho_imgs)),
        "both_acc": float(cal["both_acc"]),
        "left_acc": float(cal["left_acc"]),
        "right_acc": float(cal["right_acc"]),
        "left_hue_acc": float(cal["left_hue_acc"]),
        "left_shape_acc": float(cal["left_shape_acc"]),
        "right_hue_acc": float(cal["right_hue_acc"]),
        "right_shape_acc": float(cal["right_shape_acc"]),
        "threshold": float(args.judge_calib_min),
        "calibrated_ok": calibrated_ok,
        "verdict": "OK" if calibrated_ok else "JUDGE-FAIL",
    }
    print(f"[judge] both={cal['both_acc']:.4f} left={cal['left_acc']:.4f} "
          f"right={cal['right_acc']:.4f} -> {'OK' if calibrated_ok else 'JUDGE-FAIL'}")
    if not calibrated_ok:
        print("JUDGE-FAIL: SceneJudge 真值校准 both_acc < 0.99，后续指标不可信。")

    # ---- roundtrip seen / heldout ----
    print("roundtrip seen ...")
    rt_seen, rec_seen = roundtrip_metrics(adapter, seen_imgs, seen_lab, judge, args.res, args.batch)
    print(f"  seen both={rt_seen['both_acc']:.4f} psnr={rt_seen['psnr']['mean']:.2f}dB "
          f"std={rt_seen['decode_std']:.4f}")
    print("roundtrip token-heldout ...")
    rt_ho, rec_ho = roundtrip_metrics(adapter, ho_imgs, ho_lab, judge, args.res, args.batch)
    print(f"  heldout both={rt_ho['both_acc']:.4f} psnr={rt_ho['psnr']['mean']:.2f}dB "
          f"std={rt_ho['decode_std']:.4f}")

    # ---- 分解 ----
    sc_ho = judge.score(to_numpy_imgs(rec_ho), ho_lab)
    decomposition = {
        "heldout_n": int(len(ho_lab)),
        "counter_object": counter_decomp(sc_ho["preds"], ho_lab, ho_which),
        "partner_object": partner_decomp(sc_ho["preds"], ho_lab, ho_which),
    }
    cd = decomposition["counter_object"]
    print(f"[decomp] counter hue={cd['hue_acc']:.3f} shape={cd['shape_acc']:.3f} "
          f"paired={cd['paired_acc']:.3f} snap={cd['snap_to_canonical_shape_rate']:.3f}")

    # ---- val PSNR ----
    print("roundtrip val (PSNR only) ...")
    rec_val, _ = run_encode_decode(adapter, val_imgs, args.res, args.batch)
    val_psnr = psnr_stats(rec_val, to_tensor(val_imgs))
    val_decode_std = decode_std(rec_val)
    train_fail = bool(val_psnr["mean"] < 20.0 or val_decode_std < 0.02)
    print(f"  val PSNR={val_psnr['mean']:.2f}dB std={val_decode_std:.4f}"
          f"{'  TRAIN-FAIL(坍塌)' if train_fail else ''}")

    # ---- mask IoU ----
    mask_iou = None
    if hasattr(adapter, "predict_mask"):
        mi_seen = mask_iou_split(adapter, seen_imgs, args.res, args.batch)
        mi_ho = mask_iou_split(adapter, ho_imgs, args.res, args.batch)
        if mi_seen is not None or mi_ho is not None:
            mask_iou = {"available": True, "seen": mi_seen, "heldout": mi_ho}
            print(f"[mask] seen IoU={mi_seen['mean_iou'] if mi_seen else float('nan'):.3f} "
                  f"heldout IoU={mi_ho['mean_iou'] if mi_ho else float('nan'):.3f}")
    print(f"[mask] {'null（该 tokenizer 无 mask 输出）' if mask_iou is None else 'computed'}")

    # ---- hue 泄漏 probe ----
    probe = None
    if args.probe:
        print("linear probe (hue leakage) ...")
        train_imgs = _load_np(args.prep, f"{args.prefix}_train_imgs")
        train_lab = _load_np(args.prep, f"{args.prefix}_train_labels").astype(np.int64)
        probe = run_probe_hue(adapter, train_imgs, train_lab, seen_imgs, seen_lab,
                              ho_imgs, ho_lab, batch=max(args.batch, 32))
        print(f"  feature={probe['feature']} dim={probe['dim']}")
        for k in ("left_hue", "right_hue"):
            print(f"  {k}: seen={probe[k]['seen']:.3f} heldout={probe[k]['heldout']:.3f}")
    else:
        print("[probe] skipped (--probe false)")

    # ---- swap ----
    swap = None
    swap_note = None
    swap_supported = bool(hasattr(adapter, "swap_capable") and adapter.swap_capable())
    if args.swap:
        print("swap fidelity ...")
        swap_res = run_swap(adapter, seen_imgs, seen_lab, judge, args.res, args.batch)
        if swap_res and swap_res.get("available"):
            swap = swap_res
            print(f"  shape={swap['shape_fidelity']:.3f} color={swap['color_fidelity']:.3f} "
                  f"n={swap['n']}")
        else:
            swap_note = swap_res.get("reason") if swap_res else "unavailable"
            print(f"  null: {swap_note}")
    else:
        swap_note = "--swap false（未评估）"
        print("[swap] skipped (--swap false)")

    # ---- gates ----
    seen_ok = bool(rt_seen["both_acc"] >= SEEN_MIN)
    ho_ok = bool(rt_ho["both_acc"] >= HELDOUT_MIN)
    kind_l = str(kind).lower()
    swap_required = bool(kind_l in SWAP_REQUIRED_KINDS)   # SF-1：A2/A3 必须评估 swap
    swap_applicable = bool(swap_supported and swap is not None)
    swap_shape_ok = bool(swap_applicable and swap["shape_fidelity"] >= SWAP_SHAPE_MIN)
    swap_color_ok = bool(swap_applicable and swap["color_fidelity"] >= SWAP_COLOR_MIN)
    if swap_required:
        swap_gate_ok = bool(swap_supported and swap_applicable
                            and swap_shape_ok and swap_color_ok)
    else:
        swap_gate_ok = True      # A0/A1/A4：swap 不适用
    tokenizer_pass = bool(calibrated_ok and seen_ok and ho_ok and not train_fail and swap_gate_ok)
    gates = {
        "judge_calibrated": calibrated_ok,
        "train_fail": train_fail,
        "tokenizer_pass": tokenizer_pass,
        "components": {
            "seen_both_ge_0.95": {"value": rt_seen["both_acc"], "threshold": SEEN_MIN, "pass": seen_ok},
            "heldout_both_ge_0.90": {"value": rt_ho["both_acc"], "threshold": HELDOUT_MIN, "pass": ho_ok},
            "swap_required": swap_required,
            "swap_supported": swap_supported,
            "swap_evaluated": swap_applicable,
            "swap_shape_ge_0.80": {"value": swap["shape_fidelity"] if swap_applicable else None,
                                   "threshold": SWAP_SHAPE_MIN, "pass": swap_shape_ok,
                                   "applicable": swap_applicable},
            "swap_color_ge_0.90": {"value": swap["color_fidelity"] if swap_applicable else None,
                                    "threshold": SWAP_COLOR_MIN, "pass": swap_color_ok,
                                    "applicable": swap_applicable},
        },
    }

    payload = {
        "meta": {
            "ckpt": os.path.abspath(args.ckpt),
            "kind": kind,
            "cfg": cfgd,
            "res": int(args.res),
            "prep": os.path.abspath(args.prep),
            "prefix": args.prefix,
            "heldout_prefix": args.heldout_prefix,
            "n_seen": int(len(seen_imgs)),
            "n_heldout": int(len(ho_imgs)),
            "n_val": int(len(val_imgs)),
            "probe": bool(args.probe),
            "swap": bool(args.swap),
            "params_m": float(nparam / 1e6),
            "token_shape": rt_seen.get("token_shape"),
            "load_note": load_note,
            "device": str(dev),
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "calibration": calibration,
        "psnr": {"val": val_psnr, "val_decode_std": val_decode_std},
        "collapse": {
            "val_psnr_db": val_psnr["mean"],
            "val_decode_std": val_decode_std,
            "criteria": "val PSNR >= 20 dB 且 val per-image decode std >= 0.02（docs/66 §5.6）",
            "train_fail": train_fail,
        },
        "roundtrip": {"seen": rt_seen, "heldout": rt_ho},
        "decomposition": decomposition,
        "mask_iou": mask_iou,
        "probe_hue": probe,
        "swap": swap,
        "swap_note": swap_note,
        "gates": gates,
    }
    jpath = os.path.join(args.outdir, "eval.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("\n" + "=" * 72)
    print(f"  tokenizer kind={kind}")
    print(f"  seen both={rt_seen['both_acc']:.4f} (>=0.95: {seen_ok})")
    print(f"  heldout both={rt_ho['both_acc']:.4f} (>=0.90: {ho_ok})")
    if swap_applicable:
        print(f"  swap shape={swap['shape_fidelity']:.4f} (>=0.80: {swap_shape_ok})  "
              f"color={swap['color_fidelity']:.4f} (>=0.90: {swap_color_ok})")
    print(f"  => tokenizer_pass = {tokenizer_pass}")
    print("=" * 72)
    print("JSON ->", jpath)


if __name__ == "__main__":
    main()
