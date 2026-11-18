"""Step 0/1 独立 val-flow 评估：任意 train_v2_fast ckpt + 逐图配对对比。

背景（docs/54 §5 Step 0/1）
---------------------------
Step 0.3 要求 val 用满 1500（训练内部只测 ``val[:256]``），Step 1 的 token 带宽
从 patch=4（64 token × 64 维）换成 patch=2（256 token × 16 维）。本脚本是独立于
训练进程的评测入口，不依赖 ``train_v2_fast.eval_val_raw``，但**复现其 z0/t/target
生成逻辑**，因此同一 ckpt、同一 val 切片、同一 ``--val_batch`` 下的结果可与训练
曲线对齐（见下）。

与 ``train_v2_fast.eval_val_raw``（train_v2_fast.py:464-488）的对齐约定
---------------------------------------------------------------------
1. ``g = torch.Generator(device=dev).manual_seed(20240101)``；
2. 按 val 顺序逐 batch：``z0 = torch.randn(zb1.shape, device=dev, generator=g)``，
   ``t = torch.rand(m, device=dev, generator=g).clamp(1e-3, 1 - 1e-3)``；
3. ``zt = (1 - t) * z0 + t * zb1``，``target = zb1 if pred == "x" else zb1 - z0``；
4. batch 内 loss 为 ``F.mse_loss(v.float(), target)``（对全部元素求均值）；
5. ``text_mask`` 仅当 ckpt 的 ``args.text_mask is True`` 时传给模型，否则传 None
   （旧 ckpt 行为逐位一致）；``pred`` 读 ckpt 的 ``args.pred``（缺失→"v"）；
6. patch 由 ckpt 的 ``cfg.token_dim`` 推断：64→patch4（64 token），16→patch2
   （256 token），并用 manifest 的 ``latent_shape`` 交叉校验 ``cfg.n_tokens``。

**注意**：z0/t 的随机序列依赖 device 与 batch 形状。要与训练日志中的 val_loss
逐位对齐，必须 (a) 使用与训练相同的设备类型（训练在 CUDA 上跑就用 CUDA 评测；
CPU 的 RNG 流不同），(b) ``--val_batch`` 与训练时一致，(c) val 切片与训练一致
（``dit_base_s0`` 用 ``split_f1_monitor.json`` 的 256 张；Step 0.3 全量用
``split_v2.json`` 的 1500 张）。

典型用法
--------
Step 0.3 全量 val-flow（1500 张，b32，与训练相同 seed）::

    D:\\Pi\\.venv\\Scripts\\python.exe scripts\\eval_step01.py ^
        --ckpt runs\\genfloor\\dit_mask_s0\\model_best.pt ^
        --data runs\\real\\qwen15k\\latents.npy ^
        --split_json runs\\real\\qwen15k\\split_v2.json ^
        --val_batch 32 --out runs\\genfloor\\eval_dit_mask_s0_val1500.json

与训练日志对齐的复算（256 张 monitor val，b32，应从 1.1036 复现）::

    D:\\Pi\\.venv\\Scripts\\python.exe scripts\\eval_step01.py ^
        --ckpt runs\\genfloor\\dit_base_s0\\model_best.pt ^
        --split_json runs\\real\\qwen15k\\split_f1_monitor.json ^
        --val_batch 32 --out runs\\genfloor\\_eval_smoke\\align_dit_base_256.json

两个 ckpt 逐图配对 Δ（同一 val 顺序 + 固定 seed 20240101）::

    D:\\Pi\\.venv\\Scripts\\python.exe scripts\\eval_step01.py ^
        --ckpt runs\\genfloor\\dit_base_s0\\model_best.pt ^
        --compare runs\\genfloor\\dit_mask_s0\\model_best.pt ^
        --split_json runs\\real\\qwen15k\\split_v2.json ^
        --val_limit 512 --val_batch 32 ^
        --out runs\\genfloor\\compare_base_vs_mask.json

脚本只读 ckpt / 数据，不修改任何已有文件；smoke 产物建议写到
``runs/genfloor/_eval_smoke/``。
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as _dt
import gc
import hashlib
import json
import math
import os
import sys
import time
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pi.models.arms_v2 import ArmConfig, build_arm  # noqa: E402
from pi.models.latent_patch import patchify  # noqa: E402


# ---------------------------------------------------------------------------
# 通用 helpers（read_npz_rows / TextSource 复用 eval_val_flow.py 的逻辑）
# ---------------------------------------------------------------------------
def _resolve(path: str, base: str = ROOT) -> str:
    """相对路径按仓库根目录解析（ckpt 内 args 记录的是仓库相对路径）。"""
    if not path:
        return path
    return path if os.path.isabs(path) else os.path.abspath(os.path.join(base, path))


def _make_config(cfg_dict: dict) -> ArmConfig:
    """ArmConfig(**ckpt['cfg']) 兼容版：忽略/兜底 ckpt 里多出的字段。"""
    fields = {f.name for f in dataclasses.fields(ArmConfig)}
    cfg = ArmConfig(**{k: v for k, v in cfg_dict.items() if k in fields})
    for k, v in cfg_dict.items():
        if k not in fields:
            setattr(cfg, k, v)
    return cfg


def read_npz_rows(path: str, key: str, indices: np.ndarray) -> np.ndarray:
    """从**未压缩** npz 中按行读取子集，避免把 1.8GB 的 text_emb 全量读进内存。

    仅支持 np.savez 默认的 ZIP_STORED 布局（本项目 text_emb.npz 即如此）；
    若条目被压缩则回退到 np.load 全量读取。
    """
    indices = np.asarray(indices, dtype=np.int64)
    with zipfile.ZipFile(path) as zf:
        info = zf.getinfo(key + ".npy")
        if info.compress_type != zipfile.ZIP_STORED:
            with np.load(path) as z:
                return np.asarray(z[key])[indices]
        f = zf.open(info, "r")
        try:
            import numpy.lib.format as npf

            version = npf.read_magic(f)
            if version == (1, 0):
                shape, fortran, dtype = npf.read_array_header_1_0(f)
            elif version == (2, 0):
                shape, fortran, dtype = npf.read_array_header_2_0(f)
            else:  # pragma: no cover - 未来格式
                raise ValueError(f"unsupported npy version {version}")
            if fortran:
                raise ValueError("Fortran-order npz entry not supported for row slicing")
            row_bytes = int(np.prod(shape[1:], dtype=np.int64)) * dtype.itemsize
            base = f.tell()
            out = np.empty((len(indices),) + tuple(shape[1:]), dtype=dtype)
            for i, idx in enumerate(indices):
                if idx < 0 or idx >= shape[0]:
                    raise IndexError(f"{key} row {idx} out of range {shape[0]}")
                f.seek(base + int(idx) * row_bytes)
                buf = f.read(row_bytes)
                if len(buf) != row_bytes:
                    raise IOError(f"short read for {key} row {idx}")
                out[i] = np.frombuffer(buf, dtype=dtype).reshape(shape[1:])
            return out
        finally:
            f.close()


class TextSource:
    """与 train_v2_fast.make_text_source 的 val 分支对齐的文本条件读取器。"""

    def __init__(self, kind: str, payload, n_val: int, cfg: ArmConfig, dev: torch.device):
        self.kind = kind
        self.payload = payload
        self.n_val = n_val
        self.cfg = cfg
        self.dev = dev

    def get(self, start: int, end: int):
        if self.kind == "npz":
            emb, mask = self.payload
            return emb[start:end].float().to(self.dev), mask[start:end].to(self.dev)
        if self.kind == "zeros":
            return (torch.zeros(end - start, self.cfg.text_len, self.cfg.text_dim, device=self.dev),
                    None)
        if self.kind == "rand":
            pool = self.payload
            return pool[start:end].to(self.dev), None
        raise ValueError(f"unknown text source kind {self.kind}")


def build_text_source(ckpt_args: dict, cfg: ArmConfig, val_global_idx: np.ndarray,
                      dev: torch.device, text_npz_override: str = "") -> TextSource:
    rel = text_npz_override or ckpt_args.get("text_npz", "")
    if rel:
        path = _resolve(str(rel))
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"text embedding npz 不存在: {path}（ckpt args.text_npz={rel!r}）；"
                f"请用 --text_npz 指定正确路径")
        emb = torch.from_numpy(read_npz_rows(path, "emb", val_global_idx))
        mask = torch.from_numpy(read_npz_rows(path, "mask", val_global_idx))
        if emb.shape[1] != cfg.text_len or emb.shape[2] != cfg.text_dim:
            print(f"WARNING: text_emb shape {tuple(emb.shape)} 与 cfg text_len={cfg.text_len} "
                  f"text_dim={cfg.text_dim} 不一致（以 npz 为准继续）", flush=True)
            cfg.text_len = int(emb.shape[1])
            cfg.text_dim = int(emb.shape[2])
        return TextSource("npz", (emb, mask), len(val_global_idx), cfg, dev)

    mode = str(ckpt_args.get("text_mode", "none"))
    n = len(val_global_idx)
    if mode == "none":
        return TextSource("zeros", None, n, cfg, dev)
    if mode == "rand":
        g = torch.Generator(device="cpu").manual_seed(int(ckpt_args.get("seed", 0)) + 7)
        pool = torch.randn(n, cfg.text_len, cfg.text_dim, generator=g) * 0.5
        return TextSource("rand", pool, n, cfg, dev)
    raise ValueError(
        f"ckpt 使用 text_mode={mode!r}，但未提供 --text_npz / args.text_npz；"
        f"本脚本不重建 CLIP 文本编码器，请显式传 --text_npz")


# ---------------------------------------------------------------------------
# ckpt 元信息 / patch 推断 / 参数指纹
# ---------------------------------------------------------------------------
def infer_patch(cfg_dict: dict, latent_shape, cli_patch: int = 0) -> tuple[int, str]:
    """由 cfg.token_dim 与 latent 通道数推断 patch，并用 cfg.n_tokens 交叉校验。

    约定（docs/54 §3）：latent 为 4×32×32 时，token_dim=64→patch4（64 token），
    token_dim=16→patch2（256 token）。返回 (patch, reason)。
    """
    token_dim = int(cfg_dict.get("token_dim", 0))
    n_tokens = int(cfg_dict.get("n_tokens", 0))
    C = int(latent_shape[0]) if latent_shape else 4
    if cli_patch:
        p = int(cli_patch)
        reason = f"--patch={p} 显式指定"
        if token_dim != C * p * p:
            raise SystemExit(
                f"ERROR: --patch={p} 与 ckpt token_dim={token_dim} 不匹配"
                f"（期望 token_dim=C*patch^2={C * p * p}，C={C}）")
    else:
        ratio = token_dim / max(C, 1)
        p = int(round(math.sqrt(ratio)))
        if p <= 0 or C * p * p != token_dim:
            raise SystemExit(
                f"ERROR: 无法从 token_dim={token_dim}（latent 通道 C={C}）推断 patch；"
                f"请用 --patch 显式指定")
        reason = f"token_dim={token_dim}, C={C} → patch={p}"
    if latent_shape:
        H, W = int(latent_shape[1]), int(latent_shape[2])
        expect_ntok = (H // p) * (W // p)
        if H % p or W % p or expect_ntok != n_tokens:
            raise SystemExit(
                f"ERROR: patch={p} 与 ckpt 不一致：latent_shape={list(latent_shape)} → "
                f"n_tokens 应为 {expect_ntok}，但 ckpt cfg.n_tokens={n_tokens}")
        reason += f"; latent_shape={list(latent_shape)} → n_tokens={expect_ntok} 校验通过"
    return p, reason


def param_sha256(state_dict: dict) -> str:
    """对 state_dict 做稳定的参数指纹（key 排序 + shape/dtype + 原始字节）。"""
    h = hashlib.sha256()
    for k in sorted(state_dict.keys()):
        t = state_dict[k]
        h.update(k.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        a = t.detach().cpu().contiguous()
        if a.dtype == torch.bfloat16:
            h.update(a.view(torch.uint8).numpy().tobytes())
        else:
            h.update(a.numpy().tobytes())
    return h.hexdigest()


def cfg_sha256(cfg_dict: dict) -> str:
    s = json.dumps(cfg_dict, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _ckpt_tag(path: str) -> str:
    """给 --dump_pred_dir 生成稳定且可读的子目录名。"""
    p = os.path.abspath(path)
    parent = os.path.basename(os.path.dirname(p)) or "ckpt"
    stem = os.path.splitext(os.path.basename(p))[0]
    return f"{parent}_{stem}"


# ---------------------------------------------------------------------------
# 数据 / 文本 / 评估
# ---------------------------------------------------------------------------
def prepare_data(args) -> dict:
    data_path = _resolve(args.data)
    if not os.path.exists(data_path):
        raise SystemExit(f"ERROR: --data 不存在: {data_path}")
    manifest_path = _resolve(args.manifest) if args.manifest else os.path.join(
        os.path.dirname(data_path), "manifest.json")
    split_path = _resolve(args.split_json)
    if not os.path.exists(manifest_path):
        raise SystemExit(f"ERROR: --manifest 不存在: {manifest_path}")
    if not os.path.exists(split_path):
        raise SystemExit(f"ERROR: --split_json 不存在: {split_path}")

    man = json.load(open(manifest_path, encoding="utf-8"))
    if "latent_channel_mean" not in man or "latent_channel_std" not in man:
        raise SystemExit("ERROR: manifest 缺少 latent_channel_mean/latent_channel_std")
    latent_shape = man.get("latent_shape") or [4, 32, 32]

    sp = json.load(open(split_path, encoding="utf-8"))
    if "val" not in sp:
        raise SystemExit(f"ERROR: {split_path} 没有 'val' 字段")
    val_all = list(sp["val"])
    if args.val_offset < 0:
        raise SystemExit("ERROR: --val_offset 必须 >= 0")
    if args.val_offset >= len(val_all):
        raise SystemExit(f"ERROR: --val_offset={args.val_offset} >= val 长度 {len(val_all)}")
    if args.val_limit < 0:
        raise SystemExit("ERROR: --val_limit 必须 >= 0（0=全量）")
    end = len(val_all) if args.val_limit == 0 else args.val_offset + args.val_limit
    if end > len(val_all):
        raise SystemExit(
            f"ERROR: --val_offset({args.val_offset}) + --val_limit({args.val_limit}) "
            f"超过 val 长度 {len(val_all)}")
    val_global_idx = np.asarray(val_all[args.val_offset:end], dtype=np.int64)
    if val_global_idx.size == 0:
        raise SystemExit("ERROR: val 切片为空")

    zmm = np.load(data_path, mmap_mode="r")
    if zmm.ndim != 4:
        raise SystemExit(f"ERROR: --data 形状异常: {zmm.shape}（期望 (N,C,H,W)）")
    if int(val_global_idx.max()) >= zmm.shape[0]:
        raise SystemExit(
            f"ERROR: split 索引越界: max={int(val_global_idx.max())} >= N={zmm.shape[0]}")
    L = torch.from_numpy(np.array(zmm[val_global_idx])).float()
    del zmm
    cmean = torch.tensor(man["latent_channel_mean"]).view(1, 4, 1, 1)
    cstd = torch.tensor(man["latent_channel_std"]).view(1, 4, 1, 1)
    L_norm = (L - cmean) / cstd
    return {
        "data_path": data_path,
        "manifest_path": manifest_path,
        "split_path": split_path,
        "split_rule": sp.get("rule"),
        "val_global_idx": val_global_idx,
        "L_norm": L_norm,
        "latent_shape": latent_shape,
        "tok_cache": {},
    }


def get_tokens(data: dict, patch: int) -> torch.Tensor:
    """按 patch 生成 token，同一 patch 只算一次（两个 ckpt 对比时复用）。"""
    if patch not in data["tok_cache"]:
        data["tok_cache"][patch] = patchify(data["L_norm"], patch=patch)
    return data["tok_cache"][patch]


def load_ckpt_and_model(ckpt_path: str, args, data: dict, dev: torch.device) -> dict:
    ckpt_path = _resolve(ckpt_path)
    if not os.path.exists(ckpt_path):
        raise SystemExit(f"ERROR: --ckpt 不存在: {ckpt_path}")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for key in ("model", "cfg"):
        if key not in ck:
            raise SystemExit(f"ERROR: ckpt 缺少 '{key}' 字段: {ckpt_path}")
    ckpt_args = ck.get("args", {}) or {}
    cfg_dict = dict(ck["cfg"])
    arm = args.arm or ckpt_args.get("arm", "")
    if not arm:
        raise SystemExit("ERROR: 无法确定 arm：ckpt args 无 arm，请显式 --arm")
    if args.arm and ckpt_args.get("arm") and args.arm != ckpt_args["arm"]:
        print(f"WARNING: --arm={args.arm} 与 ckpt args.arm={ckpt_args['arm']} 不一致，"
              f"以 --arm 为准", flush=True)

    patch, patch_reason = infer_patch(cfg_dict, data["latent_shape"], args.patch)
    _arg_patch = ckpt_args.get("patch")
    if _arg_patch not in (None, "") and int(_arg_patch) != patch:
        raise SystemExit(
            f"ERROR: ckpt args.patch={_arg_patch} 与推断/指定的 patch={patch} 不一致"
            f"（cfg.token_dim={cfg_dict.get('token_dim')}）")
    text_mask_on = bool(ckpt_args.get("text_mask", False))
    pred = str(ckpt_args.get("pred") or "v")
    if pred not in ("v", "x"):
        raise SystemExit(f"ERROR: ckpt args.pred={pred!r} 非法（应为 v/x）")
    cfg = _make_config(cfg_dict)
    model = build_arm(arm, cfg).to(dev).eval()
    try:
        model.load_state_dict(ck["model"], strict=True)
    except RuntimeError as e:
        raise SystemExit(f"ERROR: ckpt state_dict 与 arm={arm} 结构不匹配:\n{e}")

    info = {
        "path": ckpt_path,
        "arm": arm,
        "steps_done": ck.get("steps_done"),
        "best_val": ck.get("best_val"),
        "best_step": ck.get("best_step"),
        "patch": patch,
        "patch_reason": patch_reason,
        "n_tokens": int(cfg.n_tokens),
        "token_dim": int(cfg.token_dim),
        "pred": pred,
        "text_mask": text_mask_on,
        "cfg": cfg_dict,
        "cfg_sha256": cfg_sha256(cfg_dict),
        "param_count": int(sum(v.numel() for v in ck["model"].values())),
        "param_sha256": None if args.no_param_hash else param_sha256(ck["model"]),
        "args_fingerprint": {k: ckpt_args.get(k) for k in (
            "arm", "patch", "text_mask", "pred", "text_mode", "text_npz", "data",
            "split_json", "val_batch", "batch", "steps", "lr", "width", "depth", "heads",
            "text_dropout", "ema_decay", "seed", "init_seed", "data_seed", "save_best")},
        "ckpt_args": ckpt_args,
    }
    return {"ck": ck, "model": model, "cfg": cfg, "args": ckpt_args, "info": info}


def run_eval(bundle: dict, data: dict, args, dev: torch.device,
             dump_dir: str = "") -> dict:
    """在固定 val 顺序上逐图评估一个 ckpt；返回 loss 数组与诊断。"""
    info = bundle["info"]
    model, cfg = bundle["model"], bundle["cfg"]
    patch = info["patch"]
    pred = info["pred"]
    text_mask_on = info["text_mask"]
    val_global_idx = data["val_global_idx"]
    n_val = len(val_global_idx)
    Tok = get_tokens(data, patch)
    text_src = build_text_source(bundle["args"], cfg, val_global_idx, dev, args.text_npz)

    if args.val_batch <= 0:
        raise SystemExit("ERROR: --val_batch 必须 > 0")

    per_loss = np.zeros(n_val, dtype=np.float64)
    pooled_sum = 0.0
    v_sum = None
    v_sq_sum = None
    v_count = 0
    dump = {"pred": [], "target": [], "t": [], "z0": [], "z1": []} if dump_dir else None

    was_training = model.training
    model.eval()
    with torch.no_grad():
        g = torch.Generator(device=dev).manual_seed(args.val_seed)
        for s in range(0, n_val, args.val_batch):
            zb1 = Tok[s:s + args.val_batch].to(dev)
            m = zb1.shape[0]
            # —— 与 train_v2_fast.eval_val_raw 逐行一致 ——
            z0 = torch.randn(zb1.shape, device=dev, generator=g)
            t = torch.rand(m, device=dev, generator=g).clamp(1e-3, 1 - 1e-3)
            tt = t[:, None, None]
            zt = (1 - tt) * z0 + tt * zb1
            target = zb1 if pred == "x" else (zb1 - z0)
            txt, txt_mask = text_src.get(s, s + m)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                v = model(zt, t, txt, text_mask=(txt_mask if text_mask_on else None))
            losses = F.mse_loss(v.float(), target, reduction="none").mean(dim=(1, 2))
            per_loss[s:s + m] = losses.double().cpu().numpy()
            pooled_sum += float(losses.double().sum())
            # 坍塌判据（docs/51 §0.3 C1）：固定 val batch 上速度场每维 std 的 5% 分位
            vf = v.float().reshape(-1, v.shape[-1])
            vs = vf.sum(dim=0).double()
            vq = (vf * vf).sum(dim=0).double()
            if v_sum is None:
                v_sum, v_sq_sum = vs, vq
            else:
                v_sum += vs
                v_sq_sum += vq
            v_count += int(vf.shape[0])
            if dump is not None:
                dump["pred"].append(v.float().cpu().numpy().astype(np.float32))
                dump["target"].append(target.float().cpu().numpy().astype(np.float32))
                dump["t"].append(t.float().cpu().numpy().astype(np.float32))
                dump["z0"].append(z0.float().cpu().numpy().astype(np.float32))
                dump["z1"].append(zb1.float().cpu().numpy().astype(np.float32))
    if was_training:
        model.train()

    v_mean = v_sum / max(v_count, 1)
    v_var = (v_sq_sum / max(v_count, 1) - v_mean * v_mean).clamp_min(0.0)
    v_std = torch.sqrt(v_var).cpu().numpy()

    pooled = pooled_sum / max(n_val, 1)
    mean = float(per_loss.mean())
    median = float(np.median(per_loss))
    std = float(per_loss.std(ddof=0))
    q25, q75 = (float(x) for x in np.percentile(per_loss, [25, 75]))
    if abs(mean - pooled) > 1e-9:
        print(f"WARNING: mean({mean:.9f}) != pooled({pooled:.9f})", flush=True)

    if dump is not None:
        os.makedirs(dump_dir, exist_ok=True)
        np.save(os.path.join(dump_dir, "pred.npy"), np.concatenate(dump["pred"], axis=0))
        np.save(os.path.join(dump_dir, "target.npy"), np.concatenate(dump["target"], axis=0))
        np.save(os.path.join(dump_dir, "t.npy"), np.concatenate(dump["t"], axis=0))
        np.save(os.path.join(dump_dir, "z0.npy"), np.concatenate(dump["z0"], axis=0))
        np.save(os.path.join(dump_dir, "z1.npy"), np.concatenate(dump["z1"], axis=0))
        np.save(os.path.join(dump_dir, "global_index.npy"), val_global_idx)
        with open(os.path.join(dump_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump({"pred_mode": pred, "patch": patch, "n": n_val,
                       "val_seed": args.val_seed, "val_batch": args.val_batch,
                       "param_sha256": info["param_sha256"]}, f, ensure_ascii=False, indent=2)
        print(f"[dump] {n_val} 个样本的 pred/target/t/z0/z1 → {dump_dir}", flush=True)

    return {
        "per_loss": per_loss,
        "loss": {
            "mean": mean,
            "median": median,
            "std": std,
            "pooled": float(pooled),
            "min": float(per_loss.min()),
            "max": float(per_loss.max()),
            "q25": q25,
            "q75": q75,
            "n": int(n_val),
        },
        "velocity_dim_std": {
            "p05": float(np.percentile(v_std, 5)),
            "min": float(v_std.min()),
            "max": float(v_std.max()),
            "dims": int(v_std.size),
            "collapse_v_p05_le_1e-4": bool(float(np.percentile(v_std, 5)) <= 1e-4),
        },
        "text_source_kind": text_src.kind,
    }


def bootstrap_stats(per_loss: np.ndarray, val_seed: int, n_boot: int) -> dict:
    n = len(per_loss)
    rng = np.random.default_rng(val_seed)
    boot_idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = per_loss[boot_idx].mean(axis=1)
    boot_medians = np.median(per_loss[boot_idx], axis=1)
    return {
        "n_boot": int(n_boot),
        "seed": int(val_seed),
        "unit": "image",
        "paired_note": ("按图有放回重采样；重采样索引只由 val_seed 与 n 决定，"
                        "两臂对同一 val slice 使用同一命令时索引矩阵完全相同，可直接做 paired Δ CI。"),
        "ci95_mean": [float(np.percentile(boot_means, 2.5)),
                      float(np.percentile(boot_means, 97.5))],
        "ci95_median": [float(np.percentile(boot_medians, 2.5)),
                        float(np.percentile(boot_medians, 97.5))],
    }


def bootstrap_delta(delta: np.ndarray, val_seed: int, n_boot: int) -> dict:
    n = len(delta)
    rng = np.random.default_rng(val_seed)
    boot_idx = rng.integers(0, n, size=(n_boot, n))
    boot_mean = delta[boot_idx].mean(axis=1)
    boot_median = np.median(delta[boot_idx], axis=1)
    return {
        "n_boot": int(n_boot),
        "seed": int(val_seed),
        "unit": "image",
        "delta_definition": "loss_b - loss_a（负值 = ckpt_b 更低/更好）",
        "ci95_mean_delta": [float(np.percentile(boot_mean, 2.5)),
                            float(np.percentile(boot_mean, 97.5))],
        "ci95_median_delta": [float(np.percentile(boot_median, 2.5)),
                              float(np.percentile(boot_median, 97.5))],
        "prob_b_better": float((boot_mean < 0).mean()),
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Step 0/1 独立 val-flow 评估：任意 train_v2_fast ckpt（自动 patch/text_mask/pred），"
                    "固定 z0/t，逐图 loss + bootstrap CI；可选两 ckpt 配对 Δ。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="主模型 ckpt（model.pt / model_best.pt，含 model/cfg/args）")
    ap.add_argument("--compare", default="", help="第二个 ckpt（与 --ckpt 做同 val 顺序的逐图配对 Δ）")
    ap.add_argument("--arm", default="", choices=["", "dit", "mmdit", "pi", "pi_v2a", "pi_v2b",
                                                  "setgen", "setgen_nogeo"],
                    help="模型臂；留空则用 ckpt args.arm")
    ap.add_argument("--patch", type=int, default=0, choices=[0, 2, 4],
                    help="patch 边长；0=由 ckpt cfg.token_dim 自动推断（推荐）")
    ap.add_argument("--data", default=r"runs\real\qwen15k\latents.npy", help="冻结 VAE latents.npy")
    ap.add_argument("--manifest", default="", help="数据 manifest.json（默认取 --data 同目录）")
    ap.add_argument("--split_json", default=r"runs\real\qwen15k\split_v2.json", help="train/val/test 划分")
    ap.add_argument("--val_offset", type=int, default=0, help="val 列表内起始偏移")
    ap.add_argument("--val_limit", type=int, default=0, help="val slice 图像数（0=全量 split['val']）")
    ap.add_argument("--val_batch", type=int, default=32,
                    help="评测 batch；与 train_v2_fast.eval_val_raw 相同的 batch 才能复现其随机序列")
    ap.add_argument("--val_seed", type=int, default=20240101,
                    help="z0/t Generator 种子（train_v2_fast.eval_val_raw 同款）")
    ap.add_argument("--n_boot", type=int, default=1000, help="按图 bootstrap 次数")
    ap.add_argument("--text_npz", default="", help="覆盖 ckpt args.text_npz 的文本嵌入 npz")
    ap.add_argument("--out", required=True, help="输出 JSON 路径")
    ap.add_argument("--dump_pred_dir", default="", help="可选：保存逐样本 pred/target 的 npy 目录")
    ap.add_argument("--no_param_hash", action="store_true", help="跳过参数指纹（大 ckpt 可加速）")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = ap.parse_args()

    if args.val_batch <= 0:
        ap.error("--val_batch 必须 > 0")
    if args.n_boot <= 0:
        ap.error("--n_boot 必须 > 0")
    if args.val_limit < 0:
        ap.error("--val_limit 必须 >= 0（0=全量）")

    t_start = time.time()
    if args.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(args.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        ap.error("--device cuda 但 torch.cuda.is_available()==False")

    data = prepare_data(args)
    val_global_idx = data["val_global_idx"]
    n_val = len(val_global_idx)

    # ---- 主 ckpt ----
    bundle = load_ckpt_and_model(args.ckpt, args, data, dev)
    info = bundle["info"]
    print(f"[eval_step01] ckpt={info['path']}\n"
          f"  arm={info['arm']} steps={info['steps_done']} params={info['param_count']/1e6:.2f}M "
          f"patch={info['patch']}({info['patch_reason']}) n_tokens={info['n_tokens']} "
          f"token_dim={info['token_dim']} pred={info['pred']} text_mask={info['text_mask']}", flush=True)
    print(f"[eval_step01] split={data['split_path']} val[{args.val_offset}:{args.val_offset + n_val}] "
          f"n={n_val} batch={args.val_batch} seed={args.val_seed} device={dev}", flush=True)
    _ckpt_vb = info["args_fingerprint"].get("val_batch")
    if _ckpt_vb and int(_ckpt_vb) != args.val_batch:
        print(f"NOTE: ckpt args.val_batch={_ckpt_vb} != --val_batch={args.val_batch}；"
              f"z0/t 随机序列不会与训练 eval_val_raw 逐位相同（对齐需同一 batch 形状）。", flush=True)

    dump_dir = ""
    if args.dump_pred_dir:
        dump_dir = os.path.join(_resolve(args.dump_pred_dir), _ckpt_tag(info["path"]))
    res = run_eval(bundle, data, args, dev, dump_dir=dump_dir)
    per_loss = res["per_loss"]
    loss_block = res["loss"]
    velocity_block = res["velocity_dim_std"]
    text_source_kind = res["text_source_kind"]
    boot = bootstrap_stats(per_loss, args.val_seed, args.n_boot)
    # 主模型评估完即释放显存/内存，避免 --compare 时两个 84M 模型同时驻留
    del bundle, res
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    out = {
        "schema_version": "step01_val_flow_v1",
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "ckpt": info,
        "data": {
            "latents": data["data_path"],
            "manifest": data["manifest_path"],
            "split_json": data["split_path"],
            "split_rule": data["split_rule"],
            "val_offset": args.val_offset,
            "val_limit": args.val_limit,
            "val_n": int(n_val),
            "val_global_index_first_last": [int(val_global_idx[0]), int(val_global_idx[-1])],
            "val_batch": args.val_batch,
            "val_seed": args.val_seed,
            "latent_shape": data["latent_shape"],
        },
        "text_source": {"kind": text_source_kind,
                        "text_npz": (_resolve(args.text_npz or str(info["ckpt_args"].get("text_npz", "")))
                                     if (args.text_npz or info["ckpt_args"].get("text_npz")) else None)},
        "loss": loss_block,
        "velocity_dim_std": velocity_block,
        "bootstrap": boot,
        "per_image": [
            {"val_pos": i, "global_index": int(val_global_idx[i]), "loss": float(per_loss[i])}
            for i in range(n_val)
        ],
        "device": str(dev),
        "torch_version": torch.__version__,
    }

    # ---- 可选：第二个 ckpt 的配对 Δ ----
    if args.compare:
        print(f"[eval_step01] compare: {_resolve(args.compare)}", flush=True)
        bundle_b = load_ckpt_and_model(args.compare, args, data, dev)
        info_b = bundle_b["info"]
        print(f"  arm={info_b['arm']} steps={info_b['steps_done']} params={info_b['param_count']/1e6:.2f}M "
              f"patch={info_b['patch']} pred={info_b['pred']} text_mask={info_b['text_mask']}", flush=True)
        if info_b["pred"] != info["pred"]:
            print(f"WARNING: --compare 的 pred={info_b['pred']} 与主 ckpt pred={info['pred']} 不同；"
                  f"Δ 的绝对尺度不可直接比较（仅作诊断）。", flush=True)
        if info_b["patch"] != info["patch"]:
            print(f"WARNING: --compare 的 patch={info_b['patch']} 与主 ckpt patch={info['patch']} 不同；"
                  f"比较的是同一批图像上的不同 tokenization。", flush=True)
        dump_dir_b = ""
        if args.dump_pred_dir:
            dump_dir_b = os.path.join(_resolve(args.dump_pred_dir), _ckpt_tag(info_b["path"]))
        res_b = run_eval(bundle_b, data, args, dev, dump_dir=dump_dir_b)
        per_loss_b = res_b["per_loss"]
        if len(per_loss_b) != n_val:
            raise SystemExit("ERROR: 两个 ckpt 的 val 图像数不同，无法做配对 Δ")
        delta = per_loss_b - per_loss  # 负值 = b 更好
        out["compare"] = {
            "ckpt": info_b,
            "loss": res_b["loss"],
            "delta": {
                "definition": "loss_b - loss_a（negative = ckpt_b lower/better）",
                "mean": float(delta.mean()),
                "median": float(np.median(delta)),
                "std": float(delta.std(ddof=0)),
                "min": float(delta.min()),
                "max": float(delta.max()),
            },
            "bootstrap": bootstrap_delta(delta, args.val_seed, args.n_boot),
            "per_image": [
                {"val_pos": i, "global_index": int(val_global_idx[i]),
                 "loss_a": float(per_loss[i]), "loss_b": float(per_loss_b[i]),
                 "delta": float(delta[i])}
                for i in range(n_val)
            ],
        }
        print(f"[eval_step01] compare meanΔ={float(delta.mean()):.6f} "
              f"CI95(meanΔ)=[{out['compare']['bootstrap']['ci95_mean_delta'][0]:.6f},"
              f"{out['compare']['bootstrap']['ci95_mean_delta'][1]:.6f}] "
              f"P(b better)={out['compare']['bootstrap']['prob_b_better']:.3f}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out["elapsed_sec"] = round(time.time() - t_start, 2)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[eval_step01] mean={out['loss']['mean']:.6f} median={out['loss']['median']:.6f} "
          f"std={out['loss']['std']:.6f} pooled={out['loss']['pooled']:.6f} "
          f"CI95(mean)=[{boot['ci95_mean'][0]:.6f},{boot['ci95_mean'][1]:.6f}]")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
