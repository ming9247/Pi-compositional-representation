"""C1 独立 val-flow-loss 评测（docs/51 M3 / §5.1）。

在指定 val slice 上独立计算任意 ckpt 的 flow-matching loss，不依赖训练进程内部
``train_v2_fast.eval_val_raw``。噪声 z0 与时间步 t 的生成方式与训练脚本
``train_v2_fast.py:334-358`` **完全一致**（同一个 ``torch.Generator(device=dev)``
按 batch 顺序依次 ``randn``/``rand``），但使用本脚本自己的独立 Generator，
因此结果可复现、可与训练曲线对齐，也便于对两个臂用同一命令重算。

典型用法（C1 正式口径：val[256:768]，512 张，batch 32，seed 20240101）::

    D:\\Pi\\.venv\\Scripts\\python.exe scripts\\eval_val_flow.py ^
        --ckpt runs\\setgen_prep\\pilot\\dit_pilot\\model.pt --arm dit ^
        --data runs\\real\\qwen15k\\latents.npy ^
        --manifest runs\\real\\qwen15k\\manifest.json ^
        --split_json runs\\real\\qwen15k\\split_v2.json ^
        --val_offset 256 --val_limit 512 --val_batch 32 --val_seed 20240101 ^
        --out runs\\setgen_prep\\smoke\\eval_val_flow_smoke.json

输出 JSON 含：逐图 loss（含 global_index/val_pos）、mean/median/std/pooled、
按图 paired bootstrap 95% CI（bootstrap 随机数种子固定，两臂使用同一
val slice/seed 时重采样索引完全相同，可据此做两臂逐图配对 Δ 的 CI）。
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as _dt
import json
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
# helpers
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
# main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(
        description="C1 独立 val-flow-loss 评测：固定 z0/t Generator，逐图 loss + paired bootstrap CI",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="模型 ckpt（model.pt / model_best.pt，含 model/cfg/args）")
    ap.add_argument("--arm", default="", choices=["", "dit", "mmdit", "pi", "pi_v2a", "pi_v2b",
                                                  "setgen", "setgen_nogeo"],
                    help="模型臂；留空则用 ckpt args.arm")
    ap.add_argument("--data", default=r"runs\real\qwen15k\latents.npy", help="冻结 VAE latents.npy")
    ap.add_argument("--manifest", default="", help="数据 manifest.json（默认取 --data 同目录）")
    ap.add_argument("--split_json", default=r"runs\real\qwen15k\split_v2.json", help="train/val/test 划分")
    ap.add_argument("--val_offset", type=int, default=256, help="val 列表内起始偏移（C1 正式=256）")
    ap.add_argument("--val_limit", type=int, default=512, help="val slice 图像数（C1 正式=512）")
    ap.add_argument("--val_batch", type=int, default=32, help="评测 batch（必须与训练 eval 一致才能复现随机序列）")
    ap.add_argument("--val_seed", type=int, default=20240101, help="z0/t Generator 种子（训练 eval_val_raw 同款）")
    ap.add_argument("--n_boot", type=int, default=1000, help="按图 bootstrap 次数")
    ap.add_argument("--text_npz", default="", help="覆盖 ckpt args.text_npz 的文本嵌入 npz")
    ap.add_argument("--out", required=True, help="输出 JSON 路径")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = ap.parse_args()

    if args.val_offset < 0:
        ap.error("--val_offset 必须 >= 0")
    if args.val_limit <= 0:
        ap.error("--val_limit 必须 > 0")
    if args.val_batch <= 0:
        ap.error("--val_batch 必须 > 0")
    if args.n_boot <= 0:
        ap.error("--n_boot 必须 > 0")

    t_start = time.time()
    if args.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(args.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        ap.error("--device cuda 但 torch.cuda.is_available()==False")

    ckpt_path = _resolve(args.ckpt)
    if not os.path.exists(ckpt_path):
        ap.error(f"--ckpt 不存在: {ckpt_path}")
    data_path = _resolve(args.data)
    if not os.path.exists(data_path):
        ap.error(f"--data 不存在: {data_path}")
    manifest_path = _resolve(args.manifest) if args.manifest else os.path.join(os.path.dirname(data_path), "manifest.json")
    split_path = _resolve(args.split_json)
    if not os.path.exists(manifest_path):
        ap.error(f"--manifest 不存在: {manifest_path}")
    if not os.path.exists(split_path):
        ap.error(f"--split_json 不存在: {split_path}")

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for key in ("model", "cfg"):
        if key not in ck:
            ap.error(f"ckpt 缺少 '{key}' 字段: {ckpt_path}")
    ckpt_args = ck.get("args", {}) or {}
    arm = args.arm or ckpt_args.get("arm", "")
    if not arm:
        ap.error("无法确定 arm：ckpt args 无 arm，请显式 --arm")
    if args.arm and ckpt_args.get("arm") and args.arm != ckpt_args["arm"]:
        print(f"WARNING: --arm={args.arm} 与 ckpt args.arm={ckpt_args['arm']} 不一致，以 --arm 为准", flush=True)
    cfg = _make_config(ck["cfg"])

    model = build_arm(arm, cfg).to(dev).eval()
    try:
        model.load_state_dict(ck["model"], strict=True)
    except RuntimeError as e:
        raise SystemExit(f"ERROR: ckpt state_dict 与 arm={arm} 结构不匹配:\n{e}")

    # --- val slice ---
    sp = json.load(open(split_path, encoding="utf-8"))
    val_all = list(sp["val"])
    if args.val_offset + args.val_limit > len(val_all):
        ap.error(f"--val_offset({args.val_offset}) + --val_limit({args.val_limit}) 超过 val 长度 {len(val_all)}")
    val_global_idx = np.asarray(val_all[args.val_offset:args.val_offset + args.val_limit], dtype=np.int64)
    n_val = len(val_global_idx)

    man = json.load(open(manifest_path, encoding="utf-8"))
    zmm = np.load(data_path, mmap_mode="r")
    if zmm.ndim != 4:
        ap.error(f"--data 形状异常: {zmm.shape}（期望 (N,C,H,W)）")
    if val_global_idx.max() >= zmm.shape[0]:
        ap.error(f"split 索引越界: max={int(val_global_idx.max())} >= N={zmm.shape[0]}")
    if "latent_channel_mean" not in man or "latent_channel_std" not in man:
        ap.error("manifest 缺少 latent_channel_mean/latent_channel_std")
    cmean = torch.tensor(man["latent_channel_mean"]).view(1, 4, 1, 1)
    cstd = torch.tensor(man["latent_channel_std"]).view(1, 4, 1, 1)
    L = torch.from_numpy(np.array(zmm[val_global_idx])).float()
    Tok = patchify((L - cmean) / cstd).to(dev)
    del L, zmm

    text_src = build_text_source(ckpt_args, cfg, val_global_idx, dev, args.text_npz)

    print(f"[eval_val_flow] ckpt={ckpt_path}\n  arm={arm} steps={ck.get('steps_done')} "
          f"params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M "
          f"val[{args.val_offset}:{args.val_offset + args.val_limit}] n={n_val} "
          f"batch={args.val_batch} seed={args.val_seed} device={dev}", flush=True)

    # --- 与 train_v2_fast.eval_val_raw 完全一致的固定 z0/t 序列 ---
    per_loss = np.zeros(n_val, dtype=np.float64)
    pooled_sum = 0.0
    v_sum = None
    v_sq_sum = None
    v_count = 0
    was_training = model.training
    model.eval()
    with torch.no_grad():
        g = torch.Generator(device=dev).manual_seed(args.val_seed)
        for s in range(0, n_val, args.val_batch):
            zb1 = Tok[s:s + args.val_batch]
            m = zb1.shape[0]
            z0 = torch.randn(zb1.shape, device=dev, generator=g)
            t = torch.rand(m, device=dev, generator=g).clamp(1e-3, 1 - 1e-3)
            tt = t[:, None, None]
            zt = (1 - tt) * z0 + tt * zb1
            target = zb1 - z0
            txt, txt_mask = text_src.get(s, s + m)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                v = model(zt, t, txt, text_mask=txt_mask)
            losses = F.mse_loss(v.float(), target, reduction="none").mean(dim=(1, 2))
            per_loss[s:s + m] = losses.double().cpu().numpy()
            pooled_sum += float(losses.double().sum())
            # 坍塌判据（docs/51 §0.3 C1）：固定 val batch 上速度场每维 std 的 5% 分位。
            vf = v.float().reshape(-1, v.shape[-1])
            vs = vf.sum(dim=0).double()
            vq = (vf * vf).sum(dim=0).double()
            if v_sum is None:
                v_sum, v_sq_sum = vs, vq
            else:
                v_sum += vs
                v_sq_sum += vq
            v_count += int(vf.shape[0])
    if was_training:
        model.train()

    v_mean = v_sum / max(v_count, 1)
    v_var = (v_sq_sum / max(v_count, 1) - v_mean * v_mean).clamp_min(0.0)
    v_std = torch.sqrt(v_var).cpu().numpy()
    v_p05 = float(np.percentile(v_std, 5))

    pooled = pooled_sum / max(n_val, 1)
    mean = float(per_loss.mean())
    median = float(np.median(per_loss))
    std = float(per_loss.std(ddof=0))
    q25, q75 = (float(x) for x in np.percentile(per_loss, [25, 75]))
    if abs(mean - pooled) > 1e-9:
        print(f"WARNING: mean({mean:.9f}) != pooled({pooled:.9f})", flush=True)

    # paired bootstrap：同一 seed 的 resample 索引对两臂完全相同（只要 n/seed 相同）
    rng = np.random.default_rng(args.val_seed)
    boot_idx = rng.integers(0, n_val, size=(args.n_boot, n_val))
    boot_means = per_loss[boot_idx].mean(axis=1)
    boot_medians = np.median(per_loss[boot_idx], axis=1)
    ci_mean = [float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))]
    ci_median = [float(np.percentile(boot_medians, 2.5)), float(np.percentile(boot_medians, 97.5))]

    out = {
        "schema_version": "c1_val_flow_v1",
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "ckpt": ckpt_path,
        "arm": arm,
        "steps_done": ck.get("steps_done"),
        "weight_kind": ("EMA" if os.path.basename(ckpt_path).startswith("model_best") else "ckpt_payload"),
        "data": {
            "latents": data_path,
            "manifest": manifest_path,
            "split_json": split_path,
            "val_offset": args.val_offset,
            "val_limit": args.val_limit,
            "val_n": n_val,
            "val_global_index_first_last": [int(val_global_idx[0]), int(val_global_idx[-1])],
            "val_batch": args.val_batch,
            "val_seed": args.val_seed,
        },
        "text_source": {"kind": text_src.kind,
                        "text_npz": (_resolve(args.text_npz or str(ckpt_args.get("text_npz", "")))
                                     if (args.text_npz or ckpt_args.get("text_npz")) else None)},
        "loss": {
            "mean": mean,
            "median": median,
            "std": std,
            "pooled": float(pooled),
            "min": float(per_loss.min()),
            "max": float(per_loss.max()),
            "q25": q25,
            "q75": q75,
            "n": n_val,
        },
        "velocity_dim_std": {
            "p05": v_p05,
            "min": float(v_std.min()),
            "max": float(v_std.max()),
            "dims": int(v_std.size),
            "collapse_v_p05_le_1e-4": bool(v_p05 <= 1e-4),
        },
        "bootstrap": {
            "n_boot": args.n_boot,
            "seed": args.val_seed,
            "unit": "image",
            "paired_note": ("按图有放回重采样；重采样索引只由 val_seed 与 n 决定，"
                            "两臂对同一 val slice 使用同一命令时索引矩阵完全相同，可直接做 paired Δ CI。"),
            "ci95_mean": ci_mean,
            "ci95_median": ci_median,
        },
        "per_image": [
            {"val_pos": i, "global_index": int(val_global_idx[i]), "loss": float(per_loss[i])}
            for i in range(n_val)
        ],
        "device": str(dev),
        "torch_version": torch.__version__,
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[eval_val_flow] mean={mean:.6f} median={median:.6f} std={std:.6f} pooled={pooled:.6f} "
          f"CI95(mean)=[{ci_mean[0]:.6f},{ci_mean[1]:.6f}]")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
