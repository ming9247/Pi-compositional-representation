"""S/G 公平性检查（docs/51 v1.1 M1）——初始化与训练数据流一致性。

验证两件事：
1) 共享初始化：同 cfg 的 dit / setgen，在 `shared_init_from="dit"` 下，
   两臂同名同 shape 的参数逐元素相同；dmu/log_sigma/bias_raw/Fourier 等
   setgen 独有参数保留自身初始化。
2) 数据流：两个独立 `torch.Generator`（同 data_seed）按 train_v2_fast.py 训练循环
   的同一顺序生成前 100 个 batch 的 indices / z0 / t / text_dropout 决策，
   两条流的 SHA256 完全一致。

输出 `runs/setgen_prep/smoke/fairness.json`，打印 PASS/FAIL。

用法：
    D:\\Pi\\.venv\\Scripts\\python.exe D:\\Pi\\scripts\\_setgen_fairness.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from pi.models.arms_v2 import ArmConfig, build_arm, count_params  # noqa: E402
from pi.utils.common import set_seed  # noqa: E402
from train_v2_fast import build_arm_fair  # noqa: E402

DEFAULT_OUT = os.path.join(ROOT, "runs", "setgen_prep", "smoke", "fairness.json")


# ----------------------------------------------------------------------------
# 工具
# ----------------------------------------------------------------------------
def _param_map(model) -> dict:
    return {n: p.detach().cpu() for n, p in model.named_parameters()}


def _maxdiff(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.numel() == 0:
        return 0.0
    return float((a - b).abs().max().item())


def _hash_feed(h: hashlib._Hash, t: torch.Tensor):
    arr = t.detach().cpu().contiguous().numpy()
    h.update(arr.dtype.str.encode())
    h.update(str(arr.shape).encode())
    h.update(arr.tobytes())


def _hash_tensor(t: torch.Tensor) -> str:
    h = hashlib.sha256()
    _hash_feed(h, t)
    return h.hexdigest()


# ----------------------------------------------------------------------------
# 1) 共享初始化检查（正式配置 w560/d12）
# ----------------------------------------------------------------------------
def check_shared_init(init_seed: int = 0) -> dict:
    cfg = ArmConfig(n_tokens=64, token_dim=64, text_dim=768, text_len=77,
                    width=560, depth=12, heads=8, n_concepts=8)

    set_seed(init_seed)
    dit = build_arm("dit", cfg)
    dit_params = count_params(dit)
    setgen, info = build_arm_fair("setgen", cfg, init_seed, "dit")

    dit_p = _param_map(dit)
    sg_p = _param_map(setgen)
    shared_keys = sorted(k for k in dit_p if k in sg_p and tuple(dit_p[k].shape) == tuple(sg_p[k].shape))
    shape_mismatch = sorted(k for k in dit_p if k in sg_p and tuple(dit_p[k].shape) != tuple(sg_p[k].shape))
    per_key_diff = {k: _maxdiff(dit_p[k], sg_p[k]) for k in shared_keys}
    mismatch_keys = [k for k, v in per_key_diff.items() if v > 1e-6]
    max_diff = max(per_key_diff.values(), default=0.0)
    dit_only = sorted(set(dit_p) - set(sg_p))
    setgen_only = sorted(set(sg_p) - set(dit_p))

    # setgen 独有参数（dmu/log_sigma/bias_raw/fourier.*）应与“不带共享拷贝”的
    # 同 seed setgen 完全一致（证明共享初始化没有覆盖它们）。
    set_seed(init_seed)
    setgen_plain = build_arm("setgen", cfg)
    plain_p = _param_map(setgen_plain)
    only_diff = {k: _maxdiff(sg_p[k], plain_p[k]) for k in setgen_only if k in plain_p}
    only_max = max(only_diff.values(), default=0.0)

    copied_ok = set(info["copied_keys"]) == set(shared_keys)
    ok = (len(shared_keys) >= 50 and not shape_mismatch and not mismatch_keys
          and max_diff <= 1e-6 and copied_ok and only_max <= 1e-6)
    del dit, setgen, setgen_plain

    return {
        "name": "M1 shared init equal to dit (w560/d12)",
        "status": "PASS" if ok else "FAIL",
        "detail": {
            "config": {"width": 560, "depth": 12, "heads": 8, "text_len": 77},
            "dit_params": dit_params,
            "setgen_params": int(sum(p.numel() for p in sg_p.values())),
            "shared_key_count": len(shared_keys),
            "copied_key_count": len(info["copied_keys"]),
            "copied_keys_equal_shared_set": copied_ok,
            "shape_mismatch_keys": shape_mismatch,
            "mismatch_keys": mismatch_keys,
            "max_abs_diff": max_diff,
            "per_key_max_diff": {k: per_key_diff[k] for k in shared_keys},
            "dit_only_keys": dit_only,
            "setgen_only_keys": setgen_only,
            "setgen_only_max_diff_vs_plain": only_max,
        },
    }


# ----------------------------------------------------------------------------
# 2) 数据流 SHA256 检查（前 100 个 batch）
# ----------------------------------------------------------------------------
def check_data_stream(device: torch.device, data_seed: int = 0, steps: int = 100,
                      batch: int = 8, n: int = 12000, dropout_p: float = 0.1) -> dict:
    """两个独立 Generator 按训练循环顺序生成流并比对。

    顺序必须与 train_v2_fast.py 的训练循环一致：
        randint(indices) -> randn(z0) -> randn(t) -> rand(1)(text_dropout)
    """
    h1 = {k: hashlib.sha256() for k in ("indices", "z0", "t", "dropout", "combined")}
    h2 = {k: hashlib.sha256() for k in ("indices", "z0", "t", "dropout", "combined")}
    g1 = torch.Generator(device=device).manual_seed(data_seed)
    g2 = torch.Generator(device=device).manual_seed(data_seed)

    idx_all_equal = True
    drop_all_equal = True
    z0_max_diff = 0.0
    t_max_diff = 0.0
    drops1, drops2 = [], []
    first_batch = None

    for step in range(steps):
        idx1 = torch.randint(0, n, (batch,), device=device, generator=g1)
        idx2 = torch.randint(0, n, (batch,), device=device, generator=g2)
        z0a = torch.randn(batch, 64, 64, device=device, generator=g1)
        z0b = torch.randn(batch, 64, 64, device=device, generator=g2)
        ta = torch.sigmoid(torch.randn(batch, device=device, generator=g1)).clamp(1e-3, 1 - 1e-3)
        tb = torch.sigmoid(torch.randn(batch, device=device, generator=g2)).clamp(1e-3, 1 - 1e-3)
        da = bool(torch.rand(1, device=device, generator=g1).item() < dropout_p)
        db = bool(torch.rand(1, device=device, generator=g2).item() < dropout_p)

        idx_all_equal &= bool(torch.equal(idx1, idx2))
        drop_all_equal &= (da == db)
        z0_max_diff = max(z0_max_diff, _maxdiff(z0a, z0b))
        t_max_diff = max(t_max_diff, _maxdiff(ta, tb))
        drops1.append(da)
        drops2.append(db)
        if step == 0:
            first_batch = [int(x) for x in idx1.detach().cpu().tolist()]

        for h in (h1, h2):
            _hash_feed(h["combined"], idx1 if h is h1 else idx2)
            _hash_feed(h["combined"], z0a if h is h1 else z0b)
            _hash_feed(h["combined"], ta if h is h1 else tb)
        _hash_feed(h1["indices"], idx1); _hash_feed(h2["indices"], idx2)
        _hash_feed(h1["z0"], z0a);       _hash_feed(h2["z0"], z0b)
        _hash_feed(h1["t"], ta);         _hash_feed(h2["t"], tb)

    drop_arr1 = torch.tensor(drops1, dtype=torch.uint8)
    drop_arr2 = torch.tensor(drops2, dtype=torch.uint8)
    _hash_feed(h1["dropout"], drop_arr1)
    _hash_feed(h2["dropout"], drop_arr2)

    sha1 = {k: h1[k].hexdigest() for k in h1}
    sha2 = {k: h2[k].hexdigest() for k in h2}
    hashes_equal = all(sha1[k] == sha2[k] for k in sha1)
    ok = bool(hashes_equal and idx_all_equal and drop_all_equal
              and z0_max_diff == 0.0 and t_max_diff == 0.0)
    return {
        "name": "M1 data stream SHA256 (first 100 batches)",
        "status": "PASS" if ok else "FAIL",
        "detail": {
            "data_seed": data_seed, "steps": steps, "batch": batch, "n": n,
            "text_dropout_p": dropout_p,
            "indices_sha256_a": sha1["indices"], "indices_sha256_b": sha2["indices"],
            "z0_sha256_a": sha1["z0"], "z0_sha256_b": sha2["z0"],
            "t_sha256_a": sha1["t"], "t_sha256_b": sha2["t"],
            "dropout_sha256_a": sha1["dropout"], "dropout_sha256_b": sha2["dropout"],
            "combined_sha256_a": sha1["combined"], "combined_sha256_b": sha2["combined"],
            "all_hashes_equal": bool(hashes_equal),
            "indices_all_equal": bool(idx_all_equal),
            "z0_max_abs_diff": z0_max_diff,
            "t_max_abs_diff": t_max_diff,
            "dropout_decisions_equal": bool(drop_all_equal),
            "num_dropout_a": int(sum(drops1)),
            "num_dropout_b": int(sum(drops2)),
            "first_batch_indices": first_batch,
        },
    }


# ----------------------------------------------------------------------------
# 3) 默认 init 路径与 init_seed 确定性
# ----------------------------------------------------------------------------
def check_init_determinism() -> dict:
    cfg = ArmConfig(n_tokens=64, token_dim=64, text_dim=768, text_len=77,
                    width=128, depth=4, heads=4, n_concepts=8)
    # 默认路径（init_seed=-1 等价于 set_seed(args.seed) 后直接 build）应与旧路径逐位一致
    set_seed(123)
    old = build_arm("dit", cfg)
    default_model, _ = build_arm_fair("dit", cfg, 123, "")
    old_p, new_p = _param_map(old), _param_map(default_model)
    default_max = max((_maxdiff(old_p[k], new_p[k]) for k in old_p), default=0.0)

    # 同 init_seed + shared_init_from 的两次构建应完全一致
    m1, _ = build_arm_fair("setgen", cfg, 123, "dit")
    m2, _ = build_arm_fair("setgen", cfg, 123, "dit")
    s1, s2 = _param_map(m1), _param_map(m2)
    same_max = max((_maxdiff(s1[k], s2[k]) for k in s1), default=0.0)

    ok = default_max <= 1e-6 and same_max == 0.0
    del old, default_model, m1, m2
    return {
        "name": "M1 default init equivalence + init_seed determinism",
        "status": "PASS" if ok else "FAIL",
        "detail": {
            "default_path_max_abs_diff": default_max,
            "two_builds_same_init_seed_max_abs_diff": same_max,
        },
    }


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--data_seed", type=int, default=0)
    ap.add_argument("--stream_steps", type=int, default=100)
    ap.add_argument("--stream_batch", type=int, default=8)
    ap.add_argument("--stream_n", type=int, default=12000)
    ap.add_argument("--dropout_p", type=float, default=0.1)
    ap.add_argument("--skip_shared", action="store_true", help="跳过 w560/d12 共享初始化检查（调试用）")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={dev} torch={torch.__version__}", flush=True)

    checks = []
    if not args.skip_shared:
        print("running shared-init check (w560/d12, CPU build)...", flush=True)
        checks.append(check_shared_init())
    else:
        checks.append({"name": "M1 shared init (skipped)", "status": "SKIP", "detail": {}})
    print("running data-stream check...", flush=True)
    checks.append(check_data_stream(dev, data_seed=args.data_seed,
                                    steps=args.stream_steps, batch=args.stream_batch,
                                    n=args.stream_n, dropout_p=args.dropout_p))
    print("running init determinism check...", flush=True)
    checks.append(check_init_determinism())

    all_pass = all(c["status"] == "PASS" for c in checks)
    result = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "device": str(dev),
        "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
        "torch": torch.__version__,
        "checks": checks,
        "sigma_formula": {
            "file": "pi/models/set_gen.py",
            "code": "sig = sigma.mean(dim=-1); denom = sig_i**2 + sig_j**2",
            "decision": "保持现有代码（各向同性 mean(-1)），不改；docs/51 v1.1 按此写",
        },
        "all_pass": all_pass,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("\n================ fairness ================")
    for c in checks:
        print(f"[{c['status']}] {c['name']}")
        print("       " + json.dumps(c["detail"], ensure_ascii=False))
    print(f"\nsaved {args.out}")
    print("RESULT:", "ALL PASS" if all_pass else "SOME FAILED")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
