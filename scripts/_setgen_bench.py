"""SetGen vs DiT 完整训练 step 基准（RTX 4060 Laptop）。

默认测 **完整 step**：`zero_grad -> forward -> backward -> grad_clip ->
optimizer.step() -> scheduler.step() -> EMA(默认每 10 步)`，包含 bf16 autocast；
warmup 5、计时 20、torch.cuda.synchronize。显存不足自动降 batch 并记录。
输出 `runs/setgen_prep/smoke/bench_local_v2.json`（旧 `bench_local.json` 保留）。

也可用 `--mode fwd_bwd` 复现旧版“仅 forward+backward”口径。

用法：
    D:\\Pi\\.venv\\Scripts\\python.exe D:\\Pi\\scripts\\_setgen_bench.py
    ... --mode fwd_bwd --out runs/setgen_prep/smoke/bench_local.json
    ... --include_nogeo        # 额外测 setgen_nogeo（S0）参考
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pi.models.arms_v2 import ArmConfig, build_arm, count_params  # noqa: E402
from pi.utils.common import EMA, set_seed  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(ROOT, "runs", "setgen_prep", "smoke", "bench_local_v2.json")


def make_cfg(width: int, depth: int, heads: int) -> ArmConfig:
    return ArmConfig(n_tokens=64, token_dim=64, text_dim=768, text_len=77,
                     width=width, depth=depth, heads=heads, dropout=0.0)


def _is_oom(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in msg


def _sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_one(arm: str, spec: dict, device: torch.device, warmup: int, iters: int,
            mode: str = "full", lr: float = 1e-4, weight_decay: float = 0.01,
            ema_decay: float = 0.999, ema_every: int = 10,
            grad_clip: float = 1.0) -> dict:
    """单个 (arm, config) 的计时；OOM 时自动 batch//2 重试。"""
    requested = int(spec["batch"])
    batch = requested
    oom_reduced = False

    def attempt(batch_size: int) -> dict:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        cfg = make_cfg(spec["width"], spec["depth"], spec["heads"])
        model = build_arm(arm, cfg).to(device)
        model.train()
        n_params = count_params(model)

        x = torch.randn(batch_size, 64, 64, device=device)
        t = torch.rand(batch_size, device=device) * 0.8 + 0.1
        text = torch.randn(batch_size, 77, 768, device=device) * 0.5
        target = torch.randn(batch_size, 64, 64, device=device)

        opt = None
        sched = None
        ema = None
        counter = 0
        if mode == "full":
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay,
                                    fused=(device.type == "cuda"))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(20000, iters + warmup))
            ema = EMA(model, decay=ema_decay)

        def step():
            nonlocal counter
            model.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                v = model(x, t, text)
                loss = F.mse_loss(v.float(), target)
            loss.backward()
            if mode == "full":
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()
                sched.step()
                counter += 1
                if ema_every > 0 and counter % ema_every == 0:
                    ema.update(model)

        for _ in range(warmup):
            step()
        _sync(device)

        times = []
        for _ in range(iters):
            if device.type == "cuda":
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                step()
                end.record()
                torch.cuda.synchronize(device)
                times.append(float(start.elapsed_time(end)))
            else:
                t0 = time.perf_counter()
                step()
                times.append((time.perf_counter() - t0) * 1000.0)

        peak_mb = (torch.cuda.max_memory_allocated(device) / 1e6
                   if device.type == "cuda" else 0.0)
        times_np = np.asarray(times, dtype=np.float64)
        median_ms = float(np.median(times_np))
        result = {
            "arm": arm, "status": "ok", "mode": mode,
            "config": spec["name"], "width": spec["width"], "depth": spec["depth"],
            "heads": spec["heads"], "batch_requested": requested, "batch_actual": batch_size,
            "oom_reduced": oom_reduced,
            "params": n_params, "params_M": n_params / 1e6,
            "median_ms_it": median_ms,
            "mean_ms_it": float(times_np.mean()),
            "p10_ms_it": float(np.percentile(times_np, 10)),
            "p90_ms_it": float(np.percentile(times_np, 90)),
            "min_ms_it": float(times_np.min()),
            "peak_mem_mb": float(peak_mb),
            "warmup": warmup, "iters": iters,
            "est_20k_hours_4060_same_batch": median_ms * 20000 / 1000.0 / 3600.0,
            "est_20k_hours_4090_x4_same_batch_NONFORMULA": (
                median_ms * 20000 / 1000.0 / 3600.0 / 4.0),
            "est_20k_hours_4090_x5_same_batch_NONFORMULA": (
                median_ms * 20000 / 1000.0 / 3600.0 / 5.0),
        }
        if mode == "full":
            result.update({
                "lr": lr, "weight_decay": weight_decay, "grad_clip": grad_clip,
                "ema_decay": ema_decay, "ema_every": ema_every,
            })
        del model, x, t, text, target, opt, sched, ema
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return result

    while True:
        try:
            return attempt(batch)
        except BaseException as exc:
            if not _is_oom(exc):
                raise
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if batch <= 1:
                return {
                    "arm": arm, "status": "OOM_FAIL", "mode": mode, "config": spec["name"],
                    "width": spec["width"], "depth": spec["depth"], "heads": spec["heads"],
                    "batch_requested": requested, "batch_actual": 0,
                    "oom_reduced": True, "error": str(exc)[:500],
                }
            oom_reduced = True
            batch = max(1, batch // 2)
            print(f"  [OOM] {arm} {spec['name']} batch {requested} → retry batch {batch}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--mode", choices=["full", "fwd_bwd"], default="full",
                    help="full=forward+backward+optimizer.step+EMA（默认）；fwd_bwd=旧口径")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--include_nogeo", action="store_true",
                    help="额外测 setgen_nogeo（S0 消融）参考")
    ap.add_argument("--skip_560_b16", action="store_true",
                    help="跳过 w560/d12 batch16（只保留 batch8）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--ema_every", type=int, default=10)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    args = ap.parse_args()

    set_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
    print(f"device={dev} gpu={torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'} "
          f"torch={torch.__version__} mode={args.mode} warmup={args.warmup} iters={args.iters}", flush=True)

    configs = [
        {"name": "w384_d8_b8", "width": 384, "depth": 8, "heads": 6, "batch": 8},
        {"name": "w384_d8_b16", "width": 384, "depth": 8, "heads": 6, "batch": 16},
        {"name": "w560_d12_b8", "width": 560, "depth": 12, "heads": 8, "batch": 8},
    ]
    if not args.skip_560_b16:
        configs.append({"name": "w560_d12_b16", "width": 560, "depth": 12, "heads": 8, "batch": 16})

    arms = ["dit", "setgen"] + (["setgen_nogeo"] if args.include_nogeo else [])
    runs = []
    for spec in configs:
        for arm in arms:
            print(f"\n--- {spec['name']} | {arm} | {args.mode} ---", flush=True)
            r = run_one(arm, spec, dev, args.warmup, args.iters, mode=args.mode,
                        lr=args.lr, weight_decay=args.weight_decay,
                        ema_decay=args.ema_decay, ema_every=args.ema_every,
                        grad_clip=args.grad_clip)
            runs.append(r)
            if r["status"] == "ok":
                print(f"  median {r['median_ms_it']:.1f} ms/it  mean {r['mean_ms_it']:.1f}  "
                      f"peak {r['peak_mem_mb']:.0f} MB  batch {r['batch_actual']}  "
                      f"params {r['params_M']:.2f}M", flush=True)
            else:
                print(f"  {r['status']}: {r.get('error','')}", flush=True)
            _save(args.out, runs, dev, args)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)

    summary = []
    for spec in configs:
        by_arm = {r["arm"]: r for r in runs if r["config"] == spec["name"] and r["status"] == "ok"}
        if "dit" in by_arm and "setgen" in by_arm:
            summary.append({
                "config": spec["name"],
                "dit_median_ms_it": by_arm["dit"]["median_ms_it"],
                "setgen_median_ms_it": by_arm["setgen"]["median_ms_it"],
                "setgen_over_dit": by_arm["setgen"]["median_ms_it"] / by_arm["dit"]["median_ms_it"],
            })
    payload = _save(args.out, runs, dev, args, summary=summary)
    print("\n================ bench summary ================")
    for s in summary:
        print(f"  {s['config']}: dit {s['dit_median_ms_it']:.1f} ms/it  "
              f"setgen {s['setgen_median_ms_it']:.1f} ms/it  "
              f"ratio {s['setgen_over_dit']:.2f}×")
    print(f"\nsaved {args.out}")
    ok = all(r["status"] == "ok" for r in runs)
    print("RESULT:", "OK" if ok else "SOME FAILED")
    return 0 if ok else 1


def _save(path, runs, dev, args, summary=None):
    if args.mode == "full":
        step_def = ("zero_grad + forward + backward + grad_clip + optimizer.step + "
                    "scheduler.step + EMA(update every %d)" % args.ema_every)
        note = ("完整训练 step；bf16 autocast；不含数据加载；warmup %d / iters %d；"
                "4090 数值为 4–5× 外推假设（NONFORMULA，非实测）" % (args.warmup, args.iters))
    else:
        step_def = "forward + backward only（旧口径，不含 optimizer/EMA）"
        note = "fwd+bwd only；bf16 autocast；warmup %d / iters %d" % (args.warmup, args.iters)
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "device": str(dev),
        "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
        "torch": torch.__version__,
        "mode": args.mode,
        "step_definition": step_def,
        "warmup": args.warmup,
        "iters": args.iters,
        "training_hyperparams": {
            "lr": args.lr, "weight_decay": args.weight_decay,
            "ema_decay": args.ema_decay, "ema_every": args.ema_every,
            "grad_clip": args.grad_clip,
        } if args.mode == "full" else {},
        "note": note,
        "runs": runs,
        "summary": summary or [],
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)
    return payload


if __name__ == "__main__":
    sys.exit(main())
