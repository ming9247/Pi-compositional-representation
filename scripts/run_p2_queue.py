"""P2 G1 生成器消融执行队列（docs/68）。

- 训练：GEN-0..GEN-4，各 1 seed × 22k（T-VAE tokenizer 固定）
- 评估：eval_multiobject_res.py，5 个生成种子，steps=60，cfg=3.0

用法:
  D:\\Pi\\.venv\\Scripts\\python.exe -u scripts\\run_p2_queue.py --stage train --arms gen0 gen1
  ... --stage eval --arms gen0 gen1
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

ROOT = r"D:\Pi"
PY = sys.executable
OUT = os.path.join(ROOT, "runs", "gen_improve")
TOK = os.path.join(ROOT, "runs", "controlled_bench", "tokenizers", "128", "tvae", "tvae_ae.pt")
LOGS = os.path.join(OUT, "logs")


def ensure(p):
    os.makedirs(p, exist_ok=True)


def run(cmd, log, tag):
    ensure(os.path.dirname(log))
    print(f"[run] {tag} -> {log}", flush=True)
    t0 = time.time()
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        f.write("CMD: " + subprocess.list2cmdline(cmd) + "\n\n")
        f.flush()
        p = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, text=True)
    dt = time.time() - t0
    print(f"[done] {tag} rc={p.returncode} {dt/60:.1f} min", flush=True)
    if p.returncode != 0:
        raise RuntimeError(f"{tag} failed rc={p.returncode}; {log}")


def train(arm, seed=0, steps=22000):
    out = os.path.join(OUT, f"{arm}_s{seed}")
    ensure(out)
    ckpt = os.path.join(out, "gen.pt")
    if os.path.exists(ckpt):
        print(f"[skip] {arm}_s{seed} exists")
        return
    cmd = [PY, "-u", "scripts/train_gen_improved.py", "--arm", arm, "--ae", TOK,
           "--steps", str(steps), "--batch", "64", "--lr", "2e-4", "--seed", str(seed),
           "--prefix", "mo2_128", "--out", out]
    run(cmd, os.path.join(LOGS, f"train_{arm}_s{seed}.log"), f"train {arm}_s{seed}")


def evaluate(arm, seed=0, gen_seeds=(0, 1, 2, 3, 4)):
    include = os.path.join(OUT, f"{arm}_s{seed}", "gen.pt")
    outdir = os.path.join(OUT, "evals", f"{arm}_s{seed}")
    ensure(outdir)
    cmd = [PY, "-u", "scripts/eval_multiobject_res.py", "--res", "128", "--prefix", "mo2_128",
           "--ckpt", include, "--ae", TOK, "--outdir", outdir,
           "--seeds"] + [str(s) for s in gen_seeds] + ["--steps", "60", "--cfg", "3.0",
                                                      "--bootstrap", "10000"]
    run(cmd, os.path.join(LOGS, f"eval_{arm}_s{seed}.log"), f"eval {arm}_s{seed}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["train", "eval"], required=True)
    ap.add_argument("--arms", nargs="+", default=["gen0", "gen1", "gen2", "gen3", "gen4"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=22000)
    args = ap.parse_args()
    ensure(LOGS)
    for arm in args.arms:
        if args.stage == "train":
            train(arm, args.seed, args.steps)
        else:
            evaluate(arm, args.seed)


if __name__ == "__main__":
    main()
