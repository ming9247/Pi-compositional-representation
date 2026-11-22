"""P1 形状/颜色因子化 tokenizer 执行队列（docs/66）。

顺序：
  T1: a3_sraw -> a3_snorm -> a3_smask（A3 hybrid，仅 shape 输入不同）
  T2: a1 -> a2（A0-10k 由外部先跑；A0/A4 复用 docs/63 ckpt；A3 取 T1 胜者）
  eval: 对每个 run 跑 scripts/eval_tokenizer_heldout.py

用法：
  D:\\Pi\\.venv\\Scripts\\python.exe -u scripts\\run_factorization_queue.py --stage t1
  ... --stage t2
  ... --stage evals
  ... --stage all
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = r"D:\Pi"
PY = sys.executable
OUT = os.path.join(ROOT, "runs", "factorization")
TOK = os.path.join(OUT, "tokenizers")
EVAL = os.path.join(OUT, "evals")
LOGS = os.path.join(OUT, "logs")


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)


# arm -> (kind, shape_input, extra args)
RUNS = {
    "a3_sraw": ("a3", "raw", []),
    "a3_snorm": ("a3", "norm", []),
    "a3_smask": ("a3", "mask", ["--mask_edge"]),
    "a1": ("a1", "n/a", []),
    "a2": ("a2", "n/a", []),
}


def run_cmd(cmd, log_path, note=""):
    ensure_dir(os.path.dirname(log_path))
    print(f"[run] {note or os.path.basename(log_path)} -> {log_path}", flush=True)
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8", errors="replace") as f:
        f.write("CMD: " + subprocess.list2cmdline(cmd) + "\n\n")
        f.flush()
        p = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, text=True)
    dt = time.time() - t0
    print(f"[done] rc={p.returncode} {dt/60:.1f} min", flush=True)
    if p.returncode != 0:
        raise RuntimeError(f"命令失败 rc={p.returncode}: {' '.join(cmd)}; log={log_path}")


def append_commands(lines):
    p = os.path.join(OUT, "commands.md")
    with open(p, "a", encoding="utf-8") as f:
        for line in lines:
            f.write("\n```\n" + line + "\n```\n")


def train_arm(arm, steps=10000, batch=16, force=False):
    kind, shape_input, extra = RUNS[arm]
    out = os.path.join(TOK, arm)
    ckpt = os.path.join(out, f"{kind}_ae.pt")
    if os.path.exists(ckpt) and not force:
        d = __import__("torch").load(ckpt, map_location="cpu", weights_only=False)
        if int(d.get("step", 0)) >= steps:
            print(f"[skip] {arm}: ckpt step={d.get('step')} >= {steps}")
            return
    ensure_dir(out)
    cmd = [PY, "-u", "scripts/train_tokenizer_factorized.py",
           "--kind", kind, "--res", "128", "--steps", str(steps), "--batch", str(batch),
           "--prefix", "mo2_128", "--out", out, "--seed", "0",
           "--coord_bands", "12", "--max_freq", "16"]
    if kind == "a3":
        cmd += ["--shape_input", shape_input] + extra
    log = os.path.join(LOGS, f"tokenizer_{arm}.log")
    append_commands([" ".join(cmd)])
    run_cmd(cmd, log, note=f"tokenizer {arm}")


def train_t1(force=False):
    for arm in ("a3_sraw", "a3_snorm", "a3_smask"):
        train_arm(arm, force=force)


def train_t2(force=False):
    for arm in ("a1", "a2"):
        train_arm(arm, force=force)


def eval_arm(arm, ckpt=None, out_name=None):
    kind = RUNS[arm][0] if arm in RUNS else None
    if ckpt is None:
        if arm == "a0_10k":
            ckpt = os.path.join(TOK, "a0_10k", "tokenizer.pt")
        else:
            ckpt = os.path.join(TOK, arm, f"{kind}_ae.pt")
    outdir = os.path.join(EVAL, out_name or arm)
    ensure_dir(outdir)
    cmd = [PY, "-u", "scripts/eval_tokenizer_heldout.py", "--ckpt", ckpt,
           "--res", "128", "--prefix", "mo2_128",
           "--heldout-prefix", "mo2_128_tokenheldout", "--outdir", outdir]
    log = os.path.join(LOGS, f"eval_{arm}.log")
    append_commands([" ".join(cmd)])
    run_cmd(cmd, log, note=f"eval {arm}")


def evals(arms=None):
    arms = arms or ["a0_10k", "a1", "a2", "a3_sraw", "a3_snorm", "a3_smask"]
    for arm in arms:
        eval_arm(arm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["t1", "t2", "evals", "all"], required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    ensure_dir(LOGS)
    if args.stage in ("t1", "all"):
        train_t1(args.force)
    if args.stage in ("t2", "all"):
        train_t2(args.force)
    if args.stage in ("evals", "all"):
        evals()


if __name__ == "__main__":
    main()
