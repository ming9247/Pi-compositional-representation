"""docs/29 C1/C2 实验串行队列（单卡 4060；单进程跑满速，避免并发拖慢）。

阶段：
  screen     : C1/C2 各训 π tokenizer(6000) + π B0 seed0(22000) → eval（G1/G2 筛选）
  formal_c1  : C1 上正式对照：patch-AE(6000) + π seeds1,2 + B2-64 seeds0,1,2 → eval 6 臂
  formal_c2  : C2 上正式对照：同上

用法::
    & $py scripts\\_run_v4_queue.py --stage screen
    & $py scripts\\_run_v4_queue.py --stage formal_c2
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

PY = r"D:\Pi\.venv\Scripts\python.exe"
ROOT = r"D:\Pi"
LOG = os.path.join(ROOT, "runs", "_logs")
RESULTS = {}


def run(name, args):
    os.makedirs(LOG, exist_ok=True)
    log = os.path.join(LOG, name + ".log")
    t0 = time.time()
    print(f"[start] {name} :: {' '.join(args)}", flush=True)
    env = dict(os.environ); env["PYTHONUNBUFFERED"] = "1"
    with open(log, "w", encoding="utf-8") as lf:
        p = subprocess.Popen([PY] + args, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, env=env)
        rc = p.wait()
    dt = time.time() - t0
    RESULTS[name] = {"rc": rc, "min": round(dt / 60, 1), "log": log}
    print(f"[done ] {name} rc={rc} {dt/60:.1f}min", flush=True)
    if rc != 0:
        raise RuntimeError(f"{name} failed rc={rc}; see {log}")
    return rc


def tok(prefix):
    run(f"tok_{prefix}", ["scripts/train_tokenizer_v4.py", "--prefix", prefix,
                          "--out", os.path.join(ROOT, "runs", f"tokenizer_{prefix}"),
                          "--steps", "6000", "--batch", "32", "--lr", "8e-4",
                          "--obj_weight", "15"])


def gen_pi(task, prefix, seed):
    run(f"gen_{prefix}_pi_s{seed}", ["scripts/train_gen_v4.py", "--task", task, "--repr", "pi",
                                    "--prefix", prefix,
                                    "--tokenizer", os.path.join(ROOT, "runs", f"tokenizer_{prefix}", "tokenizer.pt"),
                                    "--out", os.path.join(ROOT, "runs", f"gen_{prefix}_pi_s{seed}"),
                                    "--seed", str(seed), "--steps", "22000", "--batch", "64",
                                    "--lr", "2e-4", "--text_drop", "0.1", "--omit_prob", "0.0"])


def train_patch_ae(prefix):
    run(f"patchae_{prefix}", ["scripts/train_patch_ae.py", "--prefix", prefix,
                              "--out", os.path.join(ROOT, "runs", f"tokenizer_patch_{prefix}"),
                              "--steps", "6000", "--batch", "64", "--lr", "1e-3"])


def gen_patch(task, prefix, seed):
    run(f"gen_{prefix}_b2_s{seed}", ["scripts/train_gen_v4.py", "--task", task, "--repr", "patch",
                                     "--prefix", prefix,
                                     "--ae", os.path.join(ROOT, "runs", f"tokenizer_patch_{prefix}", "patch_ae.pt"),
                                     "--out", os.path.join(ROOT, "runs", f"gen_{prefix}_b2_s{seed}"),
                                     "--seed", str(seed), "--steps", "22000", "--batch", "64",
                                     "--lr", "2e-4", "--text_drop", "0.1", "--omit_prob", "0.0"])


def ev(task, prefix, arms, outdir):
    run(f"eval_{prefix}_{os.path.basename(outdir)}",
        ["scripts/eval_v4.py", "--task", task, "--prefix", prefix,
         "--outdir", os.path.join(ROOT, "runs", "task2v4", outdir), "--arms"] + arms)


def stage_screen():
    tok("c1"); tok("c2")
    gen_pi("c1", "c1", 0); gen_pi("c2", "c2", 0)
    ev("c1", "c1", [os.path.join(ROOT, "runs", "gen_c1_pi_s0")], "eval_c1_screen")
    ev("c2", "c2", [os.path.join(ROOT, "runs", "gen_c2_pi_s0")], "eval_c2_screen")


def stage_formal(task):
    prefix = task
    if not os.path.exists(os.path.join(ROOT, "runs", f"tokenizer_{prefix}", "tokenizer.pt")):
        tok(prefix)
    if not os.path.exists(os.path.join(ROOT, "runs", f"gen_{prefix}_pi_s0", "gen.pt")):
        gen_pi(task, prefix, 0)
    train_patch_ae(prefix)
    for s in (1, 2):
        gen_pi(task, prefix, s)
    for s in (0, 1, 2):
        gen_patch(task, prefix, s)
    arms = ([os.path.join(ROOT, "runs", f"gen_{prefix}_pi_s{s}") for s in (0, 1, 2)] +
            [os.path.join(ROOT, "runs", f"gen_{prefix}_b2_s{s}") for s in (0, 1, 2)])
    ev(task, prefix, arms, f"eval_{prefix}_formal")


def stage_extend_c2():
    """把 C2 正式对照从 3 种子扩到 5 种子（补 π/B2 的 seed3,4），再统一评估 10 臂。"""
    prefix = "c2"; task = "c2"
    for s in (3, 4):
        gen_pi(task, prefix, s)
    for s in (3, 4):
        gen_patch(task, prefix, s)
    arms = ([os.path.join(ROOT, "runs", f"gen_{prefix}_pi_s{s}") for s in range(5)] +
            [os.path.join(ROOT, "runs", f"gen_{prefix}_b2_s{s}") for s in range(5)])
    ev(task, prefix, arms, "eval_c2_formal5")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["screen", "formal_c1", "formal_c2", "extend_c2"])
    args = ap.parse_args()
    t0 = time.time()
    try:
        if args.stage == "screen":
            stage_screen()
        elif args.stage == "extend_c2":
            stage_extend_c2()
        else:
            stage_formal("c1" if args.stage == "formal_c1" else "c2")
    finally:
        out = {"stage": args.stage, "elapsed_min": round((time.time() - t0) / 60, 1),
               "results": RESULTS}
        p = os.path.join(LOG, f"v4_{args.stage}_summary.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"[queue {args.stage}] finished in {(time.time()-t0)/60:.1f} min -> {p}", flush=True)


if __name__ == "__main__":
    main()
