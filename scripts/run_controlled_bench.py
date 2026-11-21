"""受控合成图像基准执行器：tokenizer / generator / eval 三个 stage。

设计对应 docs/63_受控合成图像基准_预注册_v1.md。
所有命令在 D:\Pi 下执行；每个 run 的 stdout/stderr 写入 runs/controlled_bench/logs/。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = r"D:\Pi"
OUT = os.path.join(ROOT, "runs", "controlled_bench")
PY = sys.executable

ARMS = ("pi_t", "patch", "tvae")
RES_BATCH = {
    # tokenizers: 8GB 4060 上的保守 batch（预注册允许内存 fallback）
    128: {"pi_t": 16, "patch": 32, "tvae": 32},
    256: {"pi_t": 8, "patch": 16, "tvae": 16},
}


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)


def log_path(res, stage, name):
    d = os.path.join(OUT, "logs", str(res))
    ensure_dir(d)
    return os.path.join(d, f"{stage}_{name}.log")


def run(cmd, res, stage, name):
    lp = log_path(res, stage, name)
    print(f"[run] {name} -> {lp}", flush=True)
    t0 = time.time()
    with open(lp, "w", encoding="utf-8", errors="replace") as f:
        f.write("CMD: " + " ".join(cmd) + "\n\n")
        f.flush()
        p = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, text=True)
    dt = time.time() - t0
    print(f"[done] {name} rc={p.returncode} {dt/60:.1f} min", flush=True)
    if p.returncode != 0:
        raise RuntimeError(f"{name} failed rc={p.returncode}; see {lp}")


def tokenizer_paths(res):
    base = os.path.join(OUT, "tokenizers", str(res))
    return {
        "pi_t": os.path.join(base, "pi_t", "tokenizer.pt"),
        "patch": os.path.join(base, "patch", "patch_ae.pt"),
        "tvae": os.path.join(base, "tvae", "tvae_ae.pt"),
    }


def train_tokenizers(res, arms=ARMS):
    b = RES_BATCH[res]
    paths = tokenizer_paths(res)
    for arm in arms:
        out = os.path.dirname(paths[arm])
        ensure_dir(out)
        if arm == "pi_t":
            cmd = [PY, "-u", "scripts/train_tokenizer_mo.py", "--res", str(res),
                   "--steps", "6000", "--batch", str(b["pi_t"]), "--lr", "8e-4",
                   "--k_max", "32", "--width", "192", "--coord_bands", "12", "--max_freq", "16",
                   "--mode", "full", "--obj_weight", "15",
                   "--prefix", f"mo2_{res}", "--out", out]
        elif arm == "patch":
            cmd = [PY, "-u", "scripts/train_patch_ae.py", "--res", str(res),
                   "--steps", "6000", "--batch", str(b["patch"]), "--lr", "1e-3",
                   "--latent_ch", "10", "--width", "64", "--grid_h", "8", "--grid_w", "8",
                   "--prefix", f"mo2_{res}", "--out", out]
        elif arm == "tvae":
            cmd = [PY, "-u", "scripts/train_ae_generic.py", "--kind", "tvae", "--res", str(res),
                   "--steps", "10000", "--batch", str(b["tvae"]), "--lr", "1e-3",
                   "--latent_ch", "10", "--width", "64", "--grid_h", "8", "--grid_w", "8",
                   "--beta", "1e-6", "--prefix", f"mo2_{res}", "--out", out]
        else:
            raise ValueError(arm)
        run(cmd, res, "tokenizer", f"{arm}_s0")


def gen_paths(res):
    base = os.path.join(OUT, "gens", str(res))
    return {arm: os.path.join(base, f"{arm}_s{seed}") for arm in ARMS for seed in range(5)}


def train_gens(res, arms=ARMS, seeds=(0, 1, 2, 3, 4)):
    tp = tokenizer_paths(res)
    for arm in arms:
        for seed in seeds:
            out = os.path.join(OUT, "gens", str(res), f"{arm}_s{seed}")
            ensure_dir(out)
            if arm == "pi_t":
                cmd = [PY, "-u", "scripts/train_gen_mo.py", "--steps", "22000", "--batch", "64",
                       "--lr", "2e-4", "--width", "256", "--depth", "8", "--heads", "4",
                       "--k_max", "32", "--tokenizer", tp["pi_t"], "--prefix", f"mo2_{res}",
                       "--seed", str(seed), "--out", out]
            else:
                cmd = [PY, "-u", "scripts/train_gen_ae.py", "--steps", "22000", "--batch", "64",
                       "--lr", "2e-4", "--width", "256", "--depth", "8", "--heads", "4",
                       "--ae", tp[arm], "--prefix", f"mo2_{res}", "--seed", str(seed), "--out", out]
            run(cmd, res, "gen", f"{arm}_s{seed}")


def eval_all(res, arms=ARMS, seeds=(0, 1, 2, 3, 4), gen_seeds=(0, 1, 2, 3, 4)):
    tp = tokenizer_paths(res)
    for arm in arms:
        for seed in seeds:
            out = os.path.join(OUT, "evals", str(res), f"{arm}_s{seed}")
            ensure_dir(out)
            cmd = [PY, "-u", "scripts/eval_multiobject_res.py", "--res", str(res),
                   "--prefix", f"mo2_{res}", "--ckpt", os.path.join(OUT, "gens", str(res), f"{arm}_s{seed}", "gen.pt"),
                   "--outdir", out, "--seeds"] + [str(s) for s in gen_seeds] + \
                  ["--steps", "60", "--cfg", "3.0", "--bootstrap", "10000"]
            if arm == "pi_t":
                cmd += ["--tokenizer", tp["pi_t"]]
            else:
                cmd += ["--ae", tp[arm]]
            run(cmd, res, "eval", f"{arm}_s{seed}")


def aggregate(res, arms=ARMS, seeds=(0, 1, 2, 3, 4)):
    import numpy as np
    summary = {"res": res, "protocol": "docs/63_受控合成图像基准_预注册_v1.md", "arms": {}}
    for arm in arms:
        vals_g1, vals_g2, per_seed = [], [], {}
        for seed in seeds:
            p = os.path.join(OUT, "evals", str(res), f"{arm}_s{seed}", "eval.json")
            if not os.path.exists(p):
                continue
            d = json.load(open(p, encoding="utf-8"))
            g1 = d["summary"]["G1_both"]; g2 = d["summary"]["G2_both"]
            vals_g1.append(g1); vals_g2.append(g2)
            per_seed[str(seed)] = {"G1": g1, "G2": g2, "calibrated": d["calibration"]["calibrated_ok"],
                                   "g2_decomp": d["g2_decomposition"]["counter_object"]}
        if vals_g2:
            summary["arms"][arm] = {
                "n_seeds": len(vals_g2),
                "G1_mean": float(np.mean(vals_g1)), "G1_min": float(np.min(vals_g1)), "G1_max": float(np.max(vals_g1)),
                "G2_mean": float(np.mean(vals_g2)), "G2_min": float(np.min(vals_g2)), "G2_max": float(np.max(vals_g2)),
                "per_seed": per_seed,
            }
    # simple verdict based on pre-registered thresholds
    a = summary["arms"]
    if all(k in a for k in ("pi_t", "patch", "tvae")):
        pi = a["pi_t"]
        base_ok = all(a[b]["G1_mean"] > 0.90 for b in ("pi_t", "patch", "tvae"))
        if not base_ok:
            verdict = "INVALID (G1<0.90 in at least one arm)"
        else:
            pmean = pi["G2_mean"]
            pass_ = pmean >= max(a["patch"]["G2_mean"], a["tvae"]["G2_mean"]) + 0.10 and \
                    pi["G2_min"] > max(a["patch"]["G2_max"], a["tvae"]["G2_max"])
            weak_ = pmean >= max(a["patch"]["G2_mean"], a["tvae"]["G2_mean"]) + 0.05
            verdict = "TRANSFER-PASS" if pass_ else ("TRANSFER-WEAK" if weak_ else "TRANSFER-FAIL")
        summary["verdict"] = verdict
    p = os.path.join(OUT, f"summary_{res}.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("summary ->", p)
    print(json.dumps(summary.get("arms", {}), ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tokenizers", "gens", "evals", "aggregate", "all"], required=True)
    ap.add_argument("--res", type=int, choices=[128, 256], required=True)
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    ensure_dir(os.path.join(OUT, "logs"))
    if args.stage in ("tokenizers", "all"):
        train_tokenizers(args.res, args.arms)
    if args.stage in ("gens", "all"):
        train_gens(args.res, args.arms, args.seeds)
    if args.stage in ("evals", "all"):
        eval_all(args.res, args.arms, args.seeds)
    if args.stage in ("aggregate", "all"):
        aggregate(args.res, args.arms, args.seeds)


if __name__ == "__main__":
    main()
