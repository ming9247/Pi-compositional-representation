"""GPU 任务调度器：多"lane"并发（信号量封顶 MAXW 个进程），用于 D:\Pi 的序列训练/评估。

用法：
  python scripts/_gpu_scheduler.py --plan ae        # 训练 3 个 AE（wide32/tvae/t1d）
  python scripts/_gpu_scheduler.py --plan gens      # 4 条 lane 并发跑各臂生成器
  python scripts/_gpu_scheduler.py --plan evalmain  # 统一评估主任务各臂
  python scripts/_gpu_scheduler.py --plan task2     # 第2任务训练(B2 AE + π/B2 生成器)
依赖关系用"同一 lane 顺序执行"表达；AE 质量门用 check_ok 读取 roundtrip json 决定是否继续。
每个子任务日志写到 runs/_logs/<name>.log；结束写 runs/_logs/sched_<plan>_summary.json。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time

PY = r"D:\Pi\.venv\Scripts\python.exe"
ROOT = r"D:\Pi"
LOG = os.path.join(ROOT, "runs", "_logs")
PREP = os.path.join(ROOT, "data", "prepared")
MAXW = int(os.environ.get("MAXW", "3"))

SEM = threading.Semaphore(MAXW)
RESULTS = {}
LOCK = threading.Lock()


def run(name, args):
    SEM.acquire()
    try:
        os.makedirs(LOG, exist_ok=True)
        log = os.path.join(LOG, name + ".log")
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        t0 = time.time()
        print(f"[start] {name}", flush=True)
        with open(log, "w", encoding="utf-8") as lf:
            p = subprocess.Popen([PY] + args, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, env=env)
            rc = p.wait()
        dt = time.time() - t0
        with LOCK:
            RESULTS[name] = {"rc": rc, "sec": round(dt, 1), "log": log}
        print(f"[done ] {name} rc={rc} {dt/60:.1f}min", flush=True)
        return rc
    finally:
        SEM.release()


def check_ok(json_path, min_shape):
    try:
        d = json.load(open(json_path, encoding="utf-8"))
        v = float(d.get("heldout_counter_shape", -1))
        print(f"[check] {os.path.basename(json_path)} heldout_counter_shape={v:.3f} (min {min_shape})", flush=True)
        return v >= min_shape
    except Exception as e:
        print(f"[check] FAIL read {json_path}: {e}", flush=True)
        return False


def lane(fn):
    t = threading.Thread(target=fn, daemon=True)
    t.start()
    return t


# ----------------------------------------------------------------------------
WIDE_AE = os.path.join(ROOT, "runs", "tokenizer_wide32_mo2", "wide32_ae.pt")
TVAE_AE = os.path.join(ROOT, "runs", "tokenizer_tvae_mo2b", "tvae_ae.pt")
T1D_AE = os.path.join(ROOT, "runs", "tokenizer_t1d_mo2", "t1d_ae.pt")
PATCH32AP_AE = os.path.join(ROOT, "runs", "tokenizer_patch32_ap", "patch_ae.pt")
TOK_MO2 = os.path.join(ROOT, "runs", "tokenizer_mo2", "tokenizer.pt")
PATCH_AE = os.path.join(ROOT, "runs", "tokenizer_patch_mo2", "patch_ae.pt")


def plan_ae():
    lanes = []
    lanes.append(lane(lambda: run("ae_wide32", [
        "scripts/train_ae_generic.py", "--kind", "wide32", "--prefix", "mo2",
        "--out", os.path.dirname(WIDE_AE), "--steps", "8000", "--lr", "1e-3", "--width", "96"])))
    lanes.append(lane(lambda: run("ae_tvae", [
        "scripts/train_ae_generic.py", "--kind", "tvae", "--prefix", "mo2",
        "--out", os.path.dirname(TVAE_AE), "--steps", "8000", "--lr", "1e-3", "--beta", "1e-3"])))
    lanes.append(lane(lambda: run("ae_t1d", [
        "scripts/train_ae_generic.py", "--kind", "t1d", "--prefix", "mo2",
        "--out", os.path.dirname(T1D_AE), "--steps", "8000", "--lr", "1e-3"])))
    for t in lanes:
        t.join()


def _gens_lane(ae_path, tag, seeds, gated_json=None, min_shape=0.0):
    def body():
        if gated_json is not None and not check_ok(gated_json, min_shape):
            print(f"[skip ] {tag} gens (AE fidelity below {min_shape})", flush=True)
            return
        for s in seeds:
            run(f"{tag}_s{s}", [
                "scripts/train_gen_ae.py", "--ae", ae_path, "--prefix", "mo2",
                "--seed", str(s), "--out", os.path.join(ROOT, "runs", f"gen_mo2_{tag}_s{s}"),
                "--steps", "22000", "--batch", "64", "--lr", "2e-4"])
    return body


def plan_gens():
    lanes = []
    lanes.append(lane(_gens_lane(WIDE_AE, "wide32", [0, 1, 2, 3, 4],
                                 gated_json=os.path.join(ROOT, "runs", "p2", "wide32_roundtrip.json"), min_shape=0.90)))
    lanes.append(lane(_gens_lane(TVAE_AE, "tvae", [0, 1, 2, 3, 4],
                                 gated_json=os.path.join(ROOT, "runs", "p2", "tvae_roundtrip.json"), min_shape=0.75)))
    lanes.append(lane(_gens_lane(T1D_AE, "t1d", [0, 1, 2, 3, 4],
                                 gated_json=os.path.join(ROOT, "runs", "p2", "t1d_roundtrip.json"), min_shape=0.45)))

    def pi_body():
        for s in (3, 4):
            run(f"pi_s{s}", [
                "scripts/train_gen_mo.py", "--prefix", "mo2", "--tokenizer", TOK_MO2,
                "--seed", str(s), "--out", os.path.join(ROOT, "runs", f"gen_mo2_b0_s{s}"),
                "--steps", "22000", "--batch", "64", "--lr", "2e-4", "--text_drop", "0.1", "--omit_prob", "0.0"])
    lanes.append(lane(pi_body))

    if os.environ.get("INCLUDE_TASK2", "0") == "1":
        def task2_body():
            # 第2任务 smoke：π B0 seed0 在 ss2 与 hs2 上各训一次（22000），再各评估一次
            for prefix, schema in (("ss2", "side_shape"), ("hs2", "hue_side")):
                run(f"pi_{prefix}_s0", [
                    "scripts/train_gen_mo.py", "--prefix", prefix, "--tokenizer", TOK_MO2,
                    "--seed", "0", "--out", os.path.join(ROOT, "runs", f"gen_{prefix}_b0_s0"),
                    "--steps", "22000", "--batch", "64", "--lr", "2e-4", "--text_drop", "0.1", "--omit_prob", "0.0"])
                run(f"eval_{prefix}_s0", [
                    "scripts/eval_task2.py", "--ckpt", os.path.join(ROOT, "runs", f"gen_{prefix}_b0_s0", "gen.pt"),
                    "--tokenizer", TOK_MO2, "--prefix", prefix, "--schema", schema,
                    "--outdir", os.path.join(ROOT, "runs", "task2", f"eval_{prefix}_s0"),
                    "--seeds_g1", "0", "1", "2", "3", "4", "--seeds_g2", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"])
        lanes.append(lane(task2_body))
    for t in lanes:
        t.join()


def plan_final():
    """剩余主链：B2-32f(清洁隔离,5种子) + T-VAE(5) + T-1D(5)。"""
    lanes = []
    lanes.append(lane(_gens_lane(PATCH32AP_AE, "patch32ap", [0, 1, 2, 3, 4],
                                 gated_json=os.path.join(ROOT, "runs", "p2", "patch32_ap_roundtrip.json"), min_shape=0.90)))
    lanes.append(lane(_gens_lane(TVAE_AE, "tvae", [0, 1, 2],
                                 gated_json=os.path.join(ROOT, "runs", "p2", "tvae_roundtrip.json"), min_shape=0.75)))
    lanes.append(lane(_gens_lane(T1D_AE, "t1d", [0, 1, 2],
                                 gated_json=os.path.join(ROOT, "runs", "p2", "t1d_roundtrip.json"), min_shape=0.45)))
    for t in lanes:
        t.join()


def plan_evalmain():
    # π 臂用 eval_multiobject_v2（FuncTokenizer）；其余用 eval_ae_generic（按 ckpt kind 分派）
    def pi_eval():
        for s in range(5):
            # s0 实际目录是 gen_mo2_b0；s1..s4 是 gen_mo2_b0_s{s}
            d = os.path.join(ROOT, "runs", "gen_mo2_b0") if s == 0 else os.path.join(ROOT, "runs", f"gen_mo2_b0_s{s}")
            run(f"eval_pi_s{s}", [
                "scripts/eval_multiobject_v2.py", "--ckpt", os.path.join(d, "gen.pt"),
                "--tokenizer", TOK_MO2, "--prefix", "mo2",
                "--outdir", os.path.join(ROOT, "runs", "p2", "pi_eval", f"s{s}"),
                "--seeds_g1", "0", "1", "2", "3", "4", "--seeds_g2", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"])

    def ae_eval(tag, dirs):
        run(f"eval_{tag}", ["scripts/eval_ae_generic.py", "--arms"] + dirs +
            ["--prefix", "mo2", "--outdir", os.path.join(ROOT, "runs", "p2", f"{tag}_eval")])

    def b2_64_body():
        ae_eval("b2_64", [os.path.join(ROOT, "runs", f"gen_mo2_tpatch_s{s}") for s in range(5)])

    def b2_32f_body():
        ae_eval("b2_32f", [os.path.join(ROOT, "runs", f"gen_mo2_patch32ap_s{s}") for s in range(5)])

    def tvae_body():
        ae_eval("tvae", [os.path.join(ROOT, "runs", f"gen_mo2_tvae_s{s}") for s in range(5)])

    def t1d_body():
        ae_eval("t1d", [os.path.join(ROOT, "runs", f"gen_mo2_t1d_s{s}") for s in range(5)])

    lanes = [lane(pi_eval), lane(b2_64_body), lane(b2_32f_body), lane(tvae_body), lane(t1d_body)]
    for t in lanes:
        t.join()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True, choices=["ae", "gens", "evalmain", "final"])
    args = ap.parse_args()
    t0 = time.time()
    {"ae": plan_ae, "gens": plan_gens, "evalmain": plan_evalmain, "final": plan_final}[args.plan]()
    out = {"plan": args.plan, "maxw": MAXW, "elapsed_min": round((time.time() - t0) / 60, 1),
           "results": RESULTS}
    with open(os.path.join(LOG, f"sched_{args.plan}_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n[plan {args.plan}] done in {(time.time()-t0)/60:.1f} min", flush=True)
    for k, v in RESULTS.items():
        print(f"  {k}: rc={v['rc']} {v['sec']/60:.1f}min", flush=True)


if __name__ == "__main__":
    main()
