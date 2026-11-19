"""Step 1 端到端评测编排器（docs/55 §5 / §8，task-5）。

训练完成后按固定顺序调用：
  1. dev/smoke 工具链：``eval_step01.py`` 全量 val 1500 + 与基线逐图配对 Δ
  2. ``eval_b0_cfg_sweep.py`` 采样 CFG 1.0 / 2.5 并计算 R
  3. ``make_blind_sheet.py`` 生成两臂盲看 sheet（可 --skip-blind 跳过）
  4. ``step1_verdict.py`` 汇总 R / seed 守卫 / 盲看 → step1_verdict.json

本脚本只做编排，不直接加载模型、不跑 GPU；所有子命令用 argv list（Windows
中文路径安全），不用 shell 字符串拼接。任一步失败即记录 status 并以非零退出，
不继续执行依赖其产物的后续步骤。

用法::

    D:\\Pi\\.venv\\Scripts\\python.exe scripts\\step1_eval_all.py ^
        --ckpt runs\\genfloor\\dit_p2_s0\\model_best.pt ^
        --outdir runs\\genfloor\\dit_p2_s0 ^
        --base_ckpt runs\\genfloor\\dit_base_s0\\model_best.pt ^
        --workdir D:\\Pi

    # 只看命令、不执行（用于冻结前检查/CI）
    D:\\Pi\\.venv\\Scripts\\python.exe scripts\\step1_eval_all.py --dry-run

    # 盲看 sheet 已生成过，跳过第 3 步；若 blind_scores.csv 已存在，
    # 第 4 步仍会把它传给 step1_verdict.py
    D:\\Pi\\.venv\\Scripts\\python.exe scripts\\step1_eval_all.py --skip-blind

产物：``<outdir>/eval_all_status.json``（每步 argv、returncode、起止时间、
预期输出文件是否存在），以及各子步骤自己的产物目录。
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PYTHON = r"D:\Pi\.venv\Scripts\python.exe"


def _resolve_under(base: str, path: str) -> str:
    """相对路径按 --workdir 解析；绝对路径原样返回。"""
    if not path:
        return path
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(base, path))


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _file_info(path: str) -> dict:
    return {
        "path": path,
        "exists": os.path.isfile(path),
        "bytes": os.path.getsize(path) if os.path.isfile(path) else None,
    }


def _write_status(path: str, status: dict) -> None:
    """每步结束后落盘一次，长任务中途失败也能看到已完成步骤。"""
    status["updated_utc"] = _now()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(status, f, ensure_ascii=False, indent=2)
        f.write("\n")


class Step:
    def __init__(self, name: str, argv: list[str], expected_outputs: list[str], cwd: str):
        self.name = name
        self.argv = argv
        self.expected_outputs = expected_outputs
        self.cwd = cwd

    def command_display(self) -> str:
        return subprocess.list2cmdline(self.argv)


def _build_steps(args, paths: dict) -> list[Step]:
    py = args.python
    cwd = paths["workdir"]
    outdir = paths["outdir"]
    ckpt = paths["ckpt"]
    base_ckpt = paths["base_ckpt"]
    step01_out = os.path.join(outdir, "eval_step01", "val1500_vs_base.json")
    eval_cfg_out = os.path.join(outdir, "eval_cfg")
    s0_cfg_r = os.path.join(eval_cfg_out, "s0_cfg_r.json")
    blind_out = os.path.join(outdir, "blind")
    blind_key = os.path.join(blind_out, "blind_key.csv")
    blind_scores = os.path.join(blind_out, "blind_scores.csv")
    verdict_out = os.path.join(outdir, "step1_verdict.json")

    steps: list[Step] = []
    # a. val-flow 全量 1500 + baseline 配对 Δ（仅 CPU/GPU 前向，不采样）
    steps.append(Step(
        "eval_step01",
        [py, os.path.join(cwd, "scripts", "eval_step01.py"),
         "--ckpt", ckpt,
         "--compare", base_ckpt,
         "--split_json", os.path.join(cwd, "runs", "real", "qwen15k", "split_v2.json"),
         "--val_batch", "32",
         "--val_limit", "0",
         "--out", step01_out],
        [step01_out],
        cwd,
    ))

    # b. CFG 1.0 / 2.5 采样 + R
    steps.append(Step(
        "eval_b0_cfg_sweep",
        [py, os.path.join(cwd, "scripts", "eval_b0_cfg_sweep.py"),
         "--ckpt", f"dit={ckpt}",
         "--caps_file", os.path.join(cwd, "runs", "real", "qwen15k", "eval_caps_v2.json"),
         "--seeds", "0,1,2,3",
         "--n", "1",
         "--steps", "40",
         "--cfgs", "1.0,2.5",
         "--out", eval_cfg_out],
        [s0_cfg_r],
        cwd,
    ))

    # c. 盲看 sheet（两臂：Step 1 + dit_base_s0）
    if not args.skip_blind:
        steps.append(Step(
            "make_blind_sheet",
            [py, os.path.join(cwd, "scripts", "make_blind_sheet.py"),
             "--gen", f"dit={os.path.join(eval_cfg_out, 'cfg1.0', 'dit')}",
             "--gen", f"base={os.path.join(cwd, 'runs', 'genfloor', 's0_cfg', 'cfg1.0', 'dit')}",
             "--n_captions", "16",
             "--seeds", "0,1,2,3",
             "--seed", "20240101",
             "--out", blind_out],
            [blind_key,
             os.path.join(blind_out, "blind_sheet.png"),
             os.path.join(blind_out, "blind_manifest.json")],
            cwd,
        ))

    # d. 唯一出口判定；blind_scores 只有在文件存在时才传（缺失预期 PENDING）
    verdict_argv = [py, os.path.join(cwd, "scripts", "step1_verdict.py"),
                    "--r_json", s0_cfg_r,
                    "--guard_ref", "1.1700"]
    # 正常流程会先执行 make_blind_sheet，故 blind_key 按计划传入；
    # --skip-blind 时仅当已有 blind_key 文件才传。blind_scores 只在文件存在时传
    #（缺失时 step1_verdict 会把 Blind 记为 null → PENDING，这是预期）。
    if (not args.skip_blind) or os.path.isfile(blind_key):
        verdict_argv += ["--blind_key", blind_key]
    if os.path.isfile(blind_scores):
        verdict_argv += ["--blind_scores", blind_scores]
    verdict_argv += ["--val_json", step01_out,
                     "--execution_tier", "D1",
                     "--out", verdict_out]
    steps.append(Step("step1_verdict", verdict_argv, [verdict_out], cwd))
    return steps


def _run_step(step: Step, dry_run: bool) -> dict:
    rec = {
        "name": step.name,
        "cwd": step.cwd,
        "command": step.argv,
        "command_display": step.command_display(),
        "started_utc": None,
        "ended_utc": None,
        "returncode": None,
        "skipped": False,
        "error": None,
        "expected_outputs": [],
    }
    print(f"\n===== [{step.name}] =====", flush=True)
    print(step.command_display(), flush=True)
    if dry_run:
        rec["skipped"] = True
        rec["note"] = "dry-run：仅打印命令，未执行"
        rec["expected_outputs"] = [_file_info(p) for p in step.expected_outputs]
        return rec

    rec["started_utc"] = _now()
    t0 = time.time()
    try:
        proc = subprocess.run(step.argv, cwd=step.cwd, check=False)
        rec["returncode"] = int(proc.returncode)
    except FileNotFoundError as e:
        rec["returncode"] = -1
        rec["error"] = f"FileNotFoundError: {e}"
    except Exception as e:  # noqa: BLE001 - status 里保留所有异常
        rec["returncode"] = -1
        rec["error"] = f"{type(e).__name__}: {e}"
    finally:
        rec["ended_utc"] = _now()
        rec["elapsed_sec"] = round(time.time() - t0, 3)
        rec["expected_outputs"] = [_file_info(p) for p in step.expected_outputs]
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Step 1 端到端评测编排器：eval_step01 → eval_b0_cfg_sweep → make_blind_sheet → step1_verdict",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--ckpt", default=r"runs\genfloor\dit_p2_s0\model_best.pt",
                    help="Step 1 训练产出的 model_best.pt（相对 --workdir 或绝对路径）")
    ap.add_argument("--outdir", default=r"runs\genfloor\dit_p2_s0",
                    help="评测输出根目录（相对 --workdir 或绝对路径）")
    ap.add_argument("--base_ckpt", default=r"runs\genfloor\dit_base_s0\model_best.pt",
                    help="基线 ckpt（仅用于 eval_step01 的描述性配对 Δ）")
    ap.add_argument("--workdir", default=r"D:\Pi", help="仓库工作目录（所有相对路径的基准）")
    ap.add_argument("--python", default=DEFAULT_PYTHON, help="Python 解释器（默认项目 venv）")
    ap.add_argument("--dry-run", action="store_true", help="只打印每步命令，不执行")
    ap.add_argument("--skip-blind", action="store_true",
                    help="跳过 make_blind_sheet 步骤（若已有 blind_key/scores，第 4 步仍会使用）")
    args = ap.parse_args()

    t_start = time.time()
    workdir = os.path.abspath(args.workdir)
    paths = {
        "workdir": workdir,
        "ckpt": _resolve_under(workdir, args.ckpt),
        "outdir": _resolve_under(workdir, args.outdir),
        "base_ckpt": _resolve_under(workdir, args.base_ckpt),
        "python": _resolve_under(workdir, args.python),
    }
    # --python 若相对，按 workdir 解析；默认绝对路径保持原样
    args.python = paths["python"]

    print(f"[step1_eval_all] dry_run={args.dry_run} skip_blind={args.skip_blind}", flush=True)
    print(f"  workdir={workdir}\n  ckpt={paths['ckpt']}\n  base_ckpt={paths['base_ckpt']}\n"
          f"  outdir={paths['outdir']}\n  python={args.python}", flush=True)

    steps = _build_steps(args, paths)

    status = {
        "schema_version": "step1_eval_all_status_v1",
        "created_utc": _now(),
        "dry_run": bool(args.dry_run),
        "skip_blind": bool(args.skip_blind),
        "workdir": workdir,
        "ckpt": paths["ckpt"],
        "base_ckpt": paths["base_ckpt"],
        "outdir": paths["outdir"],
        "python": args.python,
        "steps": [],
        "overall": "DRY_RUN" if args.dry_run else "RUNNING",
        "failed_step": None,
    }
    status_path = os.path.join(paths["outdir"], "eval_all_status.json")

    failed = False
    for i, step in enumerate(steps):
        rec = _run_step(step, args.dry_run)
        status["steps"].append(rec)
        if args.dry_run:
            _write_status(status_path, status)
            continue
        if rec["returncode"] != 0 or rec["error"]:
            failed = True
            status["failed_step"] = step.name
            # 后续步骤依赖本步产物：标记为 skipped，不执行
            for later in steps[i + 1:]:
                status["steps"].append({
                    "name": later.name, "cwd": later.cwd, "command": later.argv,
                    "command_display": later.command_display(),
                    "started_utc": None, "ended_utc": None, "returncode": None,
                    "skipped": True, "error": None,
                    "note": f"前一步 {step.name} 失败，未执行",
                    "expected_outputs": [_file_info(p) for p in later.expected_outputs],
                })
            _write_status(status_path, status)
            break
        _write_status(status_path, status)

    if args.dry_run:
        status["overall"] = "DRY_RUN"
    elif failed:
        status["overall"] = "FAILED"
    else:
        status["overall"] = "OK"

    status["elapsed_sec"] = round(time.time() - t_start, 3)
    _write_status(status_path, status)
    print(f"\n[step1_eval_all] overall={status['overall']} status={status_path}", flush=True)

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
