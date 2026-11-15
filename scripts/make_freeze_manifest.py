"""生成/更新 F1 Phase C 冻结清单（docs/51 §7.2）。

默认只输出 draft（`runs/f1_setgen/freeze_manifest.draft.json`）；只有显式
`--phase_c` 且所有必需文件存在、git 工作区干净时才把 `phase_c_ready` 置 true。
本脚本只读文件，不执行 git add/commit；正式提交由 Lead 在 Phase C 前完成。

用法：
    D:\\Pi\\.venv\\Scripts\\python.exe scripts\\make_freeze_manifest.py
    ... --out runs/f1_setgen/freeze_manifest.json --phase_c
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# docs/51 §7.2 固定清单；顺序即报告顺序。
REQUIRED_FILES = [
    "docs/51_NO-GO分支_F1_VAE特征集合生成器_预注册.md",
    "pi/models/set_gen.py",
    "pi/models/arms_v2.py",
    "pi/models/dit.py",
    "pi/models/latent_patch.py",
    "pi/train/losses_v2.py",
    "pi/utils/common.py",
    "scripts/train_v2_fast.py",
    "scripts/_setgen_smoke.py",
    "scripts/_setgen_bench.py",
    "scripts/_setgen_fairness.py",
    "scripts/eval_val_flow.py",
    "scripts/eval_f1_generator.py",
    "scripts/make_blind_sheet.py",
    "scripts/f1_verdict.py",
    "scripts/_b0_quality_floor.py",
    "scripts/sample_v3.py",
    "scripts/audit_vae_fallback.py",
    "runs/real/qwen15k/latents.npy",
    "runs/real/qwen15k/manifest.json",
    "runs/real/qwen15k/split_v2.json",
    "runs/real/qwen15k/split_f1_monitor.json",
    "runs/real/qwen15k/text_emb.npz",
    "runs/real/qwen15k/eval_caps_v2.json",
    "runs/f1_setgen/caps_c3_512.json",
    "runs/c2_go_no_go/images_256.npy",
    r"D:\ComfyUI-aki-v1.4\ComfyUI-aki-v1.4\models\vae\vae-ft-mse-840000-ema-pruned.safetensors",
]

SMOKE_HINTS = [
    ("setgen_smoke", "runs/setgen_prep/smoke/smoke.json"),
    ("setgen_smoke_lead", "runs/setgen_prep/smoke/smoke_lead.json"),
    ("bench_v1", "runs/setgen_prep/smoke/bench_local.json"),
    ("bench_v2", "runs/setgen_prep/smoke/bench_local_v2.json"),
    ("fairness", "runs/setgen_prep/smoke/fairness.json"),
    ("eval_val_flow", "runs/setgen_prep/smoke/eval_val_flow_smoke.json"),
    ("eval_f1_generator", "runs/setgen_prep/smoke/eval_f1_smoke.json"),
    ("blind_sheet", "runs/setgen_prep/smoke/blind_smoke/blind_key.csv"),
]


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run(cmd: list[str]) -> str:
    try:
        out = subprocess.check_output(cmd, cwd=ROOT, stderr=subprocess.STDOUT, text=True,
                                      encoding="utf-8", errors="replace")
        return out.strip()
    except Exception as exc:  # noqa: BLE001
        return f"ERROR: {type(exc).__name__}: {exc}"


def _git(args: list[str]) -> str:
    return _run(["git"] + args)


def _gpu_info() -> dict:
    raw = _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader"])
    return {"nvidia_smi": raw}


def _read_json(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def build_manifest(phase_c: bool, instance: dict | None = None) -> dict:
    files = []
    missing = []
    for rel in REQUIRED_FILES:
        path = rel if os.path.isabs(rel) else os.path.join(ROOT, rel)
        item = {"path": rel, "required": True, "exists": os.path.isfile(path)}
        if item["exists"]:
            item["bytes"] = os.path.getsize(path)
            item["sha256"] = _sha256(path)
        else:
            missing.append(rel)
        files.append(item)

    porcelain = [ln for ln in _git(["status", "--porcelain"]).splitlines() if ln.strip()]
    # 冻结门只约束 Phase C 必需的代码/数据路径；本地实验产物/诊断文件不应阻止
    # 代码冻结，但单独记录全仓库状态供审计。
    required_repo_paths = [p for p in REQUIRED_FILES if not os.path.isabs(p)]
    porcelain_required = [ln for ln in _git(["status", "--porcelain", "--"] + required_repo_paths).splitlines()
                          if ln.strip()]
    commit = _git(["rev-parse", "HEAD"])
    branch = _git(["branch", "--show-current"])

    protocol_path = os.path.join(ROOT, REQUIRED_FILES[0])
    protocol_sha = _sha256(protocol_path) if os.path.isfile(protocol_path) else None

    pilot = _read_json(os.path.join(ROOT, "runs/setgen_prep/pilot/pilot_manifest.json")) or {}
    smoke_runs = []
    for kind, rel in SMOKE_HINTS:
        p = os.path.join(ROOT, rel)
        if os.path.isfile(p):
            smoke_runs.append({"kind": kind, "path": rel, "non_formal": True,
                               "bytes": os.path.getsize(p)})

    try:
        import torch  # noqa: F401
        torch_info = {"torch": torch.__version__, "cuda": torch.version.cuda,
                      "bf16_supported": bool(torch.cuda.is_bf16_supported())
                      if torch.cuda.is_available() else False}
    except Exception as exc:  # noqa: BLE001
        torch_info = {"torch": None, "error": f"{type(exc).__name__}: {exc}"}

    blocking = []
    if missing:
        blocking.append(f"missing_required_files={len(missing)}")
    if porcelain_required:
        blocking.append(f"git_status_dirty_required={len(porcelain_required)}")
    phase_c_ready = bool(phase_c and not blocking)

    return {
        "schema_version": "f1_freeze_manifest/v1",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "phase_requested": "phase_c" if phase_c else "draft",
        "phase_c_ready": phase_c_ready,
        "blocking_reasons": blocking,
        "protocol": {
            "path": REQUIRED_FILES[0],
            "sha256": protocol_sha,
            "bytes": os.path.getsize(protocol_path) if os.path.isfile(protocol_path) else None,
        },
        "git": {
            "commit": commit,
            "branch": branch,
            "git_status_clean": len(porcelain_required) == 0,
            "git_status_scope": "required_files",
            "status_porcelain_required": porcelain_required,
            "git_status_all_clean": len(porcelain) == 0,
            "status_porcelain_all": porcelain,
        },
        "environment": {
            "gpu": _gpu_info(),
            "torch": torch_info,
            "instance_id": (instance or {}).get("instance_id"),
            "formal_start_utc": (instance or {}).get("formal_start_utc"),
            "instance": instance or {},
        },
        "files": files,
        "missing_required": missing,
        "pilot_runs": pilot.get("runs", []),
        "smoke_runs": smoke_runs,
        "formal_runs": FORMAL_RUNS,
        "note": "draft 不是 Phase C 启动许可；phase_c_ready=false 时不得启动正式训练。",
    }


# Phase C 正式 run 登记（docs/52 §5.1/§5.2）；结果 JSON 的 SHA256 在回传后由
# scripts/f1_verdict.py 生成的 verdict.json 固定，云端原文件见 runs/f1_setgen/README_artifacts.md。
FORMAL_RUNS = [
    {"stage": "C1", "arm": "dit", "seed": 0, "steps": 20000, "out": "runs/f1_setgen/c1/dit_s0",
     "eval": "runs/f1_setgen/c1/eval_dit_s0.json", "val_flow_loss_mean": 1.088731},
    {"stage": "C1", "arm": "setgen", "seed": 0, "steps": 20000, "out": "runs/f1_setgen/c1/setgen_s0",
     "eval": "runs/f1_setgen/c1/eval_setgen_s0.json", "val_flow_loss_mean": 1.083932},
    {"stage": "C1", "arm": "dit", "seed": 1, "steps": 20000, "out": "runs/f1_setgen/c1/dit_s1",
     "eval": "runs/f1_setgen/c1/eval_dit_s1.json", "val_flow_loss_mean": 1.092595},
    {"stage": "C1", "arm": "setgen", "seed": 1, "steps": 20000, "out": "runs/f1_setgen/c1/setgen_s1",
     "eval": "runs/f1_setgen/c1/eval_setgen_s1.json", "val_flow_loss_mean": 1.089822},
    {"stage": "C2", "arm": "both", "seed": None, "steps": 40, "cfg": 1.0, "n_images_per_arm": 128,
     "out": "runs/f1_setgen/c2/gen", "metric": "runs/f1_setgen/c2_r.json",
     "R_setgen": 0.12832611894065635, "R_dit": 0.15856546863836},
    {"stage": "G", "arm": None, "seed": None, "steps": None, "status": "NOT_RUN",
     "reason": "docs/51 §0.3：C2 FAIL → 停止 F1 生成侧主张；不跑 512 图"},
]


def main() -> int:
    ap = argparse.ArgumentParser(description="生成 F1 Phase C 冻结清单（默认 draft）")
    ap.add_argument("--out", default="runs/f1_setgen/freeze_manifest.draft.json")
    ap.add_argument("--phase_c", action="store_true",
                    help="仅当必需文件齐全且 git 干净时生成 phase_c_ready=true 的清单")
    ap.add_argument("--instance-id", default=None, help="云端实例标识")
    ap.add_argument("--instance-sku", default=None, help="云端 GPU SKU")
    ap.add_argument("--instance-host", default=None, help="云端接入地址（WebSSH 主机:端口）")
    ap.add_argument("--formal-start-utc", default=None, help="正式训练开始时间（UTC ISO8601）")
    ap.add_argument("--formal-end-utc", default=None, help="正式阶段结束时间（UTC ISO8601）")
    args = ap.parse_args()
    out = args.out if os.path.isabs(args.out) else os.path.join(ROOT, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    instance = {
        "instance_id": args.instance_id,
        "sku": args.instance_sku,
        "host": args.instance_host,
        "formal_start_utc": args.formal_start_utc,
        "formal_end_utc": args.formal_end_utc,
        "access": "Cephalon WebSSH (WeTTY) 浏览器终端；无 sshd 登录，产物通过 base64 回传本机",
    }
    payload = build_manifest(args.phase_c, instance)
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, out)
    print(f"saved {out}")
    print(f"phase_c_ready={payload['phase_c_ready']} missing={len(payload['missing_required'])} "
          f"git_clean={payload['git']['git_status_clean']}")
    if payload["missing_required"]:
        for rel in payload["missing_required"]:
            print("  MISSING:", rel)
    return 0


if __name__ == "__main__":
    sys.exit(main())
