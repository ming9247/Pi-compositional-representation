"""生成 Step 1 冻结 manifest（docs/55_Step1_patch2_DiT_预注册.md §8.2）。

只读脚本：读取协议、代码、数据文件的 SHA256，读取 git 状态与环境信息，生成
``runs/genfloor/dit_p2_s0/freeze_manifest.json``。**不执行 git add/commit，不训练模型，
不调用 GPU 计算**（nvidia-smi 仅作只读设备信息查询）。

行为要点（与 docs/55 §8.2 对齐）：
- 默认遇到 dirty 工作区（``git status --porcelain`` 非空）→ 退出码 2；
  只有显式 ``--allow-dirty`` 才允许在 dirty 工作区输出 draft/smoke manifest。
- ``--execution-tier D2`` 时 ``--non-formal`` 必须为 1，否则拒绝写（退出码 3）。
- 任一 §8.2 必需文件不存在 → 打印缺失清单并退出码 1，不生成 manifest。
- ``--dry-run`` 只打印 JSON 到 stdout，不创建任何文件/目录。

典型用法::

    D:\\Pi\\.venv\\Scripts\\python.exe scripts\\step1_freeze_manifest.py ^
        --protocol docs\\55_Step1_patch2_DiT_预注册.md ^
        --execution-tier D2 --non-formal 1 ^
        --command "& $py -u scripts\\train_v2_fast.py ..." ^
        --preflight-json runs\\genfloor\\dit_p2_s0\\_preflight\\bench_D2.json ^
        --out runs\\genfloor\\dit_p2_s0\\freeze_manifest.json

Smoke（当前工作区未提交，允许 dirty + dry-run）::

    D:\\Pi\\.venv\\Scripts\\python.exe scripts\\step1_freeze_manifest.py ^
        --protocol docs\\55_Step1_patch2_DiT_预注册.md ^
        --execution-tier D2 --non-formal 1 ^
        --command "smoke command; no GPU" ^
        --allow-dirty --dry-run ^
        --out runs\\genfloor\\_freeze_smoke\\freeze_manifest_dryrun.json
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import platform
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_PROTOCOL = r"docs\55_Step1_patch2_DiT_预注册.md"
DEFAULT_OUT = r"runs\genfloor\dit_p2_s0\freeze_manifest.json"
SCHEMA_VERSION = "step1_freeze_v1"

# docs/55 §8.2 固定清单；顺序即报告顺序。
REQUIRED_FILES = [
    "scripts/train_v2_fast.py",
    "pi/models/arms_v2.py",
    "pi/models/latent_patch.py",
    "pi/train/losses_v2.py",
    "pi/utils/common.py",
    "scripts/eval_step01.py",
    "scripts/eval_b0_cfg_sweep.py",
    "scripts/sample_v3.py",
    "scripts/make_blind_sheet.py",
    "scripts/step1_verdict.py",
    "runs/real/qwen15k/latents.npy",
    "runs/real/qwen15k/manifest.json",
    "runs/real/qwen15k/split_v2.json",
    "runs/real/qwen15k/text_emb.npz",
    "runs/real/qwen15k/eval_caps_v2.json",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _resolve(path: str) -> str:
    """相对路径按仓库根目录解析；绝对路径原样返回。"""
    if not path:
        return path
    return path if os.path.isabs(path) else os.path.abspath(os.path.join(ROOT, path))


def _repo_rel(path: str) -> str:
    """把路径转换为仓库内 POSIX 相对路径（不在仓库内则保留绝对/原值）。"""
    try:
        rel = os.path.relpath(path, ROOT)
        if rel.startswith(".."):
            return path.replace("\\", "/")
        return rel.replace("\\", "/")
    except Exception:  # noqa: BLE001
        return path.replace("\\", "/")


def _sha256_file(path: str) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def _run(cmd: list[str], cwd: str = ROOT) -> tuple[int, str, str]:
    """执行只读命令；返回 (returncode, stdout, stderr)。"""
    try:
        p = subprocess.run(
            cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace",
        )
        return int(p.returncode), (p.stdout or "").strip(), (p.stderr or "").strip()
    except FileNotFoundError as exc:
        return 127, "", f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # noqa: BLE001
        return 1, "", f"{type(exc).__name__}: {exc}"


def _git(args: list[str]) -> tuple[int, str, str]:
    return _run(["git"] + args)


def _gpu_info() -> dict:
    """只读 nvidia-smi 查询；不初始化 CUDA、不分配显存。"""
    rc, out, err = _run([
        "nvidia-smi", "--query-gpu=name,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    ])
    if rc != 0 or not out:
        return {"gpu_name": None, "vram_mib": None, "driver": None,
                "raw": out or None, "error": err or f"nvidia-smi rc={rc}"}
    line = out.splitlines()[0]
    parts = [x.strip() for x in line.split(",")]
    gpu_name = parts[0] if len(parts) > 0 else None
    vram_mib = None
    if len(parts) > 1:
        try:
            vram_mib = int(float(parts[1]))
        except ValueError:
            vram_mib = None
    driver = parts[2] if len(parts) > 2 else None
    return {"gpu_name": gpu_name, "vram_mib": vram_mib, "driver": driver,
            "raw": line, "error": None}


def _torch_info() -> dict:
    """只读取 torch 版本；不做任何 CUDA 调用。"""
    try:
        import torch  # noqa: F401

        return {"torch": torch.__version__, "cuda": torch.version.cuda, "error": None}
    except Exception as exc:  # noqa: BLE001
        return {"torch": None, "cuda": None, "error": f"{type(exc).__name__}: {exc}"}


def _detect_protocol_version(path: str) -> tuple[str | None, bool]:
    """从协议前 4 行（标题+元信息）探测版本号与草案/未冻结标记。

    只看前 4 行，避免把版本历史表里的“v0.1 草案”误判为当前仍是草案。
    """
    try:
        with open(path, encoding="utf-8") as f:
            head = "".join(f.readlines()[:4])
    except Exception:  # noqa: BLE001
        return None, False
    m = re.search(r"v(\d+\.\d+)", head)
    version = f"v{m.group(1)}" if m else None
    frozen = ("冻结版" in head) and ("未冻结" not in head)
    draft_marker = (not frozen) and (("草案" in head) or ("未冻结" in head))
    return version, draft_marker


def _load_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _preflight_summary(raw, source: str, sha: str) -> dict:
    """把 --preflight-json 归一化为 docs/55 §8.2 的 preflight 摘要。

    兼容三种输入：
    1. 已整理好的 ``{"preflight": {...}}``（推荐）；
    2. 扁平字段（it_per_s / peak_mem_gb / estimated_total_h ...）；
    3. 现有 bench 风格 ``{"runs": [{median_ms_it, peak_mem_mb, ...}]}``（由 20k 外推 50k 时乘 2.5）。
    """
    keys = ("it_per_s", "peak_mem_gb", "estimated_total_h", "tier", "device", "steps", "notes")
    summary = None
    if isinstance(raw, dict):
        if isinstance(raw.get("preflight"), dict):
            summary = dict(raw["preflight"])
        else:
            flat = {k: raw.get(k) for k in keys if k in raw}
            core_present = any(flat.get(k) is not None for k in
                               ("it_per_s", "peak_mem_gb", "estimated_total_h"))
            runs = raw.get("runs")
            if core_present:
                summary = flat
            elif isinstance(runs, list) and runs:
                run = next((x for x in runs if isinstance(x, dict) and x.get("status") == "ok"),
                           next((x for x in runs if isinstance(x, dict)), None))
                summary = {}
                if isinstance(run, dict):
                    if run.get("median_ms_it"):
                        summary["it_per_s"] = round(1000.0 / float(run["median_ms_it"]), 4)
                    if run.get("peak_mem_mb") is not None:
                        summary["peak_mem_gb"] = round(float(run["peak_mem_mb"]) / 1024.0, 2)
                    if run.get("est_20k_hours_4060_same_batch") is not None:
                        summary["estimated_total_h"] = round(
                            float(run["est_20k_hours_4060_same_batch"]) * 2.5, 2)
                        summary["estimated_total_h_source"] = "2.5 × est_20k_hours_4060_same_batch"
                    if run.get("config"):
                        summary["config"] = run["config"]
                    if raw.get("gpu"):
                        summary["device"] = raw["gpu"]
                    summary["steps"] = int(run.get("iters") or 20)
            else:
                summary = flat
    elif isinstance(raw, list):
        for item in reversed(raw):
            if isinstance(item, dict):
                summary = {k: item.get(k) for k in keys if k in item}
                break
    if summary is None:
        summary = {}
    if isinstance(raw, dict) and raw.get("tier") and not summary.get("tier"):
        summary["tier"] = raw["tier"]
    summary["source"] = source
    summary["sha256"] = sha
    return summary


def _smoke_runs(raw) -> list[dict]:
    """把 --preflight-json 归一化为 smoke_runs 列表（保留原始字段）。"""
    if raw is None:
        return []
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict):
        for key in ("smoke_runs", "runs", "preflight_runs"):
            if isinstance(raw.get(key), list):
                items = raw[key]
                break
        else:
            items = [raw]
    else:
        items = []
    out: list[dict] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        d = dict(item)
        d.setdefault("non_formal", True)
        out.append(d)
    return out


def _now_utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# manifest builder
# ---------------------------------------------------------------------------
def build_manifest(args) -> tuple[dict | None, int]:
    """构建 manifest；返回 (payload, exit_code)。exit_code=0 才可写。"""
    protocol_path = _resolve(args.protocol)
    if not os.path.isfile(protocol_path):
        print(f"ERROR: protocol 不存在: {protocol_path}", file=sys.stderr)
        return None, 1

    # 1) §8.2 必需文件必须全部存在
    missing: list[str] = []
    files_sha256: dict[str, str] = {}
    for rel in REQUIRED_FILES:
        path = _resolve(rel)
        if not os.path.isfile(path):
            missing.append(rel)
            continue
        digest, _size = _sha256_file(path)
        files_sha256[rel] = digest
    if missing:
        print(f"ERROR: 缺失 {len(missing)} 个 §8.2 必需文件，拒绝生成 manifest：", file=sys.stderr)
        for rel in missing:
            print("  MISSING:", rel, file=sys.stderr)
        return None, 1

    # 2) git 状态（全仓库口径：git status --porcelain 为空才算 clean）
    rc, commit, err = _git(["rev-parse", "HEAD"])
    if rc != 0 or not commit:
        print(f"ERROR: git rev-parse HEAD 失败: {err}", file=sys.stderr)
        return None, 1
    rc, porcelain, err = _git(["status", "--porcelain"])
    if rc != 0:
        print(f"ERROR: git status --porcelain 失败: {err}", file=sys.stderr)
        return None, 1
    dirty_lines = [ln for ln in porcelain.splitlines() if ln.strip()]
    git_status_clean = len(dirty_lines) == 0
    if not git_status_clean and not args.allow_dirty:
        print("ERROR: 工作区不干净（git status --porcelain 非空），拒绝生成冻结 manifest。", file=sys.stderr)
        print("       仅 smoke/draft 可显式使用 --allow-dirty；正式冻结前必须先提交。", file=sys.stderr)
        for ln in dirty_lines[:20]:
            print("  DIRTY:", ln, file=sys.stderr)
        if len(dirty_lines) > 20:
            print(f"  ... 另有 {len(dirty_lines) - 20} 项，未逐条打印", file=sys.stderr)
        return None, 2

    # 3) D2 必须 non_formal=true（等效 batch 但不是真 b32）
    if args.execution_tier == "D2" and not args.non_formal:
        print("ERROR: D2（b16×grad_accum2）必须 --non-formal 1（non_formal:true），拒绝写。", file=sys.stderr)
        return None, 3

    # 4) 协议版本标记（默认 v1.0；若文档仍是草案，记录 draft_marker 供审计）
    detected_version, draft_marker = _detect_protocol_version(protocol_path)
    if args.protocol_version and detected_version and detected_version != args.protocol_version:
        print(f"WARNING: 协议头部检测到 {detected_version}，但 --protocol-version={args.protocol_version}；"
              f"正式冻结前请确认文档已升版。", file=sys.stderr)
    protocol_sha, protocol_size = _sha256_file(protocol_path)

    # 5) 环境（只读；不初始化 GPU 计算）
    gpu = _gpu_info()
    torch_info = _torch_info()
    environment = {
        "gpu_name": gpu.get("gpu_name"),
        "vram_mib": gpu.get("vram_mib"),
        "driver": gpu.get("driver"),
        "nvidia_smi_raw": gpu.get("raw"),
        "cuda": torch_info.get("cuda"),
        "torch": torch_info.get("torch"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "executable": sys.executable,
        "bf16": None,
        "bf16_note": "not probed by CPU-only manifest generator; fill from environment record if required",
    }

    # 6) preflight / smoke_runs（可选）
    preflight = None
    smoke_runs: list[dict] = []
    if args.preflight_json:
        pf_path = _resolve(args.preflight_json)
        if not os.path.isfile(pf_path):
            print(f"ERROR: --preflight-json 不存在: {pf_path}", file=sys.stderr)
            return None, 1
        try:
            raw = _load_json(pf_path)
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR: --preflight-json 解析失败: {type(exc).__name__}: {exc}", file=sys.stderr)
            return None, 1
        pf_sha, _pf_size = _sha256_file(pf_path)
        preflight = _preflight_summary(raw, _repo_rel(pf_path), pf_sha)
        smoke_runs = _smoke_runs(raw)
        pf_tier = str(preflight.get("tier") or "").strip()
        if pf_tier and pf_tier != args.execution_tier:
            print(f"WARNING: preflight tier={pf_tier} 与 --execution-tier={args.execution_tier} 不一致；"
                  f"请确认 preflight 结果对应所选档位。", file=sys.stderr)

    payload = {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": _now_utc(),
        "protocol": {
            "path": _repo_rel(protocol_path),
            "version": args.protocol_version,
            "detected_version": detected_version,
            "draft_marker": bool(draft_marker),
            "sha256": protocol_sha,
            "bytes": protocol_size,
        },
        "git_commit": commit,
        "git_status_clean": git_status_clean,
        "git_status_porcelain": dirty_lines,
        "execution_tier": args.execution_tier,
        "non_formal": bool(args.non_formal),
        "command": args.command,
        "files_sha256": files_sha256,
        "environment": environment,
        "preflight": preflight,
        "formal_start_utc": getattr(args, "formal_start_utc", "") or _now_utc(),
        "smoke_runs": smoke_runs,
        "generator": {
            "path": "scripts/step1_freeze_manifest.py",
            "schema_version": SCHEMA_VERSION,
        },
        "note": (
            "D2 为 b16×grad_accum2 等效 batch，non_formal=true，不授权正式结论；"
            "正式引用需 4090 真 b32 复现（docs/55 §4.3/§0.4）。"
            if args.execution_tier == "D2" else
            "生成器只读；冻结前请确认 git_status_clean=true 且协议为 v1.0 冻结版。"
        ),
    }
    return payload, 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="生成 Step 1 冻结 manifest（docs/55 §8.2；CPU-only）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--protocol", default=DEFAULT_PROTOCOL)
    ap.add_argument("--protocol-version", default="v1.0",
                    help="写入 manifest 的协议版本（默认 v1.0；文档升版后使用）")
    ap.add_argument("--execution-tier", required=True, choices=["D0", "D1", "D2"],
                    help="执行档位：D0=b32 / D1=b32+grad_checkpoint / D2=b16×grad_accum2")
    ap.add_argument("--non-formal", type=int, choices=[0, 1], default=0,
                    help="0=formal candidate, 1=non_formal（D2 必须为 1）")
    ap.add_argument("--command", required=True, help="正式 run 的完整启动命令（逐字保存）")
    ap.add_argument("--preflight-json", default="", help="preflight 结果 JSON（可选）")
    ap.add_argument("--formal-start-utc", default="",
                    help="正式开始时间 UTC ISO8601（默认=生成时刻）")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--allow-dirty", action="store_true",
                    help="允许在 dirty 工作区输出 draft/smoke manifest；正式冻结不得使用")
    ap.add_argument("--dry-run", action="store_true", help="只打印 JSON，不写文件")
    args = ap.parse_args()

    payload, code = build_manifest(args)
    if code != 0 or payload is None:
        return code

    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.dry_run:
        print(text, end="")
        print("DRY-RUN: manifest not written", file=sys.stderr)
        return 0

    out_path = _resolve(args.out)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp_path, out_path)
    print(f"saved {out_path}")
    print(f"schema={payload['schema_version']} tier={payload['execution_tier']} "
          f"non_formal={payload['non_formal']} git_clean={payload['git_status_clean']} "
          f"files={len(payload['files_sha256'])} missing=0 "
          f"draft_marker={payload['protocol']['draft_marker']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
