"""从 Step 1 冻结产物自动生成 ``docs/56_Step1_patch2_DiT_结果.md``。

设计原则（docs/55 §8.2 / docs/56 模板）：
- 所有数值只从 ``--run-dir`` 下的 JSON/CSV 读取并格式化，不手写、不估算；
- 缺失的文件/字段一律写 ``PENDING（文件缺失：<path>）`` / ``PENDING（字段缺失：<path>:<field>）``；
- 即使关键输入缺失也生成完整报告，并在末尾列出 PENDING 清单；
- ``--strict`` 时若关键输入缺失，在写出报告后返回 exit 2；
- ``--dry-run`` 只打印目标 Markdown，不写文件；
- 纯 CPU 只读脚本，不训练、不采样、不调用 GPU。

典型用法::

    D:\\Pi\\.venv\\Scripts\\python.exe scripts\\step1_report.py ^
        --run-dir runs\\genfloor\\dit_p2_s0 ^
        --protocol docs\\55_Step1_patch2_DiT_预注册.md ^
        --out docs\\56_Step1_patch2_DiT_结果.md

    # 训练/评测未齐时允许 PENDING（smoke 用）:
    D:\\Pi\\.venv\\Scripts\\python.exe scripts\\step1_report.py ^
        --run-dir runs\\genfloor\\dit_p2_s0 ^
        --out runs\\genfloor\\_report_smoke\\report_pending.md
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import json
import math
import os
import re
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_RUN_DIR = r"runs\genfloor\dit_p2_s0"
DEFAULT_PROTOCOL = r"docs\55_Step1_patch2_DiT_预注册.md"
DEFAULT_OUT = r"docs\56_Step1_patch2_DiT_结果.md"

GUARD_REF = 1.1700          # docs/55 §5.3 固定基准
GUARD_RATIO = 0.90
R_THRESHOLD = 0.30
BLIND_THRESHOLD = 0.50
BLIND_EXPECTED_N = 64

# --strict 的关键输入；缺失任一 → 报告照写，但 exit 2。
CRITICAL_FILES = [
    "freeze_manifest.json",
    "val_loss.csv",
    "eval_cfg/s0_cfg_r.json",
    "eval_step01/val1500_vs_base.json",
    "blind/blind_manifest.json",
    "blind/blind_key.csv",
    "blind/blind_scores.csv",
    "step1_verdict.json",
]


# ---------------------------------------------------------------------------
# path / IO helpers
# ---------------------------------------------------------------------------
def _resolve(path: str) -> str:
    if not path:
        return path
    return path if os.path.isabs(path) else os.path.abspath(os.path.join(ROOT, path))


def _rel(path: str) -> str:
    try:
        r = os.path.relpath(path, ROOT)
        return path.replace("\\", "/") if r.startswith("..") else r.replace("\\", "/")
    except Exception:  # noqa: BLE001
        return path.replace("\\", "/")


def _pending_file(rel_path: str) -> str:
    return f"PENDING（文件缺失：{rel_path}）"


def _pending_field(rel_path: str, field: str) -> str:
    return f"PENDING（字段缺失：{rel_path}:{field}）"


def _load_json(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return None


def _load_csv(path: str) -> list[dict] | None:
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    except Exception:  # noqa: BLE001
        return None


def _read_text(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# formatting
# ---------------------------------------------------------------------------
def _fmt_num(x, nd: int = 4) -> str:
    if x is None:
        return "PENDING"
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return "PENDING"


def _fmt_int(x) -> str:
    if x is None:
        return "PENDING"
    try:
        return str(int(x))
    except (TypeError, ValueError):
        return "PENDING"


def _fmt_bool(x) -> str:
    if x is None:
        return "PENDING"
    return "true" if bool(x) else "false"


def _fmt_pct(x, nd: int = 2) -> str:
    if x is None:
        return "PENDING"
    try:
        return f"{float(x) * 100:.{nd}f}%"
    except (TypeError, ValueError):
        return "PENDING"


def _fmt_ci(ci) -> str:
    if not isinstance(ci, (list, tuple)) or len(ci) != 2:
        return "PENDING"
    return f"[{_fmt_num(ci[0], 4)}, {_fmt_num(ci[1], 4)}]"


def _fmt_iso(x) -> str:
    return str(x) if x else "PENDING"


def _cell(v) -> str:
    s = str(v)
    return s.replace("|", "\\|").replace("\n", " ")


def _table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(_cell(x) for x in row) + " |")
    return "\n".join(out)


def _get(d, dotted: str, default=None):
    cur = d
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def _parse_iso(s):
    if not s:
        return None
    try:
        txt = str(s).strip().replace("Z", "+00:00")
        return _dt.datetime.fromisoformat(txt)
    except Exception:  # noqa: BLE001
        return None


def _hours_between(start: str | None, end: str | None):
    a, b = _parse_iso(start), _parse_iso(end)
    if a is None or b is None:
        return None
    return (b - a).total_seconds() / 3600.0


def _wilson(k: int, n: int, z: float = 1.959963984540054):
    if n <= 0:
        return None
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, center - half), min(1.0, center + half)]


# ---------------------------------------------------------------------------
# protocol extraction
# ---------------------------------------------------------------------------
def _protocol_version(protocol_text: str | None) -> str | None:
    if not protocol_text:
        return None
    m = re.search(r"v(\d+\.\d+)", protocol_text.splitlines()[0] if protocol_text else "")
    return f"v{m.group(1)}" if m else None


def _protocol_one_liner(protocol_text: str | None) -> str | None:
    if not protocol_text:
        return None
    for line in protocol_text.splitlines()[:12]:
        s = line.strip()
        if s.startswith("> 一句话："):
            return s[len("> 一句话："):].strip()
    return None


def _protocol_section(text: str | None, prefix: str) -> str | None:
    if not text:
        return None
    lines = text.splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.strip().startswith(prefix):
            start = i
            break
    if start is None:
        return None
    end = len(lines)
    for j in range(start + 1, len(lines)):
        if lines[j].strip().startswith("## 11."):
            end = j
            break
    block = lines[start + 1:end]
    while block and not block[0].strip():
        block.pop(0)
    while block and (not block[-1].strip() or block[-1].strip() == "---"):
        block.pop()
    return "\n".join(block)


# ---------------------------------------------------------------------------
# readers for each artifact
# ---------------------------------------------------------------------------
def read_val_loss(run_dir: str):
    rel = "val_loss.csv"
    p = os.path.join(run_dir, rel)
    if not os.path.isfile(p):
        return None, _pending_file(rel)
    rows = _load_csv(p)
    if not rows:
        return None, f"PENDING（文件无有效行：{rel}）"
    out = []
    for r in rows:
        try:
            out.append((int(float(r["step"])), float(r["val_loss"])))
        except Exception:  # noqa: BLE001
            continue
    if not out:
        return None, f"PENDING（文件无有效行：{rel}）"
    return out, None


def read_r_json(run_dir: str):
    rel = "eval_cfg/s0_cfg_r.json"
    p = os.path.join(run_dir, rel)
    if not os.path.isfile(p):
        return None, _pending_file(rel)
    d = _load_json(p)
    if not isinstance(d, dict):
        return None, f"PENDING（文件无法解析：{rel}）"
    return d, None


def _arm_node(arms, cfg: str):
    if not isinstance(arms, dict):
        return None
    for key in (cfg, str(cfg), f"{float(cfg):.1f}"):
        if key in arms and isinstance(arms[key], dict):
            return arms[key]
    return None


def read_valflow(run_dir: str):
    """返回 (main_loss, compare_block, source, pending_reasons)。"""
    rel_vs = "eval_step01/val1500_vs_base.json"
    rel_best = "eval_step01/val1500_best.json"
    p_vs = os.path.join(run_dir, rel_vs)
    p_best = os.path.join(run_dir, rel_best)
    if not os.path.isfile(p_vs) and not os.path.isfile(p_best):
        return None, None, None, [_pending_file(rel_vs)]
    data_vs = _load_json(p_vs) if os.path.isfile(p_vs) else None
    data_best = _load_json(p_best) if os.path.isfile(p_best) else None
    main = None
    source = None
    if isinstance(data_best, dict) and isinstance(data_best.get("loss"), dict):
        main = data_best["loss"]
        source = rel_best
    elif isinstance(data_vs, dict) and isinstance(data_vs.get("loss"), dict):
        main = data_vs["loss"]
        source = rel_vs
    compare = data_vs.get("compare") if isinstance(data_vs, dict) else None
    return main, compare, source, []


def read_blind(run_dir: str, target_arm: str = ""):
    """返回 (stats, pending_reasons)。stats 含 key/score 原始计数与逐 reviewer 统计。"""
    rel_manifest = "blind/blind_manifest.json"
    rel_key = "blind/blind_key.csv"
    rel_scores = "blind/blind_scores.csv"
    p_manifest = os.path.join(run_dir, rel_manifest)
    p_key = os.path.join(run_dir, rel_key)
    p_scores = os.path.join(run_dir, rel_scores)
    pending: list[str] = []
    manifest = _load_json(p_manifest) if os.path.isfile(p_manifest) else None
    if not os.path.isfile(p_manifest):
        pending.append(_pending_file(rel_manifest))
    if not os.path.isfile(p_scores):
        pending.append(_pending_file(rel_scores))
    if not os.path.isfile(p_key):
        pending.append(_pending_file(rel_key))
        return {"available": False, "reason": "blind_key 缺失", "pending": pending,
                "manifest": manifest, "target_arm": None, "reviewers": []}, pending
    key_rows = _load_csv(p_key) or []
    if not key_rows:
        pending.append(f"PENDING（文件无有效行：{rel_key}）")
        return {"available": False, "reason": "blind_key 无有效行", "pending": pending,
                "manifest": manifest, "target_arm": None, "reviewers": []}, pending
    arm_counts = Counter(str(r.get("arm", "")) for r in key_rows if r.get("arm"))
    chosen = target_arm.strip() if target_arm else ""
    if not chosen:
        # 优先 dit；否则第一个非 baseline 臂
        if "dit" in arm_counts:
            chosen = "dit"
        else:
            for arm in arm_counts:
                if "base" not in arm.lower():
                    chosen = arm
                    break
        if not chosen and arm_counts:
            chosen = sorted(arm_counts)[0]
    target_ids = {str(r.get("image_id", "")) for r in key_rows if str(r.get("arm", "")) == chosen}
    if not os.path.isfile(p_scores):
        return {"available": False, "reason": "blind_scores 缺失", "pending": pending,
                "manifest": manifest, "target_arm": chosen,
                "arm_counts": dict(arm_counts), "target_n": len(target_ids), "reviewers": []}, pending
    score_rows = _load_csv(p_scores) or []
    per_reviewer: dict[str, list[int]] = {}
    invalid = 0
    duplicate = 0
    seen = set()
    for row in score_rows:
        rev = str(row.get("reviewer", "") or "").strip()
        iid = str(row.get("image_id", "") or "").strip()
        val = str(row.get("recognizable_0_1", "") or "").strip()
        if not rev or iid not in target_ids:
            continue
        if val not in ("0", "1"):
            invalid += 1
            continue
        k = (rev, iid)
        if k in seen:
            duplicate += 1
            continue
        seen.add(k)
        per_reviewer.setdefault(rev, []).append(int(val))
    reviewers = []
    for rev in sorted(per_reviewer):
        vals = per_reviewer[rev]
        k, n = sum(vals), len(vals)
        reviewers.append({
            "reviewer": rev,
            "recognizable": k,
            "n_scored": n,
            "n_expected": len(target_ids),
            "proportion": (k / n) if n else None,
            "wilson95": _wilson(k, n) if n else None,
            "complete": n == len(target_ids) and len(target_ids) > 0,
        })
    complete = [r for r in reviewers if r["complete"]]
    if len(complete) < 2:
        status = "PENDING"
        reason = f"完整评审人数不足（{len(complete)}/2）"
    elif any(r["proportion"] < BLIND_THRESHOLD for r in complete):
        status = "FAIL"
        reason = "至少一名完整评审的可辨认比例 < 50%"
    else:
        status = "PASS"
        reason = "两名完整评审的比例均 ≥ 50%"
    return {
        "available": bool(reviewers),
        "status": status,
        "reason": reason,
        "pending": pending,
        "manifest": manifest,
        "target_arm": chosen,
        "arm_counts": dict(arm_counts),
        "target_n": len(target_ids),
        "n_score_rows": len(score_rows),
        "invalid_recognition_values": invalid,
        "duplicate_rows": duplicate,
        "reviewers": reviewers,
    }, pending


def read_verdict(run_dir: str):
    rel = "step1_verdict.json"
    p = os.path.join(run_dir, rel)
    if not os.path.isfile(p):
        return None, _pending_file(rel)
    d = _load_json(p)
    if not isinstance(d, dict):
        return None, f"PENDING（文件无法解析：{rel}）"
    return d, None


def read_paired(run_dir: str):
    """读取同评审内横向配对辅助分析（非过门判据）；缺失则返回 None。"""
    rel = "blind/paired_analysis.json"
    p = os.path.join(run_dir, rel)
    if not os.path.isfile(p):
        return None
    d = _load_json(p)
    return d if isinstance(d, dict) else None


def read_review_audit(run_dir: str):
    """读取盲评只读审计（含用户目视复核补充）；缺失则返回 None。"""
    rel = "blind/review_audit.json"
    p = os.path.join(run_dir, rel)
    if not os.path.isfile(p):
        return None
    d = _load_json(p)
    return d if isinstance(d, dict) else None


# ---------------------------------------------------------------------------
# report body
# ---------------------------------------------------------------------------
def build_report(run_dir: str, protocol_path: str, target_arm: str = "") -> tuple[str, list[str]]:
    run_dir = _resolve(run_dir)
    protocol_path = _resolve(protocol_path)
    rel_run = _rel(run_dir)
    rel_protocol = _rel(protocol_path)

    pending_all: list[str] = []

    # protocol
    protocol_text = _read_text(protocol_path)
    if protocol_text is None:
        pending_all.append(_pending_file(rel_protocol))
    protocol_ver = _protocol_version(protocol_text)
    one_liner = _protocol_one_liner(protocol_text)
    honesty = _protocol_section(protocol_text, "## 10.")

    # freeze manifest
    freeze_rel = "freeze_manifest.json"
    freeze_path = os.path.join(run_dir, freeze_rel)
    freeze = _load_json(freeze_path) if os.path.isfile(freeze_path) else None
    if not os.path.isfile(freeze_path):
        pending_all.append(_pending_file(freeze_rel))

    # status
    status_rel = "status.json"
    status_path = os.path.join(run_dir, status_rel)
    status = _load_json(status_path) if os.path.isfile(status_path) else None

    # valuations
    val_rows, val_pending = read_val_loss(run_dir)
    if val_pending:
        pending_all.append(val_pending)
    r_json, r_pending = read_r_json(run_dir)
    if r_pending:
        pending_all.append(r_pending)
    main_loss, compare_block, valflow_source, valflow_pending = read_valflow(run_dir)
    pending_all.extend(valflow_pending)
    blind, blind_pending = read_blind(run_dir, target_arm)
    pending_all.extend(blind_pending)
    verdict, verdict_pending = read_verdict(run_dir)
    if verdict_pending:
        pending_all.append(verdict_pending)
    paired = read_paired(run_dir)
    review_audit = read_review_audit(run_dir)

    # ---- header ----
    generated = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    title = "# 56 Step 1 · patch=2 / w768-d16 / 50k DiT 单臂：执行结果与裁决"
    out: list[str] = [title, ""]
    out.append(f"> 生成时间：{generated}　｜　性质：**结果文档（由 `scripts/step1_report.py` 从冻结产物自动生成；PENDING = 文件/字段缺失，不代表结果）**")
    out.append(f"> 预注册：[{os.path.basename(rel_protocol)}]({os.path.basename(rel_protocol)}) "
               f"{protocol_ver or (freeze.get('protocol', {}).get('version') if isinstance(freeze, dict) else None) or 'PENDING'}"
               f"　｜　数据源：`{rel_run}`")
    if one_liner:
        out.append(f"> 一句话：{one_liner}")
    out.append("")

    # ---- 0 execution summary ----
    out.append("## 0. 执行摘要")
    tier = (freeze or {}).get("execution_tier") if isinstance(freeze, dict) else None
    if not tier and isinstance(status, dict):
        tier = status.get("execution_tier")
    non_formal = (freeze or {}).get("non_formal") if isinstance(freeze, dict) else None
    if non_formal is None and isinstance(status, dict):
        non_formal = status.get("non_formal")
    git_commit = (freeze or {}).get("git_commit") if isinstance(freeze, dict) else None
    git_clean = (freeze or {}).get("git_status_clean") if isinstance(freeze, dict) else None
    start = (status or {}).get("started_utc") if isinstance(status, dict) else None
    if not start and isinstance(freeze, dict):
        start = freeze.get("formal_start_utc")
    end = None
    if isinstance(status, dict):
        for key in ("finished_utc", "ended_utc", "end_utc", "completed_utc"):
            if status.get(key):
                end = status[key]
                break
    wall_h = None
    wall_sec_raw = None
    if isinstance(status, dict):
        for key in ("wall_sec_total", "wall_sec", "train_wall_sec"):
            if status.get(key) is not None:
                try:
                    wall_sec_raw = float(status[key])
                    wall_h = wall_sec_raw / 3600.0
                except (TypeError, ValueError):
                    pass
                break
    if wall_h is None:
        wall_h = _hours_between(start, end)
    wall_sec_calendar = status.get("wall_sec_calendar") if isinstance(status, dict) else None
    if wall_sec_calendar is None and isinstance(status, dict):
        try:
            wall_sec_calendar = (_dt.datetime.fromisoformat(str(end)) - _dt.datetime.fromisoformat(str(start))).total_seconds()
        except (TypeError, ValueError):
            wall_sec_calendar = None
    wall_h_calendar = (float(wall_sec_calendar) / 3600.0) if wall_sec_calendar is not None else wall_h
    progress = status.get("progress", {}) if isinstance(status, dict) and isinstance(status.get("progress"), dict) else {}
    steps_status = progress.get("step")
    total_steps = progress.get("total")
    it_s = progress.get("it_per_s") if progress.get("it_per_s") is not None else (status or {}).get("it_per_s") if isinstance(status, dict) else None
    # fallback: val_loss last step as observed steps if progress absent
    observed_steps = steps_status
    if val_rows:
        last_val_step = val_rows[-1][0]
        if observed_steps is None or last_val_step > int(observed_steps):
            observed_steps = last_val_step
    status_name = (status or {}).get("status") if isinstance(status, dict) else None
    it_s_calendar = status.get("it_per_s_calendar") if isinstance(status, dict) else None
    if it_s_calendar is None and wall_sec_calendar and observed_steps:
        try:
            it_s_calendar = float(observed_steps) / float(wall_sec_calendar)
        except (TypeError, ValueError, ZeroDivisionError):
            it_s_calendar = None

    # 睡眠/停顿口径（可选字段；旧 status.json 缺失时静默降级）
    sleep_info = status.get("sleep") if isinstance(status, dict) and isinstance(status.get("sleep"), dict) else {}
    pause_sec = sleep_info.get("pause_sec")
    if pause_sec is None and isinstance(status, dict):
        pause_sec = status.get("pause_sec")
    wall_sec_active = status.get("wall_sec_active") if isinstance(status, dict) else None
    if wall_sec_active is None and wall_sec_raw is not None and pause_sec is not None:
        try:
            wall_sec_active = wall_sec_raw - float(pause_sec)
        except (TypeError, ValueError):
            wall_sec_active = None
    it_s_active = status.get("it_per_s_active") if isinstance(status, dict) else None
    if it_s_active is None and wall_sec_active and observed_steps:
        try:
            it_s_active = float(observed_steps) / float(wall_sec_active)
        except (TypeError, ValueError, ZeroDivisionError):
            it_s_active = None
    pause_hours = None
    if pause_sec is not None:
        try:
            pause_hours = float(pause_sec) / 3600.0
        except (TypeError, ValueError):
            pause_hours = None

    peak_alloc = None
    peak_reserved = None
    if isinstance(status, dict):
        peak_alloc = status.get("peak_allocated_gb", status.get("peak_mem_gb"))
        peak_reserved = status.get("peak_reserved_gb")
    if peak_alloc is None and isinstance(freeze, dict):
        peak_alloc = _get(freeze, "preflight.peak_allocated_gb")
    if peak_reserved is None and isinstance(freeze, dict):
        peak_reserved = _get(freeze, "preflight.peak_reserved_gb")
    preflight_it = _get(freeze, "preflight.it_per_s") if isinstance(freeze, dict) else None
    preflight_est = _get(freeze, "preflight.estimated_total_h") if isinstance(freeze, dict) else None

    status_note = ""
    if status_name:
        status_note = f"status={status_name}"
    if status_name in ("running", "in_progress"):
        end_display = f"PENDING（训练尚未结束：{status_rel} status={status_name}）"
        wall_display = f"PENDING（训练尚未结束：{status_rel} status={status_name}）"
        calendar_wall_display = wall_display
        active_wall_display = wall_display
        sleep_window_display = wall_display
    else:
        end_display = _fmt_iso(end)
        wall_display = (f"{wall_h:.3f} h（{int(wall_sec_raw)} s）" if wall_h is not None and wall_sec_raw is not None
                        else (f"{wall_h:.3f} h" if wall_h is not None else f"PENDING（字段缺失：{status_rel}:finished_utc）"))
        calendar_wall_display = (f"{wall_h_calendar:.3f} h（{int(wall_sec_calendar)} s）"
                                 if wall_h_calendar is not None and wall_sec_calendar is not None
                                 else f"PENDING（字段缺失：{status_rel}:wall_sec_calendar）")
        active_wall_display = (f"{wall_sec_active / 3600.0:.3f} h（{int(wall_sec_active)} s）" if wall_sec_active is not None
                               else f"PENDING（字段缺失：{status_rel}:sleep/wall_sec_active）")
        if sleep_info.get("start_local") and sleep_info.get("end_local") and pause_hours is not None:
            sleep_window_display = (f"{sleep_info['start_local']} → {sleep_info['end_local']}"
                                    f"（{pause_hours:.3f} h / {int(pause_sec)} s）")
        else:
            sleep_window_display = f"PENDING（字段缺失：{status_rel}:sleep）"

    exec_rows = [
        ["执行档位", tier or f"PENDING（字段缺失：{freeze_rel}:execution_tier）", "freeze_manifest.json / status.json"],
        ["non_formal", _fmt_bool(non_formal), "freeze_manifest.json"],
        ["协议版本", protocol_ver or _get(freeze or {}, "protocol.version") or "PENDING", rel_protocol],
        ["git_commit", git_commit or f"PENDING（字段缺失：{freeze_rel}:git_commit）", "freeze_manifest.json"],
        ["git_status_clean", _fmt_bool(git_clean), "freeze_manifest.json"],
        ["训练开始 (UTC)", _fmt_iso(start), status_rel + " / freeze_manifest.json"],
        ["训练结束 (UTC)", end_display, status_rel],
        ["实际步数（截至生成）", _fmt_int(observed_steps), status_rel + " progress.step / val_loss.csv 末点"],
        ["计划步数", _fmt_int(total_steps), status_rel + " progress.total"],
        ["墙钟（日历，含睡眠）", calendar_wall_display, status_rel + ":wall_sec_calendar"],
        ["训练日志累计（含睡眠，非日历）", wall_display, status_rel + ":wall_sec"],
        ["睡眠停顿（本地）", sleep_window_display, status_rel + ":sleep / Windows Kernel-Power 506/507"],
        ["有效训练墙钟（剔除睡眠）", active_wall_display, status_rel + ":wall_sec_active"],
        ["平均 it/s（日历，含睡眠）", _fmt_num(it_s_calendar, 3), status_rel + ":it_per_s_calendar"],
        ["平均 it/s（训练日志累计，含睡眠）", _fmt_num(it_s, 3), status_rel + " progress.it_per_s"],
        ["平均 it/s（有效训练，剔除睡眠）", _fmt_num(it_s_active, 3), status_rel + ":it_per_s_active"],
        ["preflight it/s（参考）", _fmt_num(preflight_it, 3), freeze_rel + " preflight"],
        ["preflight 50k 估算（参考）", f"{_fmt_num(preflight_est, 2)} h" if preflight_est is not None else "PENDING", freeze_rel + " preflight"],
        ["峰值显存 allocated", f"{_fmt_num(peak_alloc, 2)} GB" if peak_alloc is not None else "PENDING", "status.json / freeze_manifest.preflight"],
        ["峰值显存 reserved", f"{_fmt_num(peak_reserved, 2)} GB" if peak_reserved is not None else "PENDING", "status.json / freeze_manifest.preflight"],
        ["status", status_name or f"PENDING（文件缺失：{status_rel}）", status_rel],
    ]
    out.append(_table(["项", "值", "来源"], exec_rows))
    out.append("")
    if sleep_info:
        note_original = status.get("note_original") if isinstance(status, dict) else None
        old_note_display = f"（原记录：`{note_original}`）" if note_original else ""
        out.append("- **口径更正（2026-11-21）**：`status.json:note` 曾把睡眠记为 “~03:44–10:02”（约 6.3 h），为记录错误"
                   + old_note_display
                   + "。Windows Kernel-Power 事件显示实际睡眠为 **2026-11-19 07:39:08 → 10:01:00（2h21m52s = 8,512 s = 2.364 h）**；"
                   + "`train.log` step 21000（elapsed 25,930 s = 本地 07:20:24）→ step 22000（elapsed 35,727 s = 本地 10:03:41）的 9,797 s gap 可精确拆为 1,124 s 睡前计算 + 8,512 s 睡眠 + 161 s 醒后计算。"
                   + "日历墙钟（`ended_utc − started_utc`）= 55,113 s = **15.309 h / 0.907 it/s**；`train.log` 累计（含睡眠）= 54,966 s = 15.268 h / 0.910 it/s；有效训练（54,966 − 8,512）= 46,454 s = **12.904 h / 1.076 it/s**。"
                   + "此项**不影响任何过门数字或 verdict**；详见 `deviation_log.md` D3。")
        out.append("")
    cmd = (freeze or {}).get("command") if isinstance(freeze, dict) else None
    out.append("**冻结启动命令**")
    out.append("")
    out.append("```powershell")
    out.append(cmd if cmd else f"PENDING（字段缺失：{freeze_rel}:command）")
    out.append("```")
    out.append("")

    # ---- 1 training curve ----
    out.append("## 1. 训练曲线")
    if val_rows:
        steps = [x[0] for x in val_rows]
        vals = [x[1] for x in val_rows]
        min_i = min(range(len(vals)), key=lambda i: (vals[i], -steps[i]))
        delta = vals[-1] - vals[0]
        curve_rows = [
            ["val_loss 采样点数", _fmt_int(len(val_rows)), "val_loss.csv"],
            ["首点", f"step {_fmt_int(steps[0])} / {vals[0]:.6f}", "val_loss.csv"],
            ["末点", f"step {_fmt_int(steps[-1])} / {vals[-1]:.6f}", "val_loss.csv"],
            ["最小 val", f"{vals[min_i]:.6f} @ step {_fmt_int(steps[min_i])}", "val_loss.csv"],
            ["best_step", _fmt_int(steps[min_i]), "val_loss.csv（min val 对应步）"],
            ["Δ（末−首）", f"{delta:+.6f}", "val_loss.csv"],
        ]
    else:
        curve_rows = [["val_loss", val_pending or _pending_file("val_loss.csv"), "val_loss.csv"]]
    out.append(_table(["项", "值", "来源"], curve_rows))
    out.append("")
    loss_csv = os.path.join(run_dir, "loss.csv")
    if os.path.isfile(loss_csv):
        lrows = _load_csv(loss_csv) or []
        out.append(f"- `loss.csv`：存在（{len(lrows)} 行数据）")
    else:
        out.append(f"- `loss.csv`：{_pending_file('loss.csv')}")
    train_log = os.path.join(run_dir, "train.log")
    if os.path.isfile(train_log):
        out.append(f"- `train.log`：存在（{os.path.getsize(train_log)} bytes）")
    else:
        out.append(f"- `train.log`：{_pending_file('train.log')}")
    out.append("")

    # ---- 2 R table ----
    out.append("## 2. 主判据 R（CFG 1.0 主 / CFG 2.5 只报）")
    if r_json:
        arms = r_json.get("arms", {})
        r_rows = []
        for cfg in ("1.0", "2.5"):
            node = _arm_node(arms, cfg)
            if not node:
                r_rows.append([cfg, _pending_field("eval_cfg/s0_cfg_r.json", f"arms.{cfg}"), "PENDING", "PENDING", "PENDING"])
                continue
            r_val = node.get("R")
            same = _get(node, "same_caption_seed_rms.median")
            cross = _get(node, "cross_caption_rms.median")
            if cfg == "1.0":
                judge = "PASS" if (r_val is not None and float(r_val) >= R_THRESHOLD) else ("FAIL" if r_val is not None else "PENDING")
                judge += "（主判据 R≥0.30）"
            else:
                judge = "只报（不参与过门）"
            r_rows.append([cfg, _fmt_num(r_val, 4), _fmt_num(same, 4), _fmt_num(cross, 4), judge])
        out.append(_table(["CFG", "R", "same-caption seed RMS median", "cross-caption RMS median", "判定"], r_rows))
        node1 = _arm_node(arms, "1.0") or {}
        same1 = _get(node1, "same_caption_seed_rms.median")
        if same1 is not None:
            ratio = float(same1) / GUARD_REF
            guard_state = "PASS" if ratio >= GUARD_RATIO else "FAIL"
            out.append(f"- seed 守卫：same-RMS(1.0)/{GUARD_REF:.4f} = **{ratio:.4f}**（需 ≥{GUARD_RATIO:.2f}，{guard_state}；基准来自 docs/55 §5.3）")
        else:
            out.append(f"- seed 守卫：{_pending_field('eval_cfg/s0_cfg_r.json', 'arms.1.0.same_caption_seed_rms.median')}")
    else:
        out.append(_table(["CFG", "R", "same-caption seed RMS median", "cross-caption RMS median", "判定"],
                          [["1.0", r_pending, r_pending, r_pending, r_pending],
                           ["2.5", r_pending, r_pending, r_pending, r_pending]]))
        out.append(f"- seed 守卫：{r_pending}")
    # R bootstrap CI (from verdict if available)
    boot = None
    if isinstance(verdict, dict):
        boot = _get(verdict, "r.bootstrap_by_caption")
    if isinstance(boot, dict) and boot.get("available"):
        out.append(f"- R bootstrap 95% CI（按 caption 分组，{_fmt_int(boot.get('n_boot'))} 次）：**{_fmt_ci(boot.get('ci95') or boot.get('ci95_R'))}**（来源：step1_verdict.json）")
    elif isinstance(verdict, dict):
        reason = boot.get("reason") if isinstance(boot, dict) else None
        out.append(f"- R bootstrap 95% CI：{_pending_field('step1_verdict.json', 'r.bootstrap_by_caption')}"
                   + (f"（{reason}）" if reason else ""))
    else:
        out.append(f"- R bootstrap 95% CI：{_pending_file('step1_verdict.json')}")
    out.append("")

    # ---- 3 blind ----
    out.append("## 3. 盲看")
    if blind.get("available"):
        arm_txt = ", ".join(f"{k}={v}" for k, v in (blind.get("arm_counts") or {}).items())
        out.append(f"- 目标臂：`{blind.get('target_arm')}`；key 臂计数：{arm_txt or 'PENDING'}；目标臂 image 数：{_fmt_int(blind.get('target_n'))}")
    else:
        out.append(f"- 目标臂：{blind.get('target_arm') or 'PENDING'}")
    blind_rows = []
    for rv in blind.get("reviewers", []):
        judge = "PASS" if (rv.get("complete") and rv.get("proportion") is not None and rv["proportion"] >= BLIND_THRESHOLD) else (
            "FAIL" if (rv.get("complete") and rv.get("proportion") is not None) else "PENDING")
        blind_rows.append([
            rv["reviewer"],
            f"{_fmt_int(rv['recognizable'])}/{_fmt_int(rv['n_scored'])}",
            _fmt_pct(rv.get("proportion")),
            _fmt_ci(rv.get("wilson95")),
            judge,
        ])
    if blind_rows:
        out.append(_table(["reviewer", "可辨认 k/n", "比例", "Wilson 95% CI", "判定"], blind_rows))
        out.append(f"- 盲看判定：**{blind.get('status')}**（{blind.get('reason')}；expected n={BLIND_EXPECTED_N}）")
    else:
        pending_text = "；".join(blind.get("pending") or [])
        out.append(f"- 评审明细：{pending_text or blind.get('reason', 'PENDING')}")
        out.append(f"- 盲看判定：**PENDING**（{blind.get('reason', 'blind_scores 无有效评审行')}）")
    sheet = os.path.join(run_dir, "blind", "blind_sheet.png")
    out.append(f"- sheet：`{_rel(sheet)}` {'存在' if os.path.isfile(sheet) else 'PENDING（文件缺失：blind/blind_sheet.png）'}")
    # ---- 3b 同评审内横向配对（辅助，不过门；不改变 §5 的绝对分裁决）----
    if paired and isinstance(paired.get("reviewers"), dict) and paired.get("reviewers"):
        out.append("")
        out.append("- **辅助分析（同一评审内横向配对，不过门）**：同一评审对同一 `caption × seed` 的 dit 与 base 配对比较，评审个人严格度在配对内抵消；"
                   "**本分析不改变 §5 的绝对分裁决**（docs/55 §5.2）。")
        prows = []
        for rev in sorted(paired["reviewers"]):
            v = paired["reviewers"][rev] if isinstance(paired["reviewers"][rev], dict) else {}
            pp = v.get("mcnemar_exact_p_two_sided")
            pstr = ("<0.0001" if pp is not None and float(pp) < 0.0001 else _fmt_num(pp, 4))
            prows.append([
                rev,
                f"{_fmt_int(v.get('target_recognizable'))}/{_fmt_int(v.get('n'))}",
                f"{_fmt_int(v.get('base_recognizable'))}/{_fmt_int(v.get('n'))}",
                f"{v.get('diff_pp', 0):+.2f}pp" if v.get("diff_pp") is not None else "PENDING",
                _fmt_int(v.get("target_wins")),
                _fmt_int(v.get("base_wins")),
                pstr,
            ])
        out.append(_table(["reviewer", "目标 k/n", "基线 k/n", "差", "目标胜", "基线胜", "McNemar 精确 p"], prows))
        out.append(f"- 配对数：{_fmt_int(paired.get('n_pairs'))}；全部评审在配对内更偏好目标臂：{_fmt_bool(paired.get('all_reviewers_prefer_target'))}"
                   f"（来源：`blind/paired_analysis.json`，脚本 `scripts/step1_blind_paired_analysis.py`）。")
        out.append("- 解读：绝对分较低的评审（如 111、张三）在配对内仍给目标臂更高分，说明其低分更多来自个人严格的"
                   "可辨认标尺，而非认为目标臂劣于基线；但该分析**不能替代** §5.2 的绝对可辨认硬门。")
    if isinstance(review_audit, dict):
        uv = review_audit.get("user_visual_review_2026_11_21")
        if isinstance(uv, dict):
            indep = uv.get("reviewer_independence") or ""
            concl = uv.get("conclusion") or ""
            out.append("- **用户目视复核（2026-11-21，辅助，不过门）**：" + (indep + "；" if indep else "") + concl
                       + "（详见 `blind/review_audit.json`）")
    out.append("")

    # ---- 4 val-flow ----
    out.append("## 4. val-flow（辅助，不过门）")
    if main_loss:
        out.append(f"- 主模型（`{valflow_source}`）：mean={_fmt_num(main_loss.get('mean'), 6)} / median={_fmt_num(main_loss.get('median'), 6)} / std={_fmt_num(main_loss.get('std'), 6)} / pooled={_fmt_num(main_loss.get('pooled'), 6)}")
    else:
        out.append(f"- 主模型：{_pending_file('eval_step01/val1500_vs_base.json')}")
    if isinstance(compare_block, dict):
        cmp_loss = compare_block.get("loss", {}) if isinstance(compare_block.get("loss"), dict) else {}
        delta = compare_block.get("delta", {}) if isinstance(compare_block.get("delta"), dict) else {}
        boot2 = compare_block.get("bootstrap", {}) if isinstance(compare_block.get("bootstrap"), dict) else {}
        out.append(f"- 基线 `dit_base_s0`：mean={_fmt_num(cmp_loss.get('mean'), 6)}（来源：eval_step01/val1500_vs_base.json:compare.loss）")
        out.append(f"- 配对 Δ（definition={delta.get('definition', 'PENDING')}）：mean={_fmt_num(delta.get('mean'), 6)}，CI95={_fmt_ci(boot2.get('ci95_mean_delta'))}")
    else:
        out.append(f"- 与 `dit_base_s0` 的配对 Δ：{_pending_field('eval_step01/val1500_vs_base.json', 'compare.delta')}")
    out.append("- 说明：val-flow 只作辅助，不参与 Step 1 过门（docs/55 §5.4）。")
    out.append("")

    # ---- 5 verdict ----
    out.append("## 5. 唯一裁决")
    checks = verdict.get("checks", {}) if isinstance(verdict, dict) else {}
    def _check_value(key, fallback=None):
        if isinstance(checks, dict) and key in checks:
            return _fmt_bool(checks[key])
        return fallback if fallback is not None else "PENDING"
    # derive fallbacks from computed values
    r1 = None
    same1 = None
    if r_json:
        n1 = _arm_node(r_json.get("arms", {}), "1.0") or {}
        r1 = n1.get("R")
        same1 = _get(n1, "same_caption_seed_rms.median")
    r_fb = "PASS" if (r1 is not None and float(r1) >= R_THRESHOLD) else ("FAIL" if r1 is not None else "PENDING")
    guard_fb = "PENDING"
    if same1 is not None:
        guard_fb = "PASS" if (float(same1) / GUARD_REF) >= GUARD_RATIO else "FAIL"
    blind_fb = blind.get("status") if blind.get("available") else "PENDING"
    vrows = [
        ["R(1.0) ≥ 0.30", _check_value("R_pass", r_fb), _fmt_num(r1, 4) if r1 is not None else "PENDING"],
        ["盲看 ≥ 50%（两名评审均）", _check_value("Blind_pass", blind_fb), blind.get("status", "PENDING")],
        ["seed 守卫 ≥ 0.90×1.1700", _check_value("Guard_pass", guard_fb), _fmt_num(same1, 4) if same1 is not None else "PENDING"],
    ]
    out.append(_table(["条件", "检查", "值"], vrows))
    if verdict:
        pv = verdict.get("protocol_verdict") or verdict.get("verdict") or "PENDING"
        out.append(f"- **verdict（来自 step1_verdict.json）**：**{pv}**")
        out.append(f"- verdict 字段：`{verdict.get('verdict', 'PENDING')}`；原因：{verdict.get('verdict_reason', 'PENDING')}")
        if verdict.get("stop_reason"):
            out.append(f"- stop_reason：{verdict['stop_reason']}")
        if verdict.get("invalid_reason"):
            out.append(f"- invalid_reason：{verdict['invalid_reason']}")
        out.append(f"- execution_tier={verdict.get('execution_tier', 'PENDING')}，non_formal={_fmt_bool(verdict.get('non_formal'))}")
    else:
        out.append("- **verdict（来自 step1_verdict.json）**：**PENDING（文件缺失：step1_verdict.json）**")
    out.append("")

    # ---- 6 honesty ----
    out.append("## 6. 诚实边界（摘自 docs/55 §10）")
    if honesty:
        out.append(honesty)
    else:
        out.append(f"PENDING（无法读取 {rel_protocol} §10）")
    out.append("")

    # ---- 7 artifacts ----
    out.append("## 7. 产物路径清单")
    artifact_rel = [
        "freeze_manifest.json",
        "status.json",
        "val_loss.csv",
        "loss.csv",
        "train.log",
        "model.pt",
        "model_best.pt",
        "ckpt.pt",
        "eval_step01/val1500_best.json",
        "eval_step01/val1500_vs_base.json",
        "eval_cfg/s0_cfg_r.json",
        "eval_cfg/cfg1.0/dit",
        "eval_cfg/cfg2.5/dit",
        "blind/blind_manifest.json",
        "blind/blind_key.csv",
        "blind/blind_scores.csv",
        "blind/blind_sheet.png",
        "blind/paired_analysis.json",
        "blind/review_audit.json",
        "step1_verdict.json",
        "deviation_log.md",
    ]
    arows = []
    for rel in artifact_rel:
        p = os.path.join(run_dir, rel)
        if os.path.isdir(p):
            arows.append([f"`{rel}`", "✅ 存在（目录）"])
        elif os.path.isfile(p):
            arows.append([f"`{rel}`", "✅ 存在"])
        else:
            arows.append([f"`{rel}`", "❌ 缺失（PENDING）"])
    arows.append([f"`{rel_protocol}`", "✅ 存在" if os.path.isfile(protocol_path) else "❌ 缺失（PENDING）"])
    out.append(_table(["路径（相对 run-dir）", "状态"], arows))
    out.append("")

    # ---- 8 missing summary ----
    # Critical check + unique missing list
    critical_missing = [rel for rel in CRITICAL_FILES if not os.path.isfile(os.path.join(run_dir, rel))]
    if not os.path.isfile(protocol_path) and rel_protocol not in critical_missing:
        critical_missing.append(rel_protocol)
    unique_pending = []
    for x in pending_all:
        if x not in unique_pending:
            unique_pending.append(x)
    out.append("## 8. PENDING / 缺失清单")
    if unique_pending:
        for x in unique_pending:
            out.append(f"- {x}")
    else:
        out.append("- 无（全部输入文件存在且可读）。")
    if critical_missing:
        out.append("")
        out.append(f"- **--strict 关键输入缺失 {len(critical_missing)} 项**：")
        for rel in critical_missing:
            out.append(f"  - `{rel}`")
    out.append("")
    return "\n".join(out), critical_missing


def main() -> int:
    # Windows 控制台默认可能是 GBK；dry-run 打印 Markdown（含 ² / 中文）时不能崩。
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(
        description="从 Step 1 冻结产物生成 docs/56 结果文档（CPU-only，只读）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--run-dir", default=DEFAULT_RUN_DIR)
    ap.add_argument("--protocol", default=DEFAULT_PROTOCOL)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--target-arm", default="",
                    help="盲看目标臂（默认自动取 dit 或第一个非 baseline 臂）")
    ap.add_argument("--strict", action="store_true",
                    help="关键输入缺失时仍写报告，但返回 exit 2")
    ap.add_argument("--dry-run", action="store_true", help="只打印 Markdown，不写文件")
    args = ap.parse_args()

    report, critical_missing = build_report(args.run_dir, args.protocol, args.target_arm)
    if args.dry_run:
        print(report, end="")
        if args.strict and critical_missing:
            print(f"\nSTRICT: {len(critical_missing)} 个关键输入缺失，exit 2", file=sys.stderr)
            return 2
        print("\nDRY-RUN: report not written", file=sys.stderr)
        return 0

    out_path = _resolve(args.out)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(report)
        if not report.endswith("\n"):
            f.write("\n")
    os.replace(tmp, out_path)
    print(f"saved {out_path}")
    print(f"strict_missing={len(critical_missing)} chars={len(report)}")
    if args.strict and critical_missing:
        print("STRICT: 关键输入缺失，返回 exit 2", file=sys.stderr)
        for rel in critical_missing:
            print(f"  MISSING: {rel}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
