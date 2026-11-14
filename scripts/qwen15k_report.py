#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""qwen15k 训练结果汇总 / 绘图 / 2x2x2 主效应分析。

用法（在 D:\\Pi 下）：
    D:\\Pi\\.venv\\Scripts\\python.exe scripts\\qwen15k_report.py
    D:\\Pi\\.venv\\Scripts\\python.exe scripts\\qwen15k_report.py --root runs\\_qwen15k --out runs\\_qwen15k\\report

产物（默认写到 runs\\_qwen15k\\report\\）：
    summary.json        机器可读汇总（schema_version=1）
    summary.md          中文汇总表（含 v≡0 / shared-cov Gaussian 基线说明）
    val_scan.png        早停扫描 val 曲线（step/1000 vs val_loss，标 best 点，y=2.0 与 y=1.2366 参考线）
    val_ablation.png    2x2x2 消融 8 条 val 曲线（颜色=pos / 线型=op / 标记=geo，带两条基线）
    val_ext20.png       20k 稳定子集复核 5 条 val 曲线（scan ref 粗蓝线 + abl20_* 编码）
    ablation_effects.md 10k 2x2x2 主效应/交互/塌陷·退化清单（含 stable_subset）
    ext20_effects.md    20k 稳定子集复核的模块效应（pos/geo/op）

设计要点：
- 只读取 runs 下的训练产物，不写 runs 下除 report 之外的任何文件；
- 缺失 / 未完成的 run 一律标 pending，不抛异常；
- 不使用 pandas，只依赖 numpy + matplotlib(Agg) + 标准库。
"""
from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# --------------------------------------------------------------------------- #
# 常量与 run 规格
# --------------------------------------------------------------------------- #
DEFAULT_ROOT = Path(r"D:\Pi\runs\_qwen15k")
VZERO_REF = 2.0
# reference_gauss.json 不存在时的兜底值（与 2026-11-13 的参考文件一致）
DEFAULT_GAUSS_VAL = 1.2366183137893676
DEFAULT_GAUSS_TRAIN = 1.2326936616897584
SCHEMA_VERSION = 1

# 中文图注需要中文字体；优先 Windows 自带字体。
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


@dataclass(frozen=True)
class RunSpec:
    name: str
    group: str          # "scan" | "ablation"
    arm: str
    v2_pos: str         # none | fourier
    v2_op_mode: str     # legacy | bounded
    v2_geo_cap: bool
    steps: int
    width: int | None = None
    alias: str | None = None


RUN_SPECS: list[RunSpec] = [
    # 早停扫描：20k cosine，每 1k 记录 val
    RunSpec("scan_pi_op_20k", "scan", "pi_v2a", "none", "bounded", False, 20000, 560, "π_op(bounded)"),
    RunSpec("scan_dit_ref_20k", "scan", "dit", "none", "legacy", False, 20000, 576, "DiT_ref(w576)"),
    # 2x2x2 全消融：10k 步，seed=0
    RunSpec("abl_p0_o0_g0", "ablation", "pi_v2a", "none", "legacy", False, 10000),
    RunSpec("abl_p0_o0_g1", "ablation", "pi_v2a", "none", "legacy", True, 10000),
    RunSpec("abl_p0_o1_g0", "ablation", "pi_v2a", "none", "bounded", False, 10000),
    RunSpec("abl_p0_o1_g1", "ablation", "pi_v2a", "none", "bounded", True, 10000),
    RunSpec("abl_p1_o0_g0", "ablation", "pi_v2a", "fourier", "legacy", False, 10000),
    RunSpec("abl_p1_o0_g1", "ablation", "pi_v2a", "fourier", "legacy", True, 10000),
    RunSpec("abl_p1_o1_g0", "ablation", "pi_v2a", "fourier", "bounded", False, 10000),
    RunSpec("abl_p1_o1_g1", "ablation", "pi_v2a", "fourier", "bounded", True, 10000),
]

# 20k 稳定子集复核：10k 全消融之后的扩展（单 seed，20k cosine）
EXT20_REF_NAME = "scan_pi_op_20k"  # 直接复用 scan 的 pi_op(bounded) 20k run
EXT20_SPECS: list[RunSpec] = [
    RunSpec("scan_pi_op_20k", "ext20", "pi_v2a", "none", "bounded", False, 20000, 560, "π_op(bounded)"),
    RunSpec("abl20_p0_o0_g1", "ext20", "pi_v2a", "none", "legacy", True, 20000),
    RunSpec("abl20_p0_o1_g1", "ext20", "pi_v2a", "none", "bounded", True, 20000),
    RunSpec("abl20_p1_o1_g0", "ext20", "pi_v2a", "fourier", "bounded", False, 20000),
    RunSpec("abl20_p1_o1_g1", "ext20", "pi_v2a", "fourier", "bounded", True, 20000),
]
EXT20_NAMES = [s.name for s in EXT20_SPECS]
# ext20 cell -> 10k 同配置 cell（用于 summary.md 的 Δ vs 10k）
EXT20_10K_CELL = {
    "scan_pi_op_20k": "abl_p0_o1_g0",
    "abl20_p0_o0_g1": "abl_p0_o0_g1",
    "abl20_p0_o1_g1": "abl_p0_o1_g1",
    "abl20_p1_o1_g0": "abl_p1_o1_g0",
    "abl20_p1_o1_g1": "abl_p1_o1_g1",
}

SPEC_BY_NAME = {s.name: s for s in [*RUN_SPECS, *EXT20_SPECS]}
SCAN_NAMES = [s.name for s in RUN_SPECS if s.group == "scan"]
ABLATION_NAMES = [s.name for s in RUN_SPECS if s.group == "ablation"]

# 图的编码约定（题目要求）
POS_COLORS = {"none": "#1f77b4", "fourier": "#d62728"}   # 蓝 / 红
OP_LINESTYLES = {"legacy": "-", "bounded": "--"}          # 实线 / 虚线
GEO_MARKERS = {"off": "o", "cap": "s"}                    # 圆点 / 方点


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def is_finite(x) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def fmt_num(x, nd: int = 4) -> str:
    """markdown 数值格式化：None/NaN → —/NaN。"""
    if x is None:
        return "—"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "—"
    if math.isnan(v):
        return "NaN"
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return f"{v:.{nd}f}"


def fmt_geo(v: bool) -> str:
    return "cap" if v else "off"


def fmt_signed(x, nd: int = 4) -> str:
    if not is_finite(x):
        return "—"
    return f"{float(x):+.{nd}f}"


def fmt_pct(x, nd: int = 2) -> str:
    if not is_finite(x):
        return "—"
    return f"{float(x):+.{nd}f}%"


def _step_display(step, steps) -> str:
    """best_step 显示；等于预算步数时标 ⚠️（仍在降、预算被截断）。"""
    if step is None:
        return "—"
    s = str(int(step))
    return s + " ⚠️" if steps is not None and int(step) == int(steps) else s


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def json_safe(obj):
    """递归把 numpy 标量 / NaN / inf 变成 JSON 合法值。"""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        obj = float(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


# --------------------------------------------------------------------------- #
# CSV / console 解析（全部容错，训练中半截文件也不崩）
# --------------------------------------------------------------------------- #
def read_text_auto(path: Path) -> str:
    """读文本文件，自动识别 UTF-8 / UTF-16（Tee-Object 在 Windows PowerShell 下常写 UTF-16LE）/ GBK。"""
    if not path.exists():
        return ""
    try:
        data = path.read_bytes()
    except OSError:
        return ""
    if not data:
        return ""
    if data.startswith(b"\xff\xfe") or data.startswith(b"\xfe\xff"):
        try:
            return data.decode("utf-16")
        except UnicodeDecodeError:
            pass
    if data.startswith(b"\xef\xbb\xbf"):
        return data.decode("utf-8-sig", errors="replace")
    # 无 BOM 的 UTF-16：ASCII 文本的高/低字节为 0
    if len(data) >= 2 and (data[0] == 0 or data[1] == 0):
        enc = "utf-16-be" if data[0] == 0 else "utf-16-le"
        try:
            return data.decode(enc, errors="replace")
        except UnicodeDecodeError:
            pass
    for enc in ("utf-8", "gbk", "cp936"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def load_reference(root: Path) -> dict:
    """读取 <root>/reference_gauss.json；缺失/坏文件时用 2026-11-13 的默认值兜底。"""
    path = root / "reference_gauss.json"
    ref = {
        "source": "fallback",
        "path": str(path),
        "v_zero_analytic": VZERO_REF,
        "gauss_shared_cov_val": DEFAULT_GAUSS_VAL,
        "gauss_shared_cov_train_subset": DEFAULT_GAUSS_TRAIN,
        "note": "reference_gauss.json 不存在或不可读，使用内置默认值",
    }
    if not path.exists():
        return ref
    text = read_text_auto(path)
    if not text:
        return ref
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        ref["note"] = "reference_gauss.json 解析失败，使用内置默认值"
        return ref
    for key in ("v_zero_analytic", "gauss_shared_cov_val", "gauss_shared_cov_train_subset"):
        val = data.get(key)
        if is_finite(val):
            ref[key] = float(val)
    ref["source"] = "reference_gauss.json"
    ref["note"] = str(data.get("note", ""))
    return ref


def read_series(path: Path, value_col: str) -> list[tuple[int, float]]:
    """读 step,<value> 两列 CSV；跳过坏行/半截行，按 step 去重（保留最后一条）。"""
    if not path.exists():
        return []
    text = read_text_auto(path)
    if not text:
        return []
    rows: dict[int, float] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        parts = [p.strip() for p in s.split(",")]
        if len(parts) < 2:
            continue
        try:
            step = int(float(parts[0]))
            val = float(parts[1])
        except (ValueError, TypeError):
            continue  # 表头或半截行
        rows[step] = val
    return sorted(rows.items())


def parse_console_config(path: Path) -> tuple[dict, str | None]:
    """从 train_console.log 找第一行含 arm= 且 v2_pos= 的配置行并解析。"""
    if not path.exists():
        return {}, None
    text = read_text_auto(path)
    if not text:
        return {}, None
    for line in text.splitlines()[:200]:
        if "arm=" not in line or "v2_pos=" not in line:
            continue
        cfg: dict = {}
        for key in ("arm", "v2_pos", "v2_op_mode"):
            m = re.search(rf"(?<![\w.]){key}=([^\s,]+)", line)
            if m:
                cfg[key] = m.group(1).strip()
        m = re.search(r"v2_geo_cap=([^\s,]+)", line)
        if m:
            cfg["v2_geo_cap"] = m.group(1).lower() in ("true", "1", "yes")
        m = re.search(r"params=([\d.]+)M", line)
        if m:
            cfg["params_m"] = float(m.group(1))
        m = re.search(r"\bw(\d+)\b", line)
        if m:
            cfg["width"] = int(m.group(1))
        return cfg, line
    return {}, None


def parse_console_losses(path: Path) -> list[tuple[int, float]]:
    """解析 train_console.log 中 'step N/M loss X' 日志行（X 是最近 log_every 步窗口均值）。

    训练脚本只在结束时写 loss.csv；训练中用它作为塌陷检测的近似输入。
    """
    text = read_text_auto(path)
    if not text:
        return []
    out: list[tuple[int, float]] = []
    pat = re.compile(r"^\s*step\s+(\d+)/\d+\s+loss\s+([0-9.]+)")
    for line in text.splitlines():
        m = pat.match(line)
        if not m:
            continue
        try:
            out.append((int(m.group(1)), float(m.group(2))))
        except ValueError:
            continue
    return out


# --------------------------------------------------------------------------- #
# 单 run 分析
# --------------------------------------------------------------------------- #
def analyze_run(root: Path, spec: RunSpec) -> tuple[dict, dict]:
    """返回 (公开记录, 原始序列)。缺失/不完整不抛异常，status=pending。"""
    d = root / spec.name
    dir_exists = d.is_dir()
    files = {
        "train_console": (d / "train_console.log").exists(),
        "loss_csv": (d / "loss.csv").exists(),
        "val_loss_csv": (d / "val_loss.csv").exists(),
        "model_pt": (d / "model.pt").exists(),
        "model_best_pt": (d / "model_best.pt").exists(),
        "ckpt_pt": (d / "ckpt.pt").exists(),
    }
    parsed, console_line = parse_console_config(d / "train_console.log")
    val_rows = read_series(d / "val_loss.csv", "val_loss")
    loss_rows = read_series(d / "loss.csv", "loss")
    console_losses = parse_console_losses(d / "train_console.log")

    # ---- 配置：优先 console；缺失字段退回目录约定 ----
    cfg = {
        "arm": parsed.get("arm", spec.arm),
        "v2_pos": parsed.get("v2_pos", spec.v2_pos),
        "v2_op_mode": parsed.get("v2_op_mode", spec.v2_op_mode),
        "v2_geo_cap": bool(parsed.get("v2_geo_cap", spec.v2_geo_cap)),
        "width": parsed.get("width", spec.width),
        "params_m": parsed.get("params_m"),
    }
    parsed_keys = set(parsed) & {"arm", "v2_pos", "v2_op_mode", "v2_geo_cap"}
    if not parsed:
        config_source = "目录约定（train_console.log 缺失）"
    elif len(parsed_keys) < 4:
        config_source = "train_console.log+目录约定"
    else:
        config_source = "train_console.log"

    rec: dict = {
        "run": spec.name,
        "alias": spec.alias,
        "group": spec.group,
        "status": "pending",
        "pending_reasons": [],
        "dir_exists": dir_exists,
        "config": cfg,
        "config_source": config_source,
        # 扁平字段便于外部脚本直接读（与 config 内容一致）
        "arm": cfg["arm"],
        "v2_pos": cfg["v2_pos"],
        "v2_op_mode": cfg["v2_op_mode"],
        "v2_geo_cap": cfg["v2_geo_cap"],
        "expected": {
            "arm": spec.arm,
            "v2_pos": spec.v2_pos,
            "v2_op_mode": spec.v2_op_mode,
            "v2_geo_cap": spec.v2_geo_cap,
            "steps": spec.steps,
            "width": spec.width,
        },
        "files": files,
        "best_val": None,
        "best_step": None,
        "final_val": None,
        "final_step": None,
        "train_last200": None,
        "train_last200_source": None,
        "train_window": 0,
        "console_last_loss": None,
        "console_last_loss_step": None,
        "console_collapse_signal": False,
        "console_collapse_reason": None,
        "n_train_points": len(loss_rows),
        "n_val_points": len(val_rows),
        "n_val_finite": 0,
        "val_has_nan": False,
        "train_has_nan": any(not is_finite(v) for _, v in loss_rows),
        "collapse": False,
        "collapse_reasons": [],
        "degenerate": False,
        "degenerate_reasons": [],
    }

    # ---- val 指标 ----
    finite_val = [(s, v) for s, v in val_rows if is_finite(v)]
    rec["n_val_finite"] = len(finite_val)
    rec["val_has_nan"] = any(not is_finite(v) for _, v in val_rows)
    if finite_val:
        best_step, best_val = min(finite_val, key=lambda t: t[1])
        rec["best_val"] = float(best_val)
        rec["best_step"] = int(best_step)
    if val_rows:
        rec["final_step"] = int(val_rows[-1][0])
        rec["final_val"] = float(val_rows[-1][1])  # 可能是 NaN（JSON 序列化时转 null）

    # ---- train 指标（最后 200 个记录点；不足 200 用全部）----
    if loss_rows:
        window = loss_rows[-200:]
        rec["train_window"] = len(window)
        finite_loss = [v for _, v in window if is_finite(v)]
        if finite_loss:
            rec["train_last200"] = float(np.mean(finite_loss))
            rec["train_last200_source"] = "loss.csv"
    if console_losses:
        rec["console_last_loss_step"] = int(console_losses[-1][0])
        rec["console_last_loss"] = float(console_losses[-1][1])
        recent = console_losses[-5:]
        last_step = int(console_losses[-1][0])
        enough_progress = last_step >= max(2000, int(spec.steps * 0.2))
        n_high = sum(1 for _, v in recent if is_finite(v) and v > 1.9)
        if enough_progress and len(recent) >= 2 and n_high >= max(2, len(recent) // 2) and recent[-1][1] > 1.9:
            rec["console_collapse_signal"] = True
            rec["console_collapse_reason"] = (
                f"console 最近 {len(recent)} 条 step 日志中 {n_high} 条 loss>1.9"
                f"（最新 {recent[-1][1]:.4f} @{last_step}；loss.csv 未生成）")
        else:
            rec["console_collapse_signal"] = False
            rec["console_collapse_reason"] = None
    train_complete = bool(files["loss_csv"] and loss_rows and loss_rows[-1][0] >= spec.steps)

    # ---- 塌陷判据：末200 train mean > 1.9 或 val 出现 NaN/inf ----
    # 训练中 loss.csv 尚未生成时，用 console 近期日志作为保守 fallback（窗口均值，近似）。
    collapse_train_loss = rec["train_last200"]
    collapse_train_source = "loss.csv" if collapse_train_loss is not None else None
    if collapse_train_loss is None and rec["console_collapse_signal"]:
        collapse_train_loss = rec["console_last_loss"]
        collapse_train_source = "train_console.log"
    if collapse_train_loss is not None and collapse_train_loss > 1.9:
        if collapse_train_source == "loss.csv":
            rec["collapse_reasons"].append(f"末200步 train loss 均值 {collapse_train_loss:.4f} > 1.9")
        else:
            rec["collapse_reasons"].append(rec["console_collapse_reason"] or
                                           f"console 最新 step loss {collapse_train_loss:.4f} > 1.9")
    if rec["val_has_nan"]:
        rec["collapse_reasons"].append("val_loss 出现 NaN/inf")
    if rec["train_has_nan"] and rec["train_last200"] is None:
        rec["collapse_reasons"].append("loss.csv 出现 NaN/inf 且无法计算末200均值")
    rec["collapse"] = bool(rec["collapse_reasons"])

    # ---- 退化判据：collapse 或 best_val > 1.9（best_val 接近 v≡0=2.0 视为退化） ----
    if rec["collapse"]:
        rec["degenerate_reasons"].append("collapse==True：" + "；".join(rec["collapse_reasons"]))
    if train_complete and rec["best_val"] is not None and rec["best_val"] > 1.9:
        rec["degenerate_reasons"].append(
            f"best_val {rec['best_val']:.4f} > 1.9，val 全程接近 v≡0")
    rec["degenerate"] = bool(rec["degenerate_reasons"])

    # ---- pending 判定 ----
    reasons: list[str] = []
    if not dir_exists:
        reasons.append("run 目录不存在")
    else:
        if not files["train_console"]:
            reasons.append("train_console.log 缺失")
        elif console_line is None:
            reasons.append("train_console.log 未找到含 arm=/v2_pos= 的配置行")
        if not files["val_loss_csv"]:
            reasons.append("val_loss.csv 缺失")
        elif not val_rows:
            reasons.append("val_loss.csv 无有效数据行")
        elif rec["n_val_finite"] == 0:
            reasons.append("val_loss 全为 NaN/inf")
        if not files["loss_csv"]:
            reasons.append("loss.csv 缺失（训练未结束或未写出）")
        elif not loss_rows:
            reasons.append("loss.csv 无有效数据行")
        else:
            last_train_step = loss_rows[-1][0]
            if last_train_step < spec.steps:
                reasons.append(f"训练未达预期步数（{last_train_step}/{spec.steps}）")
        # 配置与目录约定不一致（防止跑错配置）
        mismatches: list[str] = []
        checks = (
            ("arm", "arm"),
            ("v2_pos", "v2_pos"),
            ("v2_op_mode", "v2_op_mode"),
            ("v2_geo_cap", "v2_geo_cap"),
        )
        for key, attr in checks:
            if key in parsed and parsed[key] != getattr(spec, attr):
                mismatches.append(f"{key}={parsed[key]!r}≠{getattr(spec, attr)!r}")
        if "width" in parsed and spec.width is not None and parsed["width"] != spec.width:
            mismatches.append(f"width={parsed['width']}≠{spec.width}")
        if mismatches:
            reasons.append("配置与目录约定不一致：" + "，".join(mismatches))
        if loss_rows and loss_rows[-1][0] >= spec.steps:
            if not files["model_pt"]:
                reasons.append("model.pt 缺失（训练应已结束）")
    rec["pending_reasons"] = reasons
    rec["status"] = "ok" if not reasons else "pending"

    raw = {"val": val_rows, "loss": loss_rows}
    return rec, raw


# --------------------------------------------------------------------------- #
# 绘图
# --------------------------------------------------------------------------- #
def _empty_note(ax, lines: list[str]) -> None:
    ax.text(0.5, 0.52, "pending\n" + "\n".join(lines),
            transform=ax.transAxes, ha="center", va="center",
            fontsize=9, color="#555555",
            bbox=dict(boxstyle="round,pad=0.5", fc="#f4f4f4", ec="#cccccc", alpha=0.9))


def _apply_baseline_ylim(ax, values: list[float], reference: dict) -> None:
    """让两条参考基线（v≡0 与 Gaussian）始终在可视范围内。"""
    gauss = float(reference["gauss_shared_cov_val"])
    all_vals = list(values) + [VZERO_REF, gauss]
    lo, hi = min(all_vals), max(all_vals)
    pad = max((hi - lo) * 0.06, 0.02)
    ax.set_ylim(lo - pad, hi + pad)


def plot_val_scan(records: dict[str, dict], raw: dict[str, dict], reference: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=160)
    colors = {"scan_pi_op_20k": "#1f77b4", "scan_dit_ref_20k": "#7f7f7f"}
    plotted: list[str] = []
    missing: list[str] = []
    all_vals: list[float] = []
    for name in SCAN_NAMES:
        color = colors[name]
        alias = SPEC_BY_NAME[name].alias or name
        label = f"{alias} [{name}]"
        rec = records[name]
        val = [(s, v) for s, v in raw[name]["val"] if is_finite(v)]
        if val:
            steps = [s / 1000.0 for s, _ in val]
            vals = [v for _, v in val]
            all_vals.extend(vals)
            ax.plot(steps, vals, marker="o", ms=3.5, lw=1.8, color=color, label=label)
            plotted.append(name)
            if rec["best_val"] is not None and rec["best_step"] is not None:
                bx = rec["best_step"] / 1000.0
                by = rec["best_val"]
                ax.plot([bx], [by], marker="*", ms=14, ls="None", color=color,
                        mec="black", mew=0.4, zorder=6)
                ax.annotate(f"best {by:.4f} @ {bx:.0f}k", (bx, by),
                            textcoords="offset points", xytext=(7, 7),
                            fontsize=7, color=color)
        else:
            missing.append(name)
    gauss_val = float(reference["gauss_shared_cov_val"])
    ax.axhline(gauss_val, color="#7f7f7f", ls=":", lw=1.2,
               label=f"shared-cov Gaussian ({gauss_val:.3f})")
    ax.axhline(VZERO_REF, color="k", ls="--", lw=1, label="v≡0 reference (2.0)")
    ax.set_xlabel("training step (k)")
    ax.set_ylabel("val flow loss (lower is better)")
    if plotted:
        ax.set_title("qwen15k early-stop scan: val loss (20k cosine)")
    else:
        ax.set_title("qwen15k early-stop scan: val loss (pending)")
        _empty_note(ax, ["no val data yet", "missing: " + ", ".join(missing)])
    ax.set_xlim(0, 20)
    _apply_baseline_ylim(ax, all_vals, reference)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.2, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_val_ablation(records: dict[str, dict], raw: dict[str, dict], reference: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 4.8), dpi=160)
    plotted = 0
    missing: list[str] = []
    all_vals: list[float] = []
    for name in ABLATION_NAMES:
        rec = records[name]
        cfg = rec["config"]
        pos = cfg["v2_pos"] if cfg["v2_pos"] in POS_COLORS else "none"
        op = cfg["v2_op_mode"] if cfg["v2_op_mode"] in OP_LINESTYLES else "legacy"
        geo = "cap" if cfg["v2_geo_cap"] else "off"
        val = [(s, v) for s, v in raw[name]["val"] if is_finite(v)]
        if not val:
            missing.append(name)
            continue
        all_vals.extend(v for _, v in val)
        label = f"{name}  [pos={pos}, op={op}, geo={geo}]"
        ax.plot([s / 1000.0 for s, _ in val], [v for _, v in val],
                color=POS_COLORS[pos], ls=OP_LINESTYLES[op], marker=GEO_MARKERS[geo],
                ms=3.2, lw=1.5, alpha=0.9, label=label)
        plotted += 1
    gauss_val = float(reference["gauss_shared_cov_val"])
    ax.axhline(gauss_val, color="#7f7f7f", ls=":", lw=1.2,
               label=f"shared-cov Gaussian ({gauss_val:.3f})")
    ax.axhline(VZERO_REF, color="k", ls="--", lw=1, label="v≡0 reference (2.0)")
    ax.set_xlabel("training step (k)")
    ax.set_ylabel("val flow loss (lower is better)")
    if plotted:
        ax.set_title("qwen15k 2×2×2 ablation: val curves\n"
                     "color=pos (blue none / red fourier) · linestyle=op (solid legacy / dashed bounded) · "
                     "marker=geo (circle off / square cap)",
                     fontsize=9.5)
    else:
        ax.set_title("qwen15k 2×2×2 ablation: val curves (pending)")
        _empty_note(ax, ["no val data yet", f"missing: {len(missing)}/8 ablation runs"])
    ax.set_xlim(0, 10)
    _apply_baseline_ylim(ax, all_vals, reference)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.0, ncol=2, loc="best", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_val_ext20(records: dict[str, dict], raw: dict[str, dict], reference: dict, out_path: Path) -> None:
    """20k 稳定子集复核：scan_pi_op_20k 用粗蓝线，其余 abl20_* 按 pos/op/geo 编码。"""
    fig, ax = plt.subplots(figsize=(8.4, 4.8), dpi=160)
    plotted = 0
    missing: list[str] = []
    all_vals: list[float] = []
    for name in EXT20_NAMES:
        rec = records[name]
        val = [(s, v) for s, v in raw[name]["val"] if is_finite(v)]
        if not val:
            missing.append(name)
            continue
        all_vals.extend(v for _, v in val)
        if name == EXT20_REF_NAME:
            ax.plot([s / 1000.0 for s, _ in val], [v for _, v in val],
                    color="#1f77b4", lw=2.8, marker="o", ms=3.8, zorder=5,
                    label=f"π_op(bounded) [{name}] (20k ref)")
        else:
            cfg = rec["config"]
            pos = cfg["v2_pos"] if cfg["v2_pos"] in POS_COLORS else "none"
            op = cfg["v2_op_mode"] if cfg["v2_op_mode"] in OP_LINESTYLES else "legacy"
            geo = "cap" if cfg["v2_geo_cap"] else "off"
            ax.plot([s / 1000.0 for s, _ in val], [v for _, v in val],
                    color=POS_COLORS[pos], ls=OP_LINESTYLES[op], marker=GEO_MARKERS[geo],
                    ms=3.2, lw=1.6, alpha=0.9,
                    label=f"{name}  [pos={pos}, op={op}, geo={geo}]")
        plotted += 1
    gauss_val = float(reference["gauss_shared_cov_val"])
    ax.axhline(gauss_val, color="#7f7f7f", ls=":", lw=1.2,
               label=f"shared-cov Gaussian ({gauss_val:.3f})")
    ax.axhline(VZERO_REF, color="k", ls="--", lw=1, label="v≡0 reference (2.0)")
    ax.set_xlabel("training step (k)")
    ax.set_ylabel("val flow loss (lower is better)")
    if plotted:
        ax.set_title("qwen15k 20k stable-subset recheck: val curves\n"
                     "thick blue=scan reference · color=pos · linestyle=op · marker=geo",
                     fontsize=9.5)
    else:
        ax.set_title("qwen15k 20k stable-subset recheck: val curves (pending)")
        _empty_note(ax, ["no val data yet", f"missing: {len(missing)}/5 ext20 runs"])
    ax.set_xlim(0, 20)
    _apply_baseline_ylim(ax, all_vals, reference)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.3, ncol=2, loc="best", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 2x2x2 主效应 / 交互
# --------------------------------------------------------------------------- #
REFERENCE_CELL = "abl_p0_o0_g0"


def compute_ablation_effects(records: dict[str, dict]) -> dict:
    values = {n: records[n]["best_val"] for n in ABLATION_NAMES}
    ok_names = [n for n in ABLATION_NAMES if records[n]["status"] == "ok" and is_finite(values[n])]
    missing = [n for n in ABLATION_NAMES if n not in ok_names]
    complete = len(ok_names) == len(ABLATION_NAMES)
    ref_val = records[REFERENCE_CELL]["best_val"] if is_finite(records[REFERENCE_CELL]["best_val"]) else None
    ref_val = float(ref_val) if ref_val is not None else None

    def _delta_pct(val) -> tuple[float | None, float | None]:
        if ref_val is None or not is_finite(val) or abs(ref_val) < 1e-12:
            return None, None
        delta = float(val) - ref_val
        return round(delta, 6), round(delta / ref_val * 100.0, 4)

    cells: dict[str, dict] = {}
    for n in ABLATION_NAMES:
        rec = records[n]
        step = rec["best_step"]
        steps = SPEC_BY_NAME[n].steps
        delta, pct = _delta_pct(values[n])
        cells[n] = {
            "best_val": float(values[n]) if is_finite(values[n]) else None,
            "best_step": int(step) if step is not None else None,
            "steps": steps,
            "budget_truncated": (step is not None and int(step) == steps),
            "delta_vs_reference_cell": delta,
            "delta_pct_vs_reference_cell": pct,
            "status": rec["status"],
            "collapse": bool(rec["collapse"]),
            "collapse_reasons": list(rec["collapse_reasons"]),
            "degenerate": bool(rec["degenerate"]),
            "degenerate_reasons": list(rec["degenerate_reasons"]),
            "train_last200": rec["train_last200"],
            "train_last200_source": rec["train_last200_source"],
            "console_last_loss": rec["console_last_loss"],
            "console_last_loss_step": rec["console_last_loss_step"],
            "console_collapse_signal": rec.get("console_collapse_signal", False),
            "console_collapse_reason": rec.get("console_collapse_reason"),
        }

    collapse_cells = [cells[n] | {"run": n} for n in ABLATION_NAMES if records[n]["collapse"]]
    degenerate_cells = [cells[n] | {"run": n} for n in ABLATION_NAMES if records[n]["degenerate"]]
    stable_cells = [n for n in ABLATION_NAMES
                    if records[n]["status"] == "ok" and not records[n]["degenerate"]]

    # ---- 稳定子集：仅 op=bounded 的 4 个 cell（pos × geo 的 2x2） ----
    bounded_names = [n for n in ABLATION_NAMES if SPEC_BY_NAME[n].v2_op_mode == "bounded"]
    bounded_ready = all(
        records[n]["status"] == "ok" and is_finite(values[n]) and not records[n]["degenerate"]
        for n in bounded_names
    )

    def _mean(names: list[str]) -> float | None:
        vals = [values[n] for n in names if is_finite(values[n])]
        return float(np.mean(vals)) if vals else None

    def _no_pct(effect, ref):
        if ref is None or not is_finite(effect) or abs(ref) < 1e-12:
            return None
        return round(float(effect) / float(ref) * 100.0, 4)

    stable_subset: dict = {
        "status": "ok" if bounded_ready else "pending",
        "stable_cells": stable_cells,
        "n_stable": len(stable_cells),
        "n_total": len(ABLATION_NAMES),
        "n_collapsed": len(collapse_cells),
        "n_degenerate": len(degenerate_cells),
        "n_pending": sum(1 for n in ABLATION_NAMES if records[n]["status"] != "ok"),
        "bounded_cells": bounded_names,
        "n_bounded": len(bounded_names),
        "n_bounded_ok": sum(1 for n in bounded_names
                             if records[n]["status"] == "ok" and not records[n]["degenerate"]),
        "pos_effect_within_bounded": None,
        "pos_effect_within_bounded_detail": None,
        "geo_effect_within_bounded": None,
        "geo_effect_within_bounded_detail": None,
        "pos_x_geo_interaction_within_bounded": None,
        "op_effect_among_stable_pairs": None,
    }

    if bounded_ready:
        def _bounded_effect(factor: str, base_label: str, variant_label: str) -> dict:
            if factor == "v2_pos":
                base_names = [n for n in bounded_names if SPEC_BY_NAME[n].v2_pos == base_label]
                variant_names = [n for n in bounded_names if SPEC_BY_NAME[n].v2_pos == variant_label]
            else:  # v2_geo_cap
                base_names = [n for n in bounded_names if not SPEC_BY_NAME[n].v2_geo_cap]
                variant_names = [n for n in bounded_names if SPEC_BY_NAME[n].v2_geo_cap]
            mb, mv = _mean(base_names), _mean(variant_names)
            effect = (mv - mb) if (mb is not None and mv is not None) else None
            return {
                "baseline": base_label,
                "variant": variant_label,
                "mean_baseline": round(mb, 6) if mb is not None else None,
                "mean_variant": round(mv, 6) if mv is not None else None,
                "effect": round(effect, 6) if effect is not None else None,
                "effect_pct_vs_reference_cell": _no_pct(effect, ref_val),
                "n_baseline": len(base_names),
                "n_variant": len(variant_names),
                "cells_baseline": base_names,
                "cells_variant": variant_names,
            }

        pos_detail = {"op_level": "bounded", **_bounded_effect("v2_pos", "none", "fourier")}
        geo_detail = {"op_level": "bounded", **_bounded_effect("v2_geo_cap", "off", "cap")}
        stable_subset["pos_effect_within_bounded"] = pos_detail["effect"]
        stable_subset["pos_effect_within_bounded_detail"] = pos_detail
        stable_subset["geo_effect_within_bounded"] = geo_detail["effect"]
        stable_subset["geo_effect_within_bounded_detail"] = geo_detail
        # op=bounded 内部 pos × geo 的 2x2 交互（仅作为参考）
        cells_by_pg = {}
        for n in bounded_names:
            s = SPEC_BY_NAME[n]
            cells_by_pg[(s.v2_pos, s.v2_geo_cap)] = values[n]
        m = np.array([[cells_by_pg[("none", False)], cells_by_pg[("none", True)]],
                      [cells_by_pg[("fourier", False)], cells_by_pg[("fourier", True)]]], dtype=float)
        stable_subset["pos_x_geo_interaction_within_bounded"] = {
            "rows": ["none", "fourier"], "cols": ["off", "cap"],
            "values": [[round(float(x), 6) for x in row] for row in m],
            "interaction_diff": round(float((m[1, 1] - m[1, 0]) - (m[0, 1] - m[0, 0])), 6),
        }

    # ---- op 配对：每个 (pos, geo) 下 bounded − legacy ----
    pairs: list[dict] = []
    for pos in ("none", "fourier"):
        for geo in (False, True):
            legacy_name = next(n for n in ABLATION_NAMES
                               if SPEC_BY_NAME[n].v2_pos == pos and SPEC_BY_NAME[n].v2_op_mode == "legacy"
                               and SPEC_BY_NAME[n].v2_geo_cap == geo)
            bounded_name = next(n for n in ABLATION_NAMES
                                if SPEC_BY_NAME[n].v2_pos == pos and SPEC_BY_NAME[n].v2_op_mode == "bounded"
                                and SPEC_BY_NAME[n].v2_geo_cap == geo)
            lr, br = records[legacy_name], records[bounded_name]
            lv, bv = lr["best_val"], br["best_val"]
            available = lr["status"] == "ok" and br["status"] == "ok" and is_finite(lv) and is_finite(bv)
            diff = (float(bv) - float(lv)) if available else None
            pairs.append({
                "pos": pos,
                "geo": "cap" if geo else "off",
                "legacy_cell": legacy_name,
                "bounded_cell": bounded_name,
                "legacy_best_val": float(lv) if is_finite(lv) else None,
                "bounded_best_val": float(bv) if is_finite(bv) else None,
                "diff_bounded_minus_legacy": round(diff, 6) if diff is not None else None,
                "legacy_status": lr["status"],
                "bounded_status": br["status"],
                "legacy_collapsed": bool(lr["collapse"]),
                "bounded_collapsed": bool(br["collapse"]),
                "legacy_degenerate": bool(lr["degenerate"]),
                "bounded_degenerate": bool(br["degenerate"]),
                "available": available,
                "usable_for_quality": bool(available and not lr["degenerate"] and not br["degenerate"]),
            })
    diffs = [p["diff_bounded_minus_legacy"] for p in pairs if p["diff_bounded_minus_legacy"] is not None]
    stable_diffs = [p["diff_bounded_minus_legacy"] for p in pairs
                    if p["usable_for_quality"] and p["diff_bounded_minus_legacy"] is not None]
    stable_subset["op_effect_among_stable_pairs"] = {
        "pairs": pairs,
        "diffs": diffs,
        "mean_diff": round(float(np.mean(diffs)), 6) if diffs else None,
        "mean": round(float(np.mean(diffs)), 6) if diffs else None,
        "mean_diff_excluding_collapsed": round(float(np.mean(stable_diffs)), 6) if stable_diffs else None,
        "mean_stable": round(float(np.mean(stable_diffs)), 6) if stable_diffs else None,
        "n_pairs": len(pairs),
        "n_available": len(diffs),
        "n_stable_pairs": len(stable_diffs),
        "note": "legacy 若塌陷/退化，bounded−legacy 的差值包含防塌陷/防退化收益，不能当作纯算子质量差异。",
    }

    out: dict = {
        "status": "ok" if complete else "pending",
        "n_ok": len(ok_names),
        "n_expected": len(ABLATION_NAMES),
        "missing": missing,
        "reference_cell": REFERENCE_CELL,
        "reference_best_val": ref_val,
        "values": {n: (float(values[n]) if is_finite(values[n]) else None) for n in ABLATION_NAMES},
        "cells": cells,
        "collapse_cells": collapse_cells,
        "degenerate_cells": degenerate_cells,
        "stable_subset": stable_subset,
        "main_effects": None,
        "interactions": None,
    }
    if not complete:
        return out

    mat = np.full((2, 2, 2), np.nan)  # [pos, op, geo]
    pi = {"none": 0, "fourier": 1}
    oi = {"legacy": 0, "bounded": 1}
    gi = {"off": 0, "cap": 1}
    for n in ABLATION_NAMES:
        s = SPEC_BY_NAME[n]
        mat[pi[s.v2_pos], oi[s.v2_op_mode], gi["cap" if s.v2_geo_cap else "off"]] = values[n]

    def _effect(axis: int, base: int, variant: int) -> dict:
        m0 = np.take(mat, base, axis=axis)
        m1 = np.take(mat, variant, axis=axis)
        effect = float(np.mean(m1) - np.mean(m0))
        pct = (effect / ref_val * 100.0) if ref_val and abs(ref_val) > 1e-12 else None
        return {
            "mean_baseline": round(float(np.mean(m0)), 6),
            "mean_variant": round(float(np.mean(m1)), 6),
            "effect": round(effect, 6),
            "effect_pct_vs_reference_cell": round(pct, 4) if pct is not None else None,
            "n_baseline": int(np.isfinite(m0).sum()),
            "n_variant": int(np.isfinite(m1).sum()),
        }

    out["main_effects"] = {
        "pos": {"baseline": "none", "variant": "fourier", **_effect(0, 0, 1)},
        "op": {"baseline": "legacy", "variant": "bounded", **_effect(1, 0, 1)},
        "geo": {"baseline": "off", "variant": "cap", **_effect(2, 0, 1)},
    }

    def _interaction(rows: list[str], cols: list[str], table: np.ndarray) -> dict:
        m = np.asarray(table, dtype=float)
        # 差之差： (m11-m10) - (m01-m00)
        inter = float((m[1, 1] - m[1, 0]) - (m[0, 1] - m[0, 0]))
        return {
            "rows": rows,
            "cols": cols,
            "values": [[round(float(x), 6) for x in row] for row in m],
            "n": [[2, 2], [2, 2]],
            "interaction_diff": round(inter, 6),
        }

    out["interactions"] = {
        "pos_x_op": _interaction(["none", "fourier"], ["legacy", "bounded"], mat.mean(axis=2)),
        "pos_x_geo": _interaction(["none", "fourier"], ["off", "cap"], mat.mean(axis=1)),
        "op_x_geo": _interaction(["legacy", "bounded"], ["off", "cap"], mat.mean(axis=0)),
    }
    return out


def compute_ext20_effects(records: dict[str, dict]) -> dict:
    """20k 稳定子集复核：单 seed、20k cosine。"""
    values = {n: records[n]["best_val"] for n in EXT20_NAMES}
    ok_names = [n for n in EXT20_NAMES if records[n]["status"] == "ok" and is_finite(values[n])]
    missing = [n for n in EXT20_NAMES if n not in ok_names]
    ref_val = values.get(EXT20_REF_NAME) if is_finite(values.get(EXT20_REF_NAME)) else None
    ref_val = float(ref_val) if ref_val is not None else None

    cells: dict[str, dict] = {}
    for n in EXT20_NAMES:
        rec = records[n]
        ten_name = EXT20_10K_CELL.get(n)
        ten_rec = records.get(ten_name) if ten_name else None
        ten_val = ten_rec["best_val"] if ten_rec is not None and is_finite(ten_rec["best_val"]) else None
        delta = (float(values[n]) - float(ten_val)) if (is_finite(values[n]) and ten_val is not None) else None
        cells[n] = {
            "best_val": float(values[n]) if is_finite(values[n]) else None,
            "best_step": rec["best_step"],
            "status": rec["status"],
            "collapse": bool(rec["collapse"]),
            "degenerate": bool(rec["degenerate"]),
            "ten_k_cell": ten_name,
            "ten_k_best_val": float(ten_val) if ten_val is not None else None,
            "delta_vs_10k": round(delta, 6) if delta is not None else None,
        }

    def _mean(names: list[str]) -> float | None:
        vals = [values[n] for n in names if is_finite(values[n])]
        return float(np.mean(vals)) if vals else None

    def _effect(baseline: str, variant: str, baseline_names: list[str], variant_names: list[str]) -> dict:
        ready = all(records[n]["status"] == "ok" and is_finite(values[n])
                    for n in baseline_names + variant_names)
        mb = _mean(baseline_names) if ready else None
        mv = _mean(variant_names) if ready else None
        effect = (mv - mb) if (mb is not None and mv is not None) else None
        pct = (effect / ref_val * 100.0) if (effect is not None and ref_val and abs(ref_val) > 1e-12) else None
        return {
            "status": "ok" if ready else "pending",
            "baseline": baseline,
            "variant": variant,
            "mean_baseline": round(mb, 6) if mb is not None else None,
            "mean_variant": round(mv, 6) if mv is not None else None,
            "effect": round(effect, 6) if effect is not None else None,
            "effect_pct_vs_reference_cell": round(pct, 4) if pct is not None else None,
            "n_baseline": len(baseline_names),
            "n_variant": len(variant_names),
            "cells_baseline": baseline_names,
            "cells_variant": variant_names,
        }

    pos = _effect("none", "fourier",
                  [EXT20_REF_NAME, "abl20_p0_o1_g1"],
                  ["abl20_p1_o1_g0", "abl20_p1_o1_g1"])
    geo = _effect("off", "cap",
                  [EXT20_REF_NAME, "abl20_p1_o1_g0"],
                  ["abl20_p0_o1_g1", "abl20_p1_o1_g1"])
    op = _effect("legacy", "bounded",
                 ["abl20_p0_o0_g1"],
                 [EXT20_REF_NAME])

    return {
        "status": "ok" if len(ok_names) == len(EXT20_NAMES) else "pending",
        "n_ok": len(ok_names),
        "n_expected": len(EXT20_NAMES),
        "missing": missing,
        "reference_cell": EXT20_REF_NAME,
        "reference_best_val": ref_val,
        "cells": cells,
        "pos_bounded": pos,
        "geo_bounded": geo,
        "op_p0": op,
        "note": "单种子、20k cosine 复核；pos/geo 仅使用 op=bounded（p0_o1_g0=scan 也纳入 none/off 组），op 仅使用 p0（bounded vs legacy）；不用于替代 10k 全消融的统计功效。",
    }


def _effect_verdict(effect: float) -> str:
    if effect < -1e-6:
        return "变体更好（val 更低）"
    if effect > 1e-6:
        return "变体更差（val 更高）"
    return "基本持平"


def _interaction_table_md(title: str, rows: list[str], cols: list[str],
                          values: list[list[float]], row_label: str, col_label: str,
                          inter_diff: float) -> str:
    headers = [f"{row_label} \\ {col_label}"] + cols + ["行均值"]
    body: list[list[str]] = []
    for i, r in enumerate(rows):
        row_vals = values[i]
        cell_row = [r] + [f"{v:.4f}" for v in row_vals] + [f"{float(np.mean(row_vals)):.4f}"]
        body.append(cell_row)
    col_means = [float(np.mean([values[i][j] for i in range(2)])) for j in range(2)]
    body.append(["列均值"] + [f"{v:.4f}" for v in col_means] + [f"{float(np.mean(values)):.4f}"])
    return "\n".join([
        f"### {title}",
        "",
        md_table(headers, body),
        "",
        f"- 交互（差之差）= **{inter_diff:+.4f}**（= (m11−m10)−(m01−m00)，行/列分别为表头两个因子；绝对值越大越不满足可加性）。",
        "",
    ])


def _train_loss_display(cell: dict) -> str:
    if cell.get("train_last200") is not None:
        return fmt_num(cell["train_last200"])
    if cell.get("console_last_loss") is not None:
        step = cell.get("console_last_loss_step")
        step_s = f" @{step}" if step is not None else ""
        return f"—（console 最近窗口 {cell['console_last_loss']:.4f}{step_s}）"
    return "—"


def build_ablation_effects_md(effects: dict, reference: dict, generated_at: str) -> str:
    ref_cell = effects["reference_cell"]
    ref_val = effects["reference_best_val"]
    gauss_val = float(reference["gauss_shared_cov_val"])
    stable = effects["stable_subset"]
    n_collapsed = stable["n_collapsed"]
    n_degenerate = stable["n_degenerate"]
    lines: list[str] = [
        "# qwen15k 2×2×2 消融主效应",
        "",
        f"> 生成时间：{generated_at}　｜　指标：best_val（val flow loss，越低越好）",
        "> 效应定义：**变体 − 基线**（pos: fourier−none；op: bounded−legacy；geo: cap−off），负值表示变体更好。",
        "> 主效应 = 对另外两个因子的所有水平取平均后的边际均值差；相对百分比 = 差值 ÷ `"
        + ref_cell + "` 的 best_val × 100%。",
        f"> 参考 cell：`{ref_cell}` best_val = {fmt_num(ref_val)}；"
        f"shared-cov Gaussian 基线 = {gauss_val:.4f}（train 子集 {float(reference['gauss_shared_cov_train_subset']):.4f}）。",
        f"> **低于 {gauss_val:.3f} 才算超过无空间结构的分布基线。**",
        "> ⚠️ = best_step 等于预期步数（如 10k/10k），说明 val 仍在下降、训练预算被截断。",
        "> **全 8 cell 主效应包含塌陷/退化 cell，只能作为“总效应/含防塌陷收益”参考；模块质量比较请看 stable_subset（仅稳定 cell）。**",
        "",
        "## 0. 状态",
        "",
    ]
    if effects["status"] == "ok":
        lines.append(f"- 全 8 cell：**ok**（{effects['n_ok']}/{effects['n_expected']} 个消融 run 均已完成）")
    else:
        lines.append(f"- 全 8 cell：**pending**（{effects['n_ok']}/{effects['n_expected']} 个消融 run 达到可分析状态，样本不足）")
        if effects["missing"]:
            lines.append("- 缺失：" + "、".join(f"`{n}`" for n in effects["missing"]))
    lines.append(f"- 稳定子集：**{stable['status']}**（bounded {stable['n_bounded_ok']}/{stable['n_bounded']}，"
                 f"stable_cells {stable['n_stable']}/{stable['n_total']}，"
                 f"n_collapsed={stable['n_collapsed']}，n_degenerate={stable['n_degenerate']}，n_pending={stable['n_pending']}）")
    if stable["stable_cells"]:
        lines.append("- stable_cells：" + "、".join(f"`{n}`" for n in stable["stable_cells"]))
    lines += ["", "## 1. 各 cell（run）best_val / best_step", ""]

    rows = []
    for n in ABLATION_NAMES:
        s = SPEC_BY_NAME[n]
        c = effects["cells"][n]
        notes = []
        if n == REFERENCE_CELL:
            notes.append("基线 cell")
        if c["budget_truncated"]:
            notes.append("⚠️ 预算被截断（仍在降）")
        if c["collapse"]:
            notes.append("塌陷")
        elif c["degenerate"]:
            notes.append("退化")
        rows.append([
            n, s.v2_pos, s.v2_op_mode, "cap" if s.v2_geo_cap else "off",
            fmt_num(c["best_val"]), _step_display(c["best_step"], c["steps"]),
            fmt_signed(c["delta_vs_reference_cell"]), fmt_pct(c["delta_pct_vs_reference_cell"]),
            "是" if c["collapse"] else "否",
            "是" if c["degenerate"] else "否",
            "；".join(notes) if notes else "—",
        ])
    lines.append(md_table(["run", "pos", "op", "geo", "best_val ↓", "best_step",
                           "Δ vs ref cell", "Δ% vs ref cell", "塌陷", "退化", "备注"], rows))
    lines.append("")
    if any(c["budget_truncated"] for c in effects["cells"].values()):
        lines.append("> ⚠️ 表示 best_step == 预期步数：val 曲线仍在下降，当前 best 只是预算截断点，不是收敛最优点。")
        lines.append("")

    lines += ["## 2. 塌陷清单", ""]
    if effects["collapse_cells"]:
        rows = []
        for c in effects["collapse_cells"]:
            rows.append([
                c["run"], fmt_num(c["best_val"]), _step_display(c["best_step"], c["steps"]),
                _train_loss_display(c), "；".join(c["collapse_reasons"]) if c["collapse_reasons"] else "—",
            ])
        lines.append(md_table(["run", "best_val ↓", "best_step", "末200 train", "塌陷原因"], rows))
        lines.append("")
        lines.append("> ⚠️ 以上 cell 的 best_val 不能作为模块质量比较（塌陷后的“best”通常是塌陷前/预算截断点）。")
    else:
        lines.append("无 `collapse==True` 的 cell。")
    lines.append("")
    lines += ["## 3. 退化清单（含塌陷 cell）", ""]
    if effects["degenerate_cells"]:
        rows = []
        for c in effects["degenerate_cells"]:
            rows.append([
                c["run"], fmt_num(c["best_val"]), _step_display(c["best_step"], c["steps"]),
                "是" if c["collapse"] else "否",
                "；".join(c["degenerate_reasons"]) if c["degenerate_reasons"] else "—",
            ])
        lines.append(md_table(["run", "best_val ↓", "best_step", "塌陷", "退化原因"], rows))
        lines.append("")
        lines.append("> ⚠️ 以上 cell 的 best_val 不参与模块质量比较；`stable_subset` 已排除全部退化 cell。")
    else:
        lines.append("无 `degenerate==True` 的 cell。")
    lines.append("")

    # ---- A. 全 8 cell ----
    lines += ["## 4. 主效应 A：全 8 cell（含塌陷/退化，会混淆）", ""]
    me = effects["main_effects"]
    if me is None:
        lines.append("**pending** — 样本不足（需要 8 个消融 run 全部 `status=ok` 才能计算，避免用部分网格产生有偏均值）。")
        lines.append("")
    else:
        rows = []
        for key, label in (("pos", "pos（位置编码）"), ("op", "op（算子）"), ("geo", "geo（几何封顶）")):
            e = me[key]
            rows.append([label, e["baseline"], e["variant"],
                         fmt_num(e["mean_baseline"]), fmt_num(e["mean_variant"]),
                         fmt_signed(e["effect"]), fmt_pct(e["effect_pct_vs_reference_cell"]),
                         _effect_verdict(e["effect"]),
                         f"{e['n_baseline']}/{e['n_variant']}"])
        lines.append(md_table(["因子", "基线水平", "变体水平", "基线均值", "变体均值",
                               "绝对差（变体−基线）", "相对 ref cell %", "解读", "n(基线/变体)"], rows))
        lines.append("")
        if n_collapsed or n_degenerate:
            lines.append(f"> ⚠️ 该表包含 {n_collapsed} 个塌陷、{n_degenerate} 个退化 cell，"
                         "尤其 op 效应会被防塌陷/防退化收益放大；不要直接用它评价模块质量，请以下面 stable_subset 为准。")
            lines.append("")
        lines.append("> 绝对差为负 = 变体更好；相对 % 的分母是 `"
                     + ref_cell + f"` 的 best_val = {fmt_num(ref_val)}。")
        lines.append("")

    # ---- B. 稳定子集 ----
    lines += ["## 5. 主效应 B：稳定子集（仅 op=bounded 的 4 个 cell；推荐解读）", ""]
    if stable["status"] != "ok":
        lines.append("**pending** — 稳定子集需要 4 个 op=bounded cell 全部 `status=ok` 且未塌陷/未退化。")
        if stable["stable_cells"]:
            lines.append("当前稳定 cell：" + "、".join(f"`{n}`" for n in stable["stable_cells"]))
        lines.append("")
    else:
        rows = []
        for key, label in (("pos_effect_within_bounded_detail", "pos（位置编码）"),
                           ("geo_effect_within_bounded_detail", "geo（几何封顶）")):
            e = stable[key]
            rows.append([label, e["baseline"], e["variant"],
                         fmt_num(e["mean_baseline"]), fmt_num(e["mean_variant"]),
                         fmt_signed(e["effect"]), fmt_pct(e["effect_pct_vs_reference_cell"]),
                         _effect_verdict(e["effect"]),
                         f"{e['n_baseline']}/{e['n_variant']}"])
        lines.append(md_table(["因子", "基线水平", "变体水平", "基线均值", "变体均值",
                               "绝对差（变体−基线）", "相对 ref cell %", "解读", "n(基线/变体)"], rows))
        lines.append("")
        lines.append("> 这里只对 op=bounded 的 4 个 cell 做 pos/geo 的边际均值，"
                     "避免 legacy 塌陷/退化 cell 污染模块质量比较。")
        lines.append("")

        pairs_obj = stable["op_effect_among_stable_pairs"]
        if pairs_obj is not None:
            lines += ["### 4.1 op 配对效应（每个 pos×geo：bounded − legacy）", ""]
            rows = []
            for p in pairs_obj["pairs"]:
                if p["available"]:
                    diff_s = fmt_signed(p["diff_bounded_minus_legacy"])
                else:
                    diff_s = "—"
                note = []
                if p["legacy_degenerate"]:
                    note.append("legacy 退化，差值含防退化收益")
                if p["bounded_degenerate"]:
                    note.append("bounded 退化")
                if not p["available"]:
                    note.append("pending/缺数据")
                if not note:
                    note.append("两端稳定，可作纯 op 参考")
                rows.append([p["pos"], p["geo"], p["legacy_cell"], p["bounded_cell"],
                             fmt_num(p["legacy_best_val"]), fmt_num(p["bounded_best_val"]),
                             diff_s, "是" if p["legacy_collapsed"] else "否", "；".join(note)])
            lines.append(md_table(["pos", "geo", "legacy cell", "bounded cell", "legacy best",
                                   "bounded best", "diff (bounded−legacy)", "legacy 塌陷", "说明"], rows))
            lines.append("")
            mean_all = fmt_signed(pairs_obj["mean_diff"]) if pairs_obj["mean_diff"] is not None else "—"
            mean_stable = (fmt_signed(pairs_obj["mean_diff_excluding_collapsed"])
                           if pairs_obj["mean_diff_excluding_collapsed"] is not None else "—")
            lines.append(f"- 全部可用配对 mean diff = **{mean_all}**（n={pairs_obj['n_available']}；"
                         "legacy 退化/塌陷时该值包含防退化/防塌陷收益）")
            lines.append(f"- 仅两端均未退化配对 mean diff = **{mean_stable}**（n={pairs_obj['n_stable_pairs']}）")
            lines.append("")
            if pairs_obj["n_stable_pairs"] == 0 and pairs_obj["n_available"] > 0:
                lines.append("> 当前不存在“legacy 与 bounded 都稳定”的配对：bounded 相对 legacy 的增益"
                             "主要/全部来自防塌陷/防退化，不能解释为纯算子质量优势。")
                lines.append("")

        inter_b = stable.get("pos_x_geo_interaction_within_bounded")
        if inter_b is not None:
            lines.append(_interaction_table_md("4.2 pos × geo（仅 op=bounded）", inter_b["rows"], inter_b["cols"],
                                                inter_b["values"], "pos", "geo",
                                                inter_b["interaction_diff"]))

    # ---- 全 8 cell 交互 ----
    lines += ["## 6. 两因子交互表（全 8 cell，含塌陷/退化，仅参考）", ""]
    inter = effects["interactions"]
    if inter is None:
        lines.append("**pending** — 样本不足，交互表暂不可计算。")
        lines.append("")
    else:
        lines.append(_interaction_table_md("pos × op", inter["pos_x_op"]["rows"], inter["pos_x_op"]["cols"],
                                           inter["pos_x_op"]["values"], "pos", "op",
                                           inter["pos_x_op"]["interaction_diff"]))
        lines.append(_interaction_table_md("pos × geo", inter["pos_x_geo"]["rows"], inter["pos_x_geo"]["cols"],
                                           inter["pos_x_geo"]["values"], "pos", "geo",
                                           inter["pos_x_geo"]["interaction_diff"]))
        lines.append(_interaction_table_md("op × geo", inter["op_x_geo"]["rows"], inter["op_x_geo"]["cols"],
                                           inter["op_x_geo"]["values"], "op", "geo",
                                           inter["op_x_geo"]["interaction_diff"]))
    return "\n".join(lines).rstrip() + "\n"


def build_ext20_effects_md(ext20: dict, reference: dict, generated_at: str) -> str:
    gauss_val = float(reference["gauss_shared_cov_val"])
    lines: list[str] = [
        "# qwen15k 20k 稳定子集复核",
        "",
        f"> 生成时间：{generated_at}　｜　指标：best_val（val flow loss，越低越好）",
        f"> **单种子、20k cosine 复核**；shared-cov Gaussian 基线 = {gauss_val:.4f}，v≡0 ≈ 2.0000。",
        f"> 参考 cell：`{ext20['reference_cell']}` best_val = {fmt_num(ext20['reference_best_val'])}。",
        f"> ⚠️ 该组只有 seed 0、20k 一个预算，结论是复核性质，不能替代 10k 全消融的统计功效。",
        "",
        "## 0. 状态",
        "",
        f"- 状态：**{ext20['status']}**（{ext20['n_ok']}/{ext20['n_expected']} 个 ext20 cell 达到可分析状态）",
    ]
    if ext20["missing"]:
        lines.append("- 缺失：" + "、".join(f"`{n}`" for n in ext20["missing"]))
    lines += ["", "## 1. 各 cell best_val / best_step（相对 10k 同配置 cell）", ""]
    rows = []
    for n in EXT20_NAMES:
        c = ext20["cells"][n]
        s = SPEC_BY_NAME[n]
        ten = c["ten_k_cell"] or "—"
        delta_s = fmt_signed(c["delta_vs_10k"]) if c["delta_vs_10k"] is not None else "—"
        rows.append([run_label({"run": n, "alias": s.alias}), s.v2_pos, s.v2_op_mode,
                     "cap" if s.v2_geo_cap else "off", fmt_num(c["best_val"]),
                     _step_display(c["best_step"], s.steps), ten, delta_s,
                     "是" if c["collapse"] else "否", "是" if c["degenerate"] else "否", c["status"]])
    lines.append(md_table(["run（别名）", "pos", "op", "geo", "best_val ↓", "best_step",
                           "10k 对应 cell", "Δ vs 10k", "塌陷", "退化", "状态"], rows))
    lines.append("")

    lines += ["## 2. 20k 模块效应", ""]
    effect_specs = [
        ("pos_bounded", "pos（fourier−none，仅 op=bounded）"),
        ("geo_bounded", "geo（cap−off，仅 op=bounded）"),
        ("op_p0", "op（bounded−legacy，仅 p0）"),
    ]
    rows = []
    for key, label in effect_specs:
        e = ext20[key]
        rows.append([label, e["baseline"], e["variant"],
                     fmt_num(e["mean_baseline"]), fmt_num(e["mean_variant"]),
                     fmt_signed(e["effect"]) if e["effect"] is not None else "—",
                     fmt_pct(e["effect_pct_vs_reference_cell"]) if e["effect_pct_vs_reference_cell"] is not None else "—",
                     f"{e['n_baseline']}/{e['n_variant']}", e["status"]])
    lines.append(md_table(["效应", "基线水平", "变体水平", "基线均值", "变体均值", "差值（变体−基线）",
                           "相对 ref cell %", "n(基线/变体)", "状态"], rows))
    lines.append("")
    lines.append("> pos：none 组 = `scan_pi_op_20k` + `abl20_p0_o1_g1`（2 个 cell）；fourier 组 = "
                 "`abl20_p1_o1_g0` + `abl20_p1_o1_g1`。geo：off 组 = `scan_pi_op_20k` + "
                 "`abl20_p1_o1_g0`；cap 组 = `abl20_p0_o1_g1` + `abl20_p1_o1_g1`。op：`scan_pi_op_20k` vs "
                 "`abl20_p0_o0_g1`。")
    lines.append("")
    lines.append("> " + ext20["note"])
    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# --------------------------------------------------------------------------- #
# summary.md / summary.json
# --------------------------------------------------------------------------- #
def run_label(rec: dict) -> str:
    alias = rec.get("alias")
    return f"{rec['run']}（{alias}）" if alias else rec["run"]


def status_table_row(rec: dict, reference: dict, include_stable: bool = False) -> list[str]:
    cfg = rec["config"]
    gauss_val = float(reference["gauss_shared_cov_val"])
    gap = (float(rec["best_val"]) - gauss_val) if is_finite(rec["best_val"]) else None
    row = [
        run_label(rec),
        str(cfg["arm"]),
        str(cfg["v2_pos"]),
        str(cfg["v2_op_mode"]),
        fmt_geo(bool(cfg["v2_geo_cap"])),
        fmt_num(rec["best_val"]),
        _step_display(rec["best_step"], rec["expected"]["steps"]),
        fmt_num(rec["final_val"]),
        fmt_num(rec["train_last200"]),
        str(rec["n_val_points"]),
        fmt_signed(gap),
        "是" if rec["collapse"] else "否",
        "是" if rec["degenerate"] else "否",
    ]
    if include_stable:
        row.append("—" if rec["status"] != "ok" else ("是" if not rec["degenerate"] else "否"))
    row.append(rec["status"])
    return row


def build_summary_md(records: dict[str, dict], groups: dict, effects: dict, ext20_effects: dict,
                     reference: dict, generated_at: str, root: Path, out_dir: Path) -> str:
    gauss_val = float(reference["gauss_shared_cov_val"])
    gauss_train = float(reference["gauss_shared_cov_train_subset"])
    headers = ["run（别名）", "arm", "pos", "op", "geo", "best val ↓", "best step", "final val",
               "末200 train", "val 点数", "vs Gaussian Δ", "塌陷", "退化", "状态"]
    headers_ablation = ["run（别名）", "arm", "pos", "op", "geo", "best val ↓", "best step", "final val",
                        "末200 train", "val 点数", "vs Gaussian Δ", "塌陷", "退化", "稳定", "状态"]
    headers_ext20 = headers_ablation + ["10k 对应 cell", "Δ vs 10k"]
    lines = [
        "# qwen15k 训练汇总",
        "",
        f"> 生成时间：{generated_at}",
        f"> 数据根：`{root}`　｜　输出：`{out_dir}`",
        "> 指标：val flow loss（越低越好）；末200 train 取 loss.csv 最后 ≤200 个记录点的均值。",
        "",
        "## 0. 基线",
        "",
    ]
    lines.append(md_table(
        ["基线", "val flow loss"],
        [["v≡0（解析）", fmt_num(VZERO_REF)],
         ["shared-covariance Gaussian（64×64 共享协方差 + 均值，逐 token 独立）",
          f"{gauss_val:.4f}（train 子集 {gauss_train:.4f}）"]]))
    lines += ["", f"> **低于 {gauss_val:.3f} 才算超过无空间结构的分布基线。**", "",
              "## 1. 总体状态", ""]
    rows = [
        ["早停扫描（20k）", f"{len(groups['scan']['ok'])}/{groups['scan']['n_expected']}",
         "、".join(groups['scan']['pending']) if groups['scan']['pending'] else "—"],
        ["2×2×2 消融（10k, seed=0）", f"{len(groups['ablation']['ok'])}/{groups['ablation']['n_expected']}",
         "、".join(groups['ablation']['pending']) if groups['ablation']['pending'] else "—"],
        ["20k 稳定子集复核（5 runs）", f"{len(groups['ext20']['ok'])}/{groups['ext20']['n_expected']}",
         "、".join(groups['ext20']['pending']) if groups['ext20']['pending'] else "—"],
    ]
    lines.append(md_table(["组", "完成", "pending"], rows))
    lines += ["", "> ⚠️ = best_step 等于预期步数（val 仍在下降、预算被截断，best 只是截断点）。", "",
              "## 2. 早停扫描（20k cosine，每 1k val）", ""]
    lines.append(md_table(headers, [status_table_row(records[n], reference) for n in SCAN_NAMES]))
    lines += ["", "![val_scan](val_scan.png)", "",
              "## 3. 2×2×2 消融（10k 步，seed 0）", ""]
    lines.append(md_table(headers_ablation,
                          [status_table_row(records[n], reference, include_stable=True) for n in ABLATION_NAMES]))
    n_collapsed = effects["stable_subset"]["n_collapsed"]
    n_degenerate = effects["stable_subset"]["n_degenerate"]
    if n_degenerate:
        collapsed_names = "、".join(f"`{c['run']}`" for c in effects["collapse_cells"])
        collapse_part = (f"（其中 {n_collapsed} 个塌陷：{collapsed_names}）" if n_collapsed else "")
        lines += ["", f"> ⚠️ 当前有 **{n_degenerate} 个消融 cell 退化**{collapse_part}，"
                      "`stable_subset` 已排除全部塌陷/退化 cell；主效应解读以 `stable_subset` 为准，"
                      "全 8 cell 主效应仅作总效应参考。"]
    elif effects["status"] == "ok":
        lines += ["", "> 当前无消融 cell 塌陷/退化；主效应可直接参考全 8 cell 结果。"]
    else:
        lines += ["", "> 当前无消融 cell 塌陷/退化；消融数据尚未完整，主效应状态见 "
                      "`ablation_effects.md`。"]
    lines += ["", "![val_ablation](val_ablation.png)", "",
              "## 4. 20k 稳定子集复核（单 seed，20k cosine）", ""]
    ext_rows = []
    for n in EXT20_NAMES:
        rec = records[n]
        c = ext20_effects["cells"][n]
        ten_cell = c["ten_k_cell"] or "—"
        delta_s = fmt_signed(c["delta_vs_10k"]) if c["delta_vs_10k"] is not None else "—"
        ext_rows.append(status_table_row(rec, reference, include_stable=True) + [ten_cell, delta_s])
    lines.append(md_table(headers_ext20, ext_rows))
    lines += ["", "> 20k 组只有 seed 0、单个 20k cosine 预算，属于复核性质；Δ vs 10k 为同配置 10k cell 的 best_val 差值。",
              "", "![val_ext20](val_ext20.png)", "",
              "## 5. 主效应", "",
              f"10k 全 8 cell 详见 [ablation_effects.md](ablation_effects.md)（全 8 cell 状态：**{effects['status']}**"
              + ("" if effects["status"] == "ok" else f"（{effects['n_ok']}/{effects['n_expected']}）")
              + f"；稳定子集状态：**{effects['stable_subset']['status']}**"
              + ("" if effects["stable_subset"]["status"] == "ok"
                 else f"（bounded {effects['stable_subset']['n_bounded_ok']}/{effects['stable_subset']['n_bounded']}）")
              + f"）。20k 复核详见 [ext20_effects.md](ext20_effects.md)（状态：**{ext20_effects['status']}**）。",
              ""]
    pending_lines = []
    all_names = list(dict.fromkeys([*SCAN_NAMES, *ABLATION_NAMES, *EXT20_NAMES]))
    for n in all_names:
        rec = records[n]
        if rec["status"] != "ok":
            reason = "；".join(rec["pending_reasons"]) if rec["pending_reasons"] else "未知"
            pending_lines.append(f"- `{run_label(rec)}`：{reason}")
    if pending_lines:
        lines += ["## 6. pending 明细", ""] + pending_lines + [""]
    return "\n".join(lines).rstrip() + "\n"


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="qwen15k 训练结果汇总 / 绘图 / 2x2x2 主效应分析")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                    help=f"训练 run 根目录（默认 {DEFAULT_ROOT}）")
    ap.add_argument("--out", type=Path, default=None,
                    help="输出目录（默认 <root>\\report）")
    args = ap.parse_args()

    root = Path(args.root)
    out_dir = Path(args.out) if args.out is not None else root / "report"
    out_dir.mkdir(parents=True, exist_ok=True)
    reference = load_reference(root)

    records: dict[str, dict] = {}
    raw: dict[str, dict] = {}
    known_names = {s.name for s in RUN_SPECS}
    analyze_specs = list(RUN_SPECS) + [s for s in EXT20_SPECS if s.name not in known_names]
    for spec in analyze_specs:
        rec, series = analyze_run(root, spec)
        records[spec.name] = rec
        raw[spec.name] = series

    # 未知目录提示（忽略 _ 开头与 report 目录）
    ignored: list[str] = []
    if root.is_dir():
        try:
            for p in sorted(root.iterdir()):
                if not p.is_dir() or p.name.startswith("_"):
                    continue
                if p.name not in SPEC_BY_NAME and p.resolve() != out_dir.resolve():
                    ignored.append(p.name)
        except OSError:
            pass

    groups = {}
    for g in ("scan", "ablation"):
        names = [s.name for s in RUN_SPECS if s.group == g]
        groups[g] = {
            "expected": names,
            "ok": [n for n in names if records[n]["status"] == "ok"],
            "pending": [n for n in names if records[n]["status"] != "ok"],
            "n_expected": len(names),
        }
    groups["ext20"] = {
        "expected": EXT20_NAMES,
        "ok": [n for n in EXT20_NAMES if records[n]["status"] == "ok"],
        "pending": [n for n in EXT20_NAMES if records[n]["status"] != "ok"],
        "n_expected": len(EXT20_NAMES),
    }

    effects = compute_ablation_effects(records)
    ext20_effects = compute_ext20_effects(records)
    generated_at = now_iso()

    # 警告：配置不一致 / 完整 run 缺 model_best 等
    warnings: list[str] = []
    all_names = list(dict.fromkeys([*SCAN_NAMES, *ABLATION_NAMES, *EXT20_NAMES]))
    for n in all_names:
        rec = records[n]
        if "配置与目录约定不一致" in "".join(rec["pending_reasons"]):
            warnings.append(f"{n}: " + "；".join(r for r in rec["pending_reasons"] if r.startswith("配置")))
        if rec["status"] == "ok" and not rec["files"]["model_best_pt"]:
            warnings.append(f"{n}: 训练已完成但 model_best.pt 缺失（best 指标仍以 val_loss.csv 为准）")
    if ignored:
        warnings.append("忽略的未登记目录：" + "、".join(ignored))

    summary = {
        "schema_version": SCHEMA_VERSION,
        "tool": "scripts/qwen15k_report.py",
        "generated_at": generated_at,
        "root": str(root),
        "out_dir": str(out_dir),
        "vzero_ref": VZERO_REF,
        "reference": reference,
        "groups": groups,
        "runs": records,
        "ablation_effects": effects,
        "ext20_effects": ext20_effects,
        "warnings": warnings,
        "ignored_dirs": ignored,
    }

    summary_json = out_dir / "summary.json"
    summary_json.write_text(json.dumps(json_safe(summary), ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    (out_dir / "summary.md").write_text(
        build_summary_md(records, groups, effects, ext20_effects, reference, generated_at, root, out_dir),
        encoding="utf-8")
    (out_dir / "ablation_effects.md").write_text(
        build_ablation_effects_md(effects, reference, generated_at), encoding="utf-8")
    (out_dir / "ext20_effects.md").write_text(
        build_ext20_effects_md(ext20_effects, reference, generated_at), encoding="utf-8")
    plot_val_scan(records, raw, reference, out_dir / "val_scan.png")
    plot_val_ablation(records, raw, reference, out_dir / "val_ablation.png")
    plot_val_ext20(records, raw, reference, out_dir / "val_ext20.png")

    n_ok = sum(1 for r in records.values() if r["status"] == "ok")
    print(f"[qwen15k_report] root={root}")
    print(f"[qwen15k_report] out={out_dir}")
    print(f"[qwen15k_report] reference={reference['source']} gauss={reference['gauss_shared_cov_val']:.4f}")
    print(f"[qwen15k_report] runs ok={n_ok}/{len(records)}  ablation_effects={effects['status']}  ext20_effects={ext20_effects['status']}")
    for name in ("summary.json", "summary.md", "val_scan.png", "val_ablation.png", "val_ext20.png",
                 "ablation_effects.md", "ext20_effects.md"):
        p = out_dir / name
        print(f"[qwen15k_report] saved {p} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
