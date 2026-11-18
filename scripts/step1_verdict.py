"""Step 1 唯一出口判定脚本（docs/55_Step1_patch2_DiT_预注册.md §0.2 / §0.3）。

读取评估工具链产物：
  - ``--r_json``      eval_b0_cfg_sweep.py 输出的 s0_cfg_r.json（arms["1.0"]/["2.5"],
                      same_caption_seed_rms / cross_caption_rms / guard_ref_cfg1.0_same_rms）
  - ``--blind_key``   make_blind_sheet.py 的 blind_key.csv（image_id,arm,caption,seed,file）
  - ``--blind_scores``评审分数 csv（reviewer,image_id,recognizable_0_1,notes），可能不存在
  - ``--val_json``    可选：eval_step01.py 的 JSON，只作辅助报告，不参与过门

判据（冻结口径，docs/55 §0.2）：
  ① R_pass      = R_CFG1.0 >= 0.30
  ② Guard_pass  = same_caption_seed_rms(CFG1.0).median / guard_ref >= 0.90
                  （guard_ref 取 s0_cfg_r.json 的 guard_ref_cfg1.0_same_rms；
                   缺失时 Guard_pass=null；也可用 --guard_ref 显式覆盖）
  ③ Blind_pass  = 目标臂 64 图盲看；每名评审各自的 recognizable 比例 >= 0.50
                  （docs/55 §5.2 要求两名评审均 >=50%，报告合并比例 + Wilson 95% CI）
  verdict: PASS 当且仅当三项都 True；任一 False → FAIL；有 null 且无 False → PENDING。

额外报告（不改变判据）：
  - R 的 caption 分组 bootstrap 95% CI（固定 seed 20240101、默认 1000 次）：
    若提供 --r_latents_dir（或能从 s0_cfg_r.json 同目录自动找到 cfg1.0/<arm> 的
    latents.npy + meta.json），按 docs/55 §5.1 重算并报 CI；找不到则报 null。
  - CFG 2.5 的 R（只报数，不参与判决）
  - --val_json 的 val-flow 摘要（辅助）
  - 所有输入文件的 SHA256、计数、时间戳

用法::

    D:\\Pi\\.venv\\Scripts\\python.exe scripts\\step1_verdict.py ^
        --r_json runs\\genfloor\\dit_p2_s0\\eval_cfg\\s0_cfg_r.json ^
        --blind_key runs\\genfloor\\dit_p2_s0\\blind\\blind_key.csv ^
        --blind_scores runs\\genfloor\\dit_p2_s0\\blind\\blind_scores.csv ^
        --val_json runs\\genfloor\\dit_p2_s0\\eval_step01\\val1500_best.json ^
        --out runs\\genfloor\\dit_p2_s0\\step1_verdict.json

说明：
  - 盲看目标臂默认取 key 中第一个「非 baseline」臂（臂名含 ``base`` 视为 baseline）；
    若 key 里有多个非 baseline 臂（如 dit + setgen），必须用 ``--arm`` 显式指定。
  - D2（b16×grad_accum2）执行档：加 ``--execution_tier D2``，protocol_verdict 会加
    ``LOCAL-`` 前缀并标 ``non_formal: true``（docs/55 §0.3）。
  - 发生 S1–S6 STOP 时传 ``--stop_reason``；§8 前置门失败时传 ``--invalid_reason``。
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

R_THRESHOLD = 0.30
GUARD_RATIO_THRESHOLD = 0.90
GUARD_REF_1_1700 = 1.1700
GUARD_ABS_FLOOR_1_053 = 1.053
BLIND_THRESHOLD = 0.50
BLIND_EXPECTED_N = 64


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _resolve(path: str) -> str:
    if not path:
        return path
    return path if os.path.isabs(path) else os.path.abspath(os.path.join(ROOT, path))


def _sha256_file(path: str) -> str | None:
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(path: str):
    if not path or not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _num(x) -> float | None:
    try:
        if x is None:
            return None
        return float(x)
    except (TypeError, ValueError):
        return None


def _wilson(k: int, n: int, z: float = 1.959963984540054) -> list[float] | None:
    """Wilson score 95% CI（手写公式；k/n 比例）。"""
    if n <= 0:
        return None
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, center - half), min(1.0, center + half)]


def _rms(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a, np.float32) - np.asarray(b, np.float32)) ** 2)))


def _metric_node(arms: dict, cfg_key: str) -> dict:
    """从 s0_cfg_r.json 的 arms 取一个 CFG 节点，兼容键名 1.0 / "1.0"。"""
    if not isinstance(arms, dict):
        return {}
    node = arms.get(cfg_key)
    if node is None:
        node = arms.get(float(cfg_key)) if cfg_key.replace(".", "", 1).isdigit() else None
    return node if isinstance(node, dict) else {}


def _r_summary(node: dict) -> dict:
    """把 arms[cfg] 节点整理成判定要用到的字段。"""
    same = node.get("same_caption_seed_rms") or {}
    cross = node.get("cross_caption_rms") or {}
    R = _num(node.get("R"))
    return {
        "available": bool(node),
        "cfg": node.get("cfg"),
        "n_images": node.get("n_images"),
        "n_captions": node.get("n_captions"),
        "R": R,
        "same_caption_seed_rms": same,
        "cross_caption_rms": cross,
        "same_caption_seed_rms_median": _num(same.get("median")),
        "cross_caption_rms_median": _num(cross.get("median")),
    }


# ---------------------------------------------------------------------------
# R bootstrap（按 caption 分组；只报告，不改变判据）
# ---------------------------------------------------------------------------
def _auto_r_latents_dir(r_json_path: str, r_json: dict) -> str:
    base = os.path.dirname(os.path.abspath(r_json_path))
    ckpt = str(r_json.get("ckpt") or "")
    arm = ckpt.split("=", 1)[0].strip() if "=" in ckpt else "dit"
    candidates = [
        os.path.join(base, "cfg1.0", arm),
        os.path.join(base, "cfg1.0", "dit"),
    ]
    for c in candidates:
        if os.path.isfile(os.path.join(c, "latents.npy")) and os.path.isfile(os.path.join(c, "meta.json")):
            return c
    return ""


def _bootstrap_r_from_latents(latents_dir: str, n_boot: int, seed: int) -> dict:
    """按 caption 分组对 R 做 bootstrap（docs/55 §5.1）。

    R = median(同 seed 跨 caption latent RMS) / median(同 caption 换 seed latent RMS)。
    重采样单位 = caption（32 条，有放回）；同 caption 的 same-RMS 对随 caption 一起重采样；
    cross-RMS 在重采样后去重 caption 集合内按 seed 计算，避免重复 caption 产生人工 0 距离。
    """
    result = {"available": False, "latents_dir": latents_dir or None,
              "n_boot": int(n_boot), "seed": int(seed), "group": "caption"}
    if not latents_dir:
        result["reason"] = "未提供 --r_latents_dir，且未能从 s0_cfg_r.json 同目录自动定位 cfg1.0/<arm>"
        return result
    lat_path = os.path.join(latents_dir, "latents.npy")
    meta_path = os.path.join(latents_dir, "meta.json")
    if not (os.path.isfile(lat_path) and os.path.isfile(meta_path)):
        result["reason"] = f"缺少 {lat_path} 或 {meta_path}"
        return result
    lat = np.load(lat_path).astype(np.float32)
    meta = _load_json(meta_path)
    if not isinstance(meta, list) or len(meta) != len(lat):
        result["reason"] = f"meta.json 与 latents.npy 长度不一致（{len(meta) if isinstance(meta, list) else 'N/A'} vs {len(lat)}）"
        return result

    cap_order: list[str] = []
    cap_seed_idx: dict[str, dict[int, int]] = {}
    seeds: list[int] = []
    for i, m in enumerate(meta):
        if not isinstance(m, dict) or "caption" not in m or "seed" not in m:
            result["reason"] = f"meta[{i}] 缺少 caption/seed 字段"
            return result
        cap = str(m["caption"])
        sd = int(m["seed"])
        if cap not in cap_seed_idx:
            cap_order.append(cap)
            cap_seed_idx[cap] = {}
        cap_seed_idx[cap][sd] = i
        if sd not in seeds:
            seeds.append(sd)
    seeds = sorted(seeds)
    n_caps = len(cap_order)
    if n_caps < 2 or len(seeds) < 2:
        result["reason"] = f"caption/seed 太少（n_captions={n_caps}, n_seeds={len(seeds)}），无法 bootstrap"
        return result
    for cap in cap_order:
        missing = [s for s in seeds if s not in cap_seed_idx[cap]]
        if missing:
            result["reason"] = f"caption 缺少 seed {missing}: {cap[:40]!r}"
            return result

    # cap_lat[ci, si] -> latent
    cap_lat = np.stack([
        np.stack([lat[cap_seed_idx[cap][s]] for s in seeds], axis=0)
        for cap in cap_order
    ], axis=0)  # (n_caps, n_seeds, ...)
    n_seeds = len(seeds)

    # 同 caption 内 seed 两两 RMS（与 eval_b0_cfg_sweep.py 的 same 对集合一致）
    same_pairs: list[np.ndarray] = []
    all_same: list[float] = []
    for ci in range(n_caps):
        vals = [_rms(cap_lat[ci, i], cap_lat[ci, j])
                for i in range(n_seeds) for j in range(i + 1, n_seeds)]
        same_pairs.append(np.asarray(vals, dtype=np.float64))
        all_same.extend(vals)

    # 每个 seed 的跨 caption 距离矩阵（复用，bootstrap 采样子矩阵即可）
    dist = np.zeros((n_seeds, n_caps, n_caps), dtype=np.float64)
    all_cross: list[float] = []
    for si in range(n_seeds):
        for i in range(n_caps):
            for j in range(i + 1, n_caps):
                r = _rms(cap_lat[i, si], cap_lat[j, si])
                dist[si, i, j] = dist[si, j, i] = r
                all_cross.append(r)

    med_same = float(np.median(all_same))
    med_cross = float(np.median(all_cross))
    R_point = (med_cross / med_same) if med_same > 0 else None

    rng = np.random.default_rng(int(seed))
    boot: list[float] = []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n_caps, size=n_caps)
        # 同 caption：随重采样 caption 取对应 same-pair 数组
        same_vals = np.concatenate([same_pairs[i] for i in idx]) if len(idx) else np.asarray([])
        # 跨 caption：对去重后的 caption 集合按 seed 取距离矩阵上三角
        uniq = np.unique(idx)
        if uniq.size < 2 or same_vals.size == 0:
            continue
        tri_m = np.triu_indices(uniq.size, 1)
        cross_vals = np.concatenate([dist[si][np.ix_(uniq, uniq)][tri_m]
                                     for si in range(n_seeds)])
        ms = float(np.median(same_vals))
        mc = float(np.median(cross_vals))
        if ms > 0 and np.isfinite(mc):
            boot.append(mc / ms)

    result.update({
        "available": True,
        "n_images": int(len(lat)),
        "n_captions": int(n_caps),
        "n_seeds": int(n_seeds),
        "same_pairs_n": int(len(all_same)),
        "cross_pairs_n": int(len(all_cross)),
        "same_caption_seed_rms_median_recomputed": med_same,
        "cross_caption_rms_median_recomputed": med_cross,
        "R_point_recomputed": R_point,
        "n_boot_effective": int(len(boot)),
        "ci95_R": ([float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
                   if len(boot) >= 2 else None),
    })
    if result["ci95_R"] is None:
        result["reason"] = f"有效 bootstrap 次数不足（{len(boot)}）"
    return result


# ---------------------------------------------------------------------------
# 盲看
# ---------------------------------------------------------------------------
def _parse_binary(v) -> int | None:
    s = str(v or "").strip().lower()
    if s in ("1", "1.0", "true", "yes", "y", "是", "可辨认"):
        return 1
    if s in ("0", "0.0", "false", "no", "n", "否", "不可辨认"):
        return 0
    return None


def _is_baseline_arm(name: str) -> bool:
    return "base" in name.lower()


def _read_key(key_path: str) -> tuple[dict, list[str], dict]:
    """读 blind_key.csv -> (image_id -> row, 臂出现顺序, 每臂行数)。"""
    rows: dict[str, dict] = {}
    arms_order: list[str] = []
    counts: dict[str, int] = {}
    duplicate_ids: list[str] = []
    with open(key_path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            iid = str(r.get("image_id", "")).strip()
            arm = str(r.get("arm", "")).strip()
            if not iid or not arm:
                continue
            if iid in rows:
                duplicate_ids.append(iid)
            rows[iid] = {"image_id": iid, "arm": arm,
                         "caption": r.get("caption"), "seed": r.get("seed"),
                         "file": r.get("file")}
            if arm not in counts:
                arms_order.append(arm)
                counts[arm] = 0
            counts[arm] += 1
    if duplicate_ids:
        # 保留最后一条；重复 id 由上层记 warning
        pass
    return rows, arms_order, {"counts": counts, "duplicates": sorted(set(duplicate_ids))}


def _assess_blind(args) -> dict:
    out: dict = {
        "available": False,
        "Blind_pass": None,
        "threshold": BLIND_THRESHOLD,
        "expected_images_per_arm": int(args.blind_expected_n),
        "min_reviewers_required": int(args.min_reviewers),
    }
    key_path = _resolve(args.blind_key) if args.blind_key else ""
    scores_path = _resolve(args.blind_scores) if args.blind_scores else ""
    if not args.blind_scores:
        out["reason"] = "未提供 --blind_scores（盲评未完成）→ Blind=null"
        return out
    if not os.path.isfile(scores_path):
        out["reason"] = f"blind_scores 不存在: {scores_path} → Blind=null"
        return out
    if not key_path or not os.path.isfile(key_path):
        out["reason"] = "blind_scores 存在但 blind_key 缺失/不存在 → 无法揭盲，Blind=null"
        return out

    key_rows, arms_order, key_meta = _read_key(key_path)
    out["arms_in_key"] = key_meta["counts"]
    out["arms_order"] = arms_order
    if key_meta["duplicates"]:
        out.setdefault("warnings", []).append(f"blind_key 有重复 image_id: {key_meta['duplicates'][:10]}")

    # 目标臂选择
    target = (args.arm or "").strip()
    if target:
        if target not in key_meta["counts"]:
            out["reason"] = f"--arm={target!r} 不在 blind_key 臂列表中: {arms_order}"
            return out
    elif len(arms_order) == 1:
        target = arms_order[0]
    else:
        baselines = [a for a in arms_order if _is_baseline_arm(a)]
        non_baseline = [a for a in arms_order if a not in baselines]
        if len(non_baseline) == 1:
            target = non_baseline[0]
        elif not non_baseline:
            out["reason"] = f"blind_key 只有 baseline 臂 {baselines}，无目标臂；请用 --arm"
            return out
        else:
            out["reason"] = (f"blind_key 有多个非 baseline 臂 {non_baseline}，无法确定目标臂；"
                             f"请用 --arm 显式指定")
            return out
    out["target_arm"] = target
    target_ids = {iid for iid, r in key_rows.items() if r["arm"] == target}
    out["n_key_images_target"] = len(target_ids)
    if len(target_ids) != int(args.blind_expected_n):
        out["reason"] = (f"目标臂 {target!r} 在 key 中有 {len(target_ids)} 图，"
                         f"不等于冻结口径 {args.blind_expected_n} → Blind=null")
        out["Blind_pass"] = None
        return out

    # 读评分并按 image_id 合并
    by_reviewer: dict[str, list[tuple[str, int]]] = {}
    seen_pairs: set[tuple[str, str]] = set()
    invalid_values = 0
    duplicate_scores = 0
    unknown_ids = 0
    non_target_arm_rows = 0
    all_key_ids = set(key_rows)
    with open(scores_path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            iid = str(r.get("image_id", "")).strip()
            if iid not in all_key_ids:
                if iid:
                    unknown_ids += 1
                continue
            if iid not in target_ids:
                non_target_arm_rows += 1
                continue
            val = _parse_binary(r.get("recognizable_0_1"))
            if val is None:
                invalid_values += 1
                continue
            reviewer = str(r.get("reviewer", "")).strip() or "(blank)"
            pair = (reviewer, iid)
            if pair in seen_pairs:
                duplicate_scores += 1
                continue
            seen_pairs.add(pair)
            by_reviewer.setdefault(reviewer, []).append((iid, val))

    out["counts"] = {
        "target_key_images": len(target_ids),
        "score_rows_for_target_arm": sum(len(v) for v in by_reviewer.values()),
        "score_rows_non_target_arm": non_target_arm_rows,
        "invalid_recognition_values": invalid_values,
        "duplicate_score_rows": duplicate_scores,
        "score_rows_unknown_image_id": unknown_ids,
        "reviewers": len(by_reviewer),
    }
    if not by_reviewer:
        out["reason"] = "blind_scores 中没有目标臂的有效 0/1 评分 → Blind=null"
        return out

    reviewers = []
    complete_reviewers = []
    failed_complete = []
    partial_reviewers = []
    all_judgments: list[int] = []
    for reviewer in sorted(by_reviewer):
        vals = by_reviewer[reviewer]
        scored_ids = {iid for iid, _ in vals}
        missing = target_ids - scored_ids
        k = int(sum(v for _, v in vals))
        n = len(vals)
        prop = (k / n) if n else None
        complete = (n == int(args.blind_expected_n) and not missing)
        item = {
            "reviewer": reviewer,
            "n_scored": n,
            "n_expected": int(args.blind_expected_n),
            "n_missing": len(missing),
            "complete_64": bool(complete),
            "recognizable": k,
            "proportion": prop,
            "wilson95": _wilson(k, n),
            "pass_ge_0.50": bool(prop is not None and prop >= BLIND_THRESHOLD),
        }
        reviewers.append(item)
        all_judgments.extend(v for _, v in vals)
        if complete:
            complete_reviewers.append(item)
            if not item["pass_ge_0.50"]:
                failed_complete.append(reviewer)
        else:
            partial_reviewers.append(reviewer)

    combined_k = int(sum(all_judgments))
    combined_n = len(all_judgments)
    out["reviewers"] = reviewers
    out["combined"] = {
        "n_judgments": combined_n,
        "recognizable": combined_k,
        "proportion": (combined_k / combined_n) if combined_n else None,
        "wilson95": _wilson(combined_k, combined_n),
    }
    out["counts"]["complete_reviewers"] = len(complete_reviewers)
    out["counts"]["partial_reviewers"] = len(partial_reviewers)

    warnings = out.setdefault("warnings", [])
    if invalid_values:
        warnings.append(f"blind_scores 有 {invalid_values} 行无法解析为 0/1（已忽略）")
    if duplicate_scores:
        warnings.append(f"blind_scores 有 {duplicate_scores} 行重复 (reviewer,image_id)（保留首行）")
    if any(r["reviewer"] == "(blank)" for r in reviewers):
        warnings.append("blind_scores 存在 reviewer 为空的行（正式评审必须填写姓名/代号）")

    if failed_complete:
        out["Blind_pass"] = False
        out["reason"] = f"评审 {failed_complete} 的可辨认比例 < {BLIND_THRESHOLD}"
    elif len(complete_reviewers) >= int(args.min_reviewers) and not partial_reviewers:
        out["Blind_pass"] = True
        out["reason"] = (f"{len(complete_reviewers)} 名评审各自完成 {args.blind_expected_n} 图，"
                         f"比例均 ≥ {BLIND_THRESHOLD}")
    else:
        out["Blind_pass"] = None
        out["reason"] = (f"需要至少 {args.min_reviewers} 名完成 {args.blind_expected_n} 图的评审；"
                         f"当前完整 {len(complete_reviewers)} 名、未完成 {len(partial_reviewers)} 名 → PENDING")
    out["available"] = True
    return out


# ---------------------------------------------------------------------------
# val-flow 辅助
# ---------------------------------------------------------------------------
def _val_aux(val_path: str) -> dict | None:
    if not val_path or not os.path.exists(val_path):
        return None
    d = _load_json(val_path) or {}
    loss = d.get("loss") or {}
    ck = d.get("ckpt") or {}
    data = d.get("data") or {}
    return {
        "path": val_path,
        "sha256": _sha256_file(val_path),
        "loss": {k: loss.get(k) for k in ("mean", "median", "std", "pooled", "min", "max", "n")},
        "val_n": data.get("val_n"),
        "val_batch": data.get("val_batch"),
        "val_seed": data.get("val_seed"),
        "steps_done": ck.get("steps_done"),
        "param_sha256": ck.get("param_sha256"),
        "device": d.get("device"),
        "note": "辅助报告：val-flow 不作生成质量/过门判据（docs/55 §5.4）",
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Step 1 唯一出口判定（docs/55 §0.2/§0.3）：R≥0.30 + seed 守卫≥0.90×ref + 盲看≥50%",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--r_json", required=True, help="eval_b0_cfg_sweep.py 的 s0_cfg_r.json")
    ap.add_argument("--blind_key", default="", help="make_blind_sheet.py 的 blind_key.csv")
    ap.add_argument("--blind_scores", default="", help="评审分数 csv（reviewer,image_id,recognizable_0_1,notes）；可不存在")
    ap.add_argument("--val_json", default="", help="可选：eval_step01.py 的 JSON（只作辅助）")
    ap.add_argument("--out", required=True, help="输出 step1_verdict.json")
    ap.add_argument("--arm", default="", help="盲看目标臂；留空则取唯一非 baseline 臂（臂名含 base 视为 baseline）")
    ap.add_argument("--guard_ref", type=float, default=None,
                    help="覆盖 guard_ref；缺省用 s0_cfg_r.json 的 guard_ref_cfg1.0_same_rms")
    ap.add_argument("--blind_expected_n", type=int, default=BLIND_EXPECTED_N,
                    help="每臂冻结盲看图数（docs/55 §5.2 = 64）")
    ap.add_argument("--min_reviewers", type=int, default=2, help="盲看至少需要的完整评审数（docs/55 = 2）")
    ap.add_argument("--r_latents_dir", default="", help="cfg1.0 目标臂目录（含 latents.npy/meta.json），用于 R bootstrap")
    ap.add_argument("--n_boot", type=int, default=1000, help="R 的 caption 分组 bootstrap 次数")
    ap.add_argument("--boot_seed", type=int, default=20240101, help="R bootstrap 固定种子（docs/55 §5.1）")
    ap.add_argument("--execution_tier", default="", choices=["", "D0", "D1", "D2"],
                    help="执行档；D2 时 protocol_verdict 加 LOCAL- 前缀并标 non_formal")
    ap.add_argument("--stop_reason", default="", help="S1–S6 STOP 原因；提供则 verdict=STOP")
    ap.add_argument("--invalid_reason", default="", help="§8 前置门失败原因；提供则 verdict=INVALID")
    args = ap.parse_args()

    if args.n_boot <= 0:
        ap.error("--n_boot 必须 > 0")
    if args.min_reviewers <= 0:
        ap.error("--min_reviewers 必须 > 0")
    if args.blind_expected_n <= 0:
        ap.error("--blind_expected_n 必须 > 0")

    t_start = _dt.datetime.now(_dt.timezone.utc)
    r_json_path = _resolve(args.r_json)
    if not os.path.isfile(r_json_path):
        raise SystemExit(f"ERROR: --r_json 不存在: {r_json_path}")
    r_json = _load_json(r_json_path)
    if not isinstance(r_json, dict):
        raise SystemExit(f"ERROR: --r_json 不是合法 JSON dict: {r_json_path}")

    arms = r_json.get("arms") or {}
    r10 = _r_summary(_metric_node(arms, "1.0"))
    r25 = _r_summary(_metric_node(arms, "2.5"))

    warnings: list[str] = []
    # ---- ① R ----
    r_pass = False
    r_error = None
    if not r10["available"]:
        r_error = "s0_cfg_r.json 缺少 arms['1.0']"
    elif r10["R"] is None or not math.isfinite(float(r10["R"])):
        r_error = "R(1.0) 为 null/非有限值（分母为 0 或统计缺失）→ FAIL(ERROR)"
    elif r10["same_caption_seed_rms_median"] is None or r10["same_caption_seed_rms_median"] <= 0:
        r_error = "same_caption_seed_rms.median 缺失或 ≤0 → FAIL(ERROR)"
    else:
        r_pass = bool(r10["R"] >= R_THRESHOLD)
    if r_error:
        warnings.append(f"R ERROR: {r_error}")

    # ---- ② seed 守卫 ----
    same10 = r10["same_caption_seed_rms_median"]
    guard_ref = args.guard_ref if args.guard_ref is not None else _num(r_json.get("guard_ref_cfg1.0_same_rms"))
    guard_ref_source = "--guard_ref" if args.guard_ref is not None else "s0_cfg_r.guard_ref_cfg1.0_same_rms"
    guard_ratio = (same10 / guard_ref) if (same10 is not None and guard_ref not in (None, 0)) else None
    guard_error = bool(same10 is not None and same10 < 1e-6)
    if guard_error:
        guard_pass = False
        warnings.append("seed 坍塌：same_caption_seed_rms.median < 1e-6 → FAIL(ERROR)")
    elif guard_ratio is None or not math.isfinite(float(guard_ratio)):
        guard_pass = None
        warnings.append("guard_ref 缺失或比值非有限 → Guard_pass=null → verdict 降级为 PENDING")
    else:
        guard_pass = bool(guard_ratio >= GUARD_RATIO_THRESHOLD)

    # ---- ③ 盲看 ----
    blind = _assess_blind(args)
    warnings.extend(blind.pop("warnings", []) or [])

    # ---- R bootstrap（只报告） ----
    r_dir = _resolve(args.r_latents_dir) if args.r_latents_dir else _auto_r_latents_dir(r_json_path, r_json)
    r_boot = _bootstrap_r_from_latents(r_dir, args.n_boot, args.boot_seed)
    if r_boot.get("available") and r10["R"] is not None and r_boot.get("R_point_recomputed") is not None:
        diff = abs(float(r_boot["R_point_recomputed"]) - float(r10["R"]))
        r_boot["abs_diff_vs_reported_R"] = diff
        if diff > 1e-4:
            warnings.append(f"R bootstrap 重算点估计与 s0_cfg_r.json 的 R 差 {diff:.3e} >1e-4（检查 latents 目录是否同一次采样）")
    elif not r_boot.get("available"):
        warnings.append(f"R bootstrap CI 不可用：{r_boot.get('reason')}")

    # ---- 归档判定 ----
    checks = {"R_pass": r_pass, "Guard_pass": guard_pass, "Blind_pass": blind.get("Blind_pass")}
    false_keys = [k for k, v in checks.items() if v is False]
    null_keys = [k for k, v in checks.items() if v is None]
    if false_keys:
        verdict = "FAIL"
        reason = f"任一 False: {false_keys}"
    elif null_keys:
        verdict = "PENDING"
        reason = f"无 False 但有 null: {null_keys}"
    else:
        verdict = "PASS"
        reason = "R_pass / Guard_pass / Blind_pass 全部 True"

    # STOP / INVALID 优先级高于 PASS/FAIL（docs/55 §0.3）
    if args.invalid_reason:
        verdict = "INVALID"
        reason = f"§8 前置门失败: {args.invalid_reason}"
    elif args.stop_reason:
        verdict = "STOP"
        reason = f"S1–S6 STOP: {args.stop_reason}"

    protocol_verdict = {
        "PASS": "STEP1-PASS", "FAIL": "STEP1-FAIL", "PENDING": "PENDING",
        "STOP": "STEP1-STOP", "INVALID": "INVALID",
    }[verdict]
    non_formal = args.execution_tier == "D2"
    if non_formal and protocol_verdict.startswith("STEP1-"):
        protocol_verdict = "LOCAL-" + protocol_verdict

    counts = {
        "r_cfg1.0_images": r10.get("n_images"),
        "r_cfg1.0_captions": r10.get("n_captions"),
        "r_cfg2.5_images": r25.get("n_images"),
        "blind_key_images_target": blind.get("n_key_images_target"),
        "blind_reviewers_total": blind.get("counts", {}).get("reviewers") if blind.get("counts") else None,
        "blind_reviewers_complete": blind.get("counts", {}).get("complete_reviewers") if blind.get("counts") else None,
        "blind_valid_judgments": blind.get("combined", {}).get("n_judgments") if blind.get("combined") else None,
    }

    out = {
        "schema_version": "step1_verdict_v1",
        "created_utc": t_start.isoformat(timespec="seconds"),
        "generated_by": {
            "script": os.path.abspath(__file__),
            "sha256": _sha256_file(os.path.abspath(__file__)),
        },
        "protocol": {
            "doc": "docs/55_Step1_patch2_DiT_预注册.md",
            "doc_sha256": _sha256_file(_resolve("docs/55_Step1_patch2_DiT_预注册.md")),
            "sections": ["§0.2 判定规则", "§0.3 唯一归档矩阵", "§5.1 R bootstrap", "§5.2 盲看"],
            "R_threshold": R_THRESHOLD,
            "guard_ratio_threshold": GUARD_RATIO_THRESHOLD,
            "guard_ref_reference_constant": GUARD_REF_1_1700,
            "guard_absolute_floor_reference": GUARD_ABS_FLOOR_1_053,
            "blind_threshold": BLIND_THRESHOLD,
            "blind_images_per_arm": int(args.blind_expected_n),
            "blind_reviewers_required": int(args.min_reviewers),
        },
        "inputs_sha256": {
            "r_json": _sha256_file(r_json_path),
            "blind_key": _sha256_file(_resolve(args.blind_key)) if args.blind_key else None,
            "blind_scores": _sha256_file(_resolve(args.blind_scores)) if args.blind_scores else None,
            "val_json": _sha256_file(_resolve(args.val_json)) if args.val_json else None,
            "r_latents": _sha256_file(os.path.join(r_dir, "latents.npy")) if r_dir else None,
            "r_meta": _sha256_file(os.path.join(r_dir, "meta.json")) if r_dir else None,
        },
        "inputs_paths": {
            "r_json": r_json_path,
            "blind_key": _resolve(args.blind_key) if args.blind_key else None,
            "blind_scores": _resolve(args.blind_scores) if args.blind_scores else None,
            "val_json": _resolve(args.val_json) if args.val_json else None,
            "r_latents_dir": r_dir or None,
        },
        "r": {
            "cfg1.0": {
                **r10,
                "R_pass": r_pass,
                "R_error": r_error,
                "threshold": R_THRESHOLD,
                "role": "主判据（唯一）",
            },
            "cfg2.5": {
                **r25,
                "role": "辅助报告：只报数，不参与过门（docs/55 §0.2）",
                "would_pass_if_used": (None if r25["R"] is None else bool(r25["R"] >= R_THRESHOLD)),
            },
            "formula": "R = median(同 seed 跨 caption latent RMS) / median(同 caption 换 seed latent RMS)",
            "bootstrap_by_caption": r_boot,
        },
        "guard": {
            "same_caption_seed_rms_median_cfg1.0": same10,
            "guard_ref": guard_ref,
            "guard_ref_source": guard_ref_source,
            "ratio": guard_ratio,
            "threshold_ratio": GUARD_RATIO_THRESHOLD,
            "Guard_pass": guard_pass,
            "error_same_rms_lt_1e-6": guard_error,
            "same_rms_ge_1.053_reference": (same10 is not None and same10 >= GUARD_ABS_FLOOR_1_053),
            "note": "Guard 防退化换分；比值口径按 task-3/docs/55 §0.2（0.90×guard_ref）",
        },
        "blind": blind,
        "checks": checks,
        "counts": counts,
        "verdict": verdict,
        "verdict_reason": reason,
        "protocol_verdict": protocol_verdict,
        "non_formal": bool(non_formal),
        "execution_tier": args.execution_tier or None,
        "stop_reason": args.stop_reason or None,
        "invalid_reason": args.invalid_reason or None,
        "val_flow_aux": _val_aux(_resolve(args.val_json)) if args.val_json else None,
        "warnings": warnings,
        "notes": [
            "PASS 只授权正式复现（4090 b32）+ 下一阶段预注册，不授权任何架构主张（docs/55 §0.4）。",
            "D2 结果一律 non_formal；本脚本 protocol_verdict 会加 LOCAL- 前缀（docs/55 §0.3）。",
            "R 的 bootstrap CI 只报告、不改变阈值；CFG2.5 的 R 不能替代 CFG1.0（docs/55 §0.2）。",
        ],
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(f"[step1_verdict] R(1.0)={r10['R']} R_pass={r_pass} | "
          f"guard ratio={guard_ratio} Guard_pass={guard_pass} | "
          f"Blind_pass={blind.get('Blind_pass')}")
    print(f"[step1_verdict] verdict={verdict} ({protocol_verdict}) reason={reason}")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
