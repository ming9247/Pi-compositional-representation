"""P1 汇总：读取各 tokenizer 的 eval.json，按 docs/66 冻结规则输出 T1/T2 表与判读。

用法:
    D:\\Pi\\.venv\\Scripts\\python.exe scripts\\factorization_gate_report.py
输出:
    runs/factorization/summary_p1.json
    runs/factorization/summary_p1.md
"""
from __future__ import annotations

import json
import os

ROOT = r"D:\Pi"
EV = os.path.join(ROOT, "runs", "factorization", "evals")
OUT = os.path.join(ROOT, "runs", "factorization")

ARMS = [
    # (报告名, eval 目录, 说明)
    ("A2_CB", os.path.join(EV, "a2cb"), "A2-CB color-blind π-native（docs/70 修复）"),
    ("A0_pi_t", os.path.join(EV, "tokenheldout", "pi_t"), "π-T 6k（docs/63 官方 baseline）"),
    ("A0_10k", os.path.join(EV, "a0_10k"), "π-T 10k 步数匹配控制（辅助）"),
    ("A1", os.path.join(EV, "a1"), "π-T + 强 decoder（容量对照）"),
    ("A2", os.path.join(EV, "a2"), "π-native factorized"),
    ("A3_Sraw", os.path.join(EV, "a3_sraw"), "hybrid shape=raw"),
    ("A3_Snorm", os.path.join(EV, "a3_snorm"), "hybrid shape=norm"),
    ("A3_Smask", os.path.join(EV, "a3_smask"), "hybrid shape=mask+edge"),
    ("A4_TVAE", os.path.join(EV, "tokenheldout", "tvae"), "T-VAE 参考"),
]


def load(arm_dir):
    p = os.path.join(arm_dir, "eval.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def summarize(d):
    if d is None:
        return None
    rt_seen = d["roundtrip"]["seen"]
    rt_ho = d["roundtrip"]["heldout"]
    swap = d.get("swap") or {}
    probe = d.get("probe_hue") or {}
    return {
        "kind": d["meta"].get("kind"),
        "params_m": d["meta"].get("params_m"),
        "judge_cal": d["calibration"]["both_acc"],
        "seen": rt_seen["both_acc"],
        "heldout": rt_ho["both_acc"],
        "seen_psnr": rt_seen["psnr"]["mean"],
        "heldout_psnr": rt_ho["psnr"]["mean"],
        "val_psnr": d["psnr"]["val"]["mean"],
        "seen_shape": (rt_seen.get("decomp") or {}).get("shape_acc"),
        "ho_shape": (d.get("decomposition", {}).get("counter_object", {}) or {}).get("shape_acc"),
        "ho_hue": (d.get("decomposition", {}).get("counter_object", {}) or {}).get("hue_acc"),
        "probe_feature": probe.get("feature"),
        "probe_hue_seen": ((probe.get("left_hue") or {}).get("seen") if probe else None),
        "probe_hue_heldout": ((probe.get("left_hue") or {}).get("heldout") if probe else None),
        "swap_shape": swap.get("shape_fidelity") if swap.get("available") else None,
        "swap_color": swap.get("color_fidelity") if swap.get("available") else None,
        "mask_seen": (d.get("mask_iou") or {}).get("seen", {}).get("mean_iou") if d.get("mask_iou") else None,
        "mask_heldout": (d.get("mask_iou") or {}).get("heldout", {}).get("mean_iou") if d.get("mask_iou") else None,
        "tokenizer_pass": d["gates"]["tokenizer_pass"],
        "train_fail": (d.get("collapse") or {}).get("train_fail", False),
    }


def main():
    rows = {}
    for name, path, note in ARMS:
        s = summarize(load(path))
        if s:
            s["note"] = note
            rows[name] = s

    # T1 selection（docs/66 §3.1）：heldout 最高；差<0.02 时取 hue probe 泄漏更小；再取 S-mask
    t1_names = [n for n in ("A3_Sraw", "A3_Snorm", "A3_Smask") if n in rows]
    t1_winner = None
    if t1_names:
        best = max(rows[n]["heldout"] for n in t1_names)
        near = [n for n in t1_names if best - rows[n]["heldout"] < 0.02]
        def leak(n):
            v = rows[n].get("probe_hue_heldout")
            return 1.0 if v is None else v
        near.sort(key=lambda n: (leak(n), 0 if n == "A3_Smask" else 1, n))
        t1_winner = near[0]

    # T1 泄漏判读：S-raw 比 max(S-norm,S-mask) 高 >=0.10
    leak_note = None
    if all(n in rows for n in ("A3_Sraw", "A3_Snorm", "A3_Smask")):
        lr = rows["A3_Sraw"]["probe_hue_heldout"] or 0.0
        ln = rows["A3_Snorm"]["probe_hue_heldout"] or 0.0
        lm = rows["A3_Smask"]["probe_hue_heldout"] or 0.0
        leak_note = {
            "Sraw_minus_max_others": float(lr - max(ln, lm)),
            "leak_significant": bool(lr - max(ln, lm) >= 0.10),
        }

    # T2 判读（docs/66 §6）
    passes = [n for n, r in rows.items() if r["tokenizer_pass"]]
    has_a2 = "A2" in passes
    has_a3 = any(n.startswith("A3_") for n in passes)
    has_a1 = "A1" in passes
    verdict = None
    if passes:
        if has_a1 and not (has_a2 or has_a3):
            verdict = "A1_DECODER_ONLY_PASS"
        elif has_a2 or has_a3:
            verdict = "FACTORIZATION_PASS"
            if has_a1:
                verdict = "BOTH_DECODER_AND_FACTORIZATION_PASS"
        else:
            verdict = "PASS_OTHER"
    else:
        verdict = "ALL_FAIL_NEEDS_1280_FALLBACK"

    summary = {
        "protocol": "docs/66_形状颜色因子化tokenizer_预注册_v1.md",
        "arms": rows,
        "t1_selection": {"winner": t1_winner, "leak_analysis": leak_note},
        "t2_verdict": verdict,
        "t2_passes": passes,
    }
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "summary_p1.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    def fmt(x, nd=3):
        return "—" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))

    lines = [
        "# P1 Tokenizer 因子化结果汇总（自动生成）",
        "",
        "> 协议：`docs/66_形状颜色因子化tokenizer_预注册_v1.md`",
        "",
        "| 臂 | seen | heldout | swap shape | swap color | hue probe (ho) | mask IoU (ho) | params(M) | PASS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for name, _p, _note in ARMS:
        r = rows.get(name)
        if not r:
            lines.append(f"| {name} | — | — | — | — | — | — | — | — |")
            continue
        lines.append("| {n} | {s} | {h} | {ss} | {sc} | {ph} | {mi} | {pm} | {ok} |".format(
            n=name, s=fmt(r["seen"]), h=fmt(r["heldout"]),
            ss=fmt(r["swap_shape"]), sc=fmt(r["swap_color"]),
            ph=fmt(r["probe_hue_heldout"]), mi=fmt(r["mask_heldout"]),
            pm=fmt(r["params_m"], 2), ok="YES" if r["tokenizer_pass"] else "no"))
    lines += [
        "",
        f"- T1 winner：**{t1_winner}**（规则：heldout 最高，<0.02 时取 hue probe 泄漏更小，再取 S-mask）",
        f"- T1 泄漏判读：{json.dumps(leak_note, ensure_ascii=False) if leak_note else '—'}",
        f"- T2 verdict：**{verdict}**；PASS 臂：{passes or '无'}",
        "",
        "> 备注：A0_pi_t 为 docs/63 官方 6k baseline；A0_10k 是步数匹配控制（辅助臂，不替代 A0）。",
    ]
    with open(os.path.join(OUT, "summary_p1.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("saved", os.path.join(OUT, "summary_p1.json"))


if __name__ == "__main__":
    main()
