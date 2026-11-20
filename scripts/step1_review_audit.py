"""Step 1 盲评作答只读审计（不改变 STEP1-FAIL，不剔除任何评审）。

用法：
  python scripts/step1_review_audit.py runs/genfloor/dit_p2_s0
输出：
  <run-dir>/blind/review_audit.json
"""
from __future__ import annotations

import csv
import datetime as dt
import itertools
import json
import os
import sys


def _read_csv(path: str) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> int:
    run_dir = sys.argv[1] if len(sys.argv) > 1 else r"runs\genfloor\dit_p2_s0"
    blind_dir = os.path.join(run_dir, "blind")
    scores_path = os.path.join(blind_dir, "blind_scores_human.csv")
    key_path = os.path.join(blind_dir, "blind_key.csv")
    out_path = os.path.join(blind_dir, "review_audit.json")

    scores = _read_csv(scores_path)
    key_rows = _read_csv(key_path)
    key = {r["image_id"]: r["arm"] for r in key_rows}
    reviewers = sorted({r["reviewer"] for r in scores})
    images = sorted({r["image_id"] for r in scores})

    by_reviewer: dict[str, dict[str, int]] = {r: {} for r in reviewers}
    invalid_values = []
    duplicates = []
    unknown = []
    seen = set()
    for row in scores:
        rev = row["reviewer"]
        img = row["image_id"]
        if (rev, img) in seen:
            duplicates.append([rev, img])
            continue
        seen.add((rev, img))
        if img not in key:
            unknown.append([rev, img])
            continue
        val = row.get("recognizable_0_1", "")
        if val not in ("0", "1"):
            invalid_values.append([rev, img, val])
            continue
        by_reviewer.setdefault(rev, {})[img] = int(val)

    per_reviewer = []
    for rev in reviewers:
        vals = by_reviewer.get(rev, {})
        target = [v for img, v in vals.items() if key.get(img) == "dit"]
        base = [v for img, v in vals.items() if key.get(img) == "base"]
        per_reviewer.append({
            "reviewer": rev,
            "n_scored": len(vals),
            "n_expected": len(images),
            "missing": sorted(set(images) - set(vals)),
            "deduplicated_rows": len([x for x in duplicates if x[0] == rev]),
            "target": {
                "n": len(target),
                "recognizable": sum(target),
                "proportion": (sum(target) / len(target)) if target else None,
            },
            "base": {
                "n": len(base),
                "recognizable": sum(base),
                "proportion": (sum(base) / len(base)) if base else None,
            },
            "notes_nonempty": sum(1 for r in scores if r["reviewer"] == rev and (r.get("notes") or "").strip()),
        })

    pair_rows = []
    for a, b in itertools.combinations(reviewers, 2):
        common = sorted(set(by_reviewer[a]) & set(by_reviewer[b]))
        agree = sum(1 for img in common if by_reviewer[a][img] == by_reviewer[b][img])
        both1 = sum(1 for img in common if by_reviewer[a][img] == 1 and by_reviewer[b][img] == 1)
        both0 = sum(1 for img in common if by_reviewer[a][img] == 0 and by_reviewer[b][img] == 0)
        a1b0 = sum(1 for img in common if by_reviewer[a][img] == 1 and by_reviewer[b][img] == 0)
        a0b1 = sum(1 for img in common if by_reviewer[a][img] == 0 and by_reviewer[b][img] == 1)
        n = len(common)
        kappa = None
        jaccard = None
        if n:
            po = agree / n
            p_a1 = sum(by_reviewer[a][img] for img in common) / n
            p_b1 = sum(by_reviewer[b][img] for img in common) / n
            pe = p_a1 * p_b1 + (1 - p_a1) * (1 - p_b1)
            if abs(1 - pe) > 1e-12:
                kappa = (po - pe) / (1 - pe)
            denom = sum(by_reviewer[a][img] or by_reviewer[b][img] for img in common)
            jaccard = (both1 / denom) if denom else None
        pair_rows.append({
            "reviewer_a": a,
            "reviewer_b": b,
            "n_common": n,
            "agree": agree,
            "agree_pct": (agree / n) if n else None,
            "cohen_kappa": kappa,
            "positive_jaccard": jaccard,
            "both_1": both1,
            "both_0": both0,
            "a1_b0": a1b0,
            "a0_b1": a0b1,
        })
    pair_rows.sort(key=lambda x: (-(x["agree_pct"] or 0), x["reviewer_a"], x["reviewer_b"]))

    strict_cluster = [r for r in per_reviewer if (r["target"]["proportion"] or 0) < 0.50]
    lenient_cluster = [r for r in per_reviewer if (r["target"]["proportion"] or 0) >= 0.50]

    audit = {
        "schema_version": "step1_review_audit_v1",
        "created_local": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "role": "只读审计：不改变 STEP1-FAIL，不剔除任何评审，不作为过门判据",
        "inputs": {
            "blind_scores_human": "blind/blind_scores_human.csv",
            "blind_key": "blind/blind_key.csv",
            "paired_analysis": "blind/paired_analysis.json",
        },
        "scope": {
            "reviewers": reviewers,
            "n_reviewers": len(reviewers),
            "n_images_total": len(images),
            "n_images_target_arm": sum(1 for v in key.values() if v == "dit"),
            "n_images_base_arm": sum(1 for v in key.values() if v == "base"),
            "n_score_rows": len(scores),
            "duplicate_rows": duplicates,
            "unknown_image_ids": unknown,
            "invalid_recognition_values": invalid_values,
        },
        "per_reviewer": per_reviewer,
        "pairwise_agreement": pair_rows,
        "clusters": {
            "target_proportion_lt_0.5": [r["reviewer"] for r in strict_cluster],
            "target_proportion_ge_0.5": [r["reviewer"] for r in lenient_cluster],
        },
        "user_visual_review_2026_11_21": {
            "source": "用户口头说明（2026-11-21）",
            "reviewer_independence": "4 名评审从未讨论，独立作答；用户已确认",
            "image_categories": [
                "完全脏图：像素块独立、割裂，按协议不可辨认",
                "场景对得上描述但主体对不上描述：按协议不可辨认",
                "场景和主体都对得上描述但有花掉的像素块：可辨认但质量差",
            ],
            "conclusion": "几乎没有“好图”（连像素块不花都做不到）；整体生成效果很差，支持 STEP1-FAIL 与负结果定位。",
        },
        "observations": [
            "4 名评审均完成 128/128 图，无缺失、无重复、无非法值、无备注；用户确认 4 人从未讨论、相互独立。",
            "评审呈 2-2 分裂：oh/zzy 目标臂可辨认率约 89–92%，111/张三约 1.6–17.2%；两组对目标臂的判断差异巨大。",
            "111 与 张三 的 raw agreement 最高（116/128=90.63%），但 both_1=0、base 均 0/64，阳性几乎为空；该高一致率是低基率伪象（Cohen's κ 接近 0），不能据此认定同一人或高质量一致。",
            "oh 与 zzy 的逐图一致率为 105/128=82.03%、both_1=53，属于阳性重叠较高的宽松/正常标尺组。",
            "human_review.html 仅使用浏览器 localStorage，没有服务端身份校验或逐图时间戳；本次审计无法核实作答时长，这是流程证据缺口。",
            "用户目视复核（2026-11-21）：4 人独立、无讨论；按“像素不花 + 主体/场景对得上”的更严格质量口径，几乎没有好图，整体效果很差。",
        ],
        "conclusion": "本审计不能证明任何评审违规，也不据此剔除评审；用户已确认评审独立性；现有 STEP1-FAIL 保持不变。用户目视复核进一步支持“整体生成效果差”的负结果定位，不构成重评依据。",
        "recommended_next": "默认按 docs/58 的 B（接受 STEP1-FAIL，转方法论/负结果）；如未来另立预注册，可把“脏图/场景对主体不对/主体场景对但有花块”三档质量分级作为辅助指标，但不改变当前 verdict。",
    }

    os.makedirs(blind_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    print(f"saved {out_path}")
    print(f"reviewers={len(reviewers)} rows={len(scores)} pairs={len(pair_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
