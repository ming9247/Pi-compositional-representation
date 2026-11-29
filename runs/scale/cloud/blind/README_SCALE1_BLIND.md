# Scale-1 盲评（π 327M vs DiT 314M）· 使用说明

## 文件
- `runs/scale/cloud/blind/scale1_blind_review.html` — **自包含判断题页（15.9MB，128 题：两臂各 16cap×4seed=64，随机混排、隐藏来源）**。发给评审，浏览器直接打开即可，无需联网/服务器。
- 汇总脚本：`scripts/scale1_aggregate_blind.py`
- 生成脚本：`scripts/m3b_make_blind_combined.py`

## 判据（docs/82 v1.0）
- 唯一可用门：**16cap×4seed 人工盲评 per-caption 可辨 ≥50%**。
- 口径：每张图问"能否辨认出 caption 描述的主体/场景"（只判可辨，不判画质好看）；同一 caption 的 4 个 seed **任一判"是"即该 caption 可辨**。
- 评审：建议 **5 名独立评审**（与 M3 一致）；**不做多数票翻盘，不事后剔除**；报告每评审率 + 合并率 + Wilson CI + 评审间 κ。

## 流程
1. 把 `scale1_blind_review.html` 发给评审（微信/邮件/网盘均可，单文件）。
2. 评审打开 → 填名字 → 逐张点"是/否"（快捷键 1/2；进度自动存 localStorage，可中断续做）→ 做完点 **"导出结果 JSON"** 回传。
3. 收齐 5 份 JSON（含 `reviewer` 与逐条 `answers[{arm,cap_idx,seed,yes}]`）。
4. 汇总：
```bash
python scripts/scale1_aggregate_blind.py \
  --rev R1=path/R1.json --rev R2=path/R2.json --rev R3=path/R3.json \
  --rev R4=path/R4.json --rev R5=path/R5.json \
  --out runs/scale/cloud/blind/scale1_verdict.json
```
输出：每臂 per-caption 可辨率（合并 + Wilson 95% CI）、每评审率、Fleiss κ、`USABLE/NOT-USABLE`（≥50%）、以及 DiT−π 的配对 caption-bootstrap 95% CI。

## 判读
- **每臂 `USABLE` = per-caption 合并率 ≥50%**（docs/82 判据）。两臂分别读；`paired_dit_minus_pi` 给"DiT 相对 π"的配对差（**仅描述，不作架构判决**）。
- 若 5 人分歧大（κ 低），如实报告分布，不剔除评审、不改判据。
- 本页为**人评**；AI 预筛（若有）只作历史参考，不替代本 verdict。

## 备注
- 混排随机种子 `20261126`（脚本内固定），臂别隐藏；完成后页面才显示分臂统计（事后揭盲，可接受）。
- 切勿把臂别信息透露给评审；评审只据图判断。
- 产物落地后建议：`docs/83 §4`、`docs/84`、`docs/85` 的"人工盲评待评审"处回填 verdict。
