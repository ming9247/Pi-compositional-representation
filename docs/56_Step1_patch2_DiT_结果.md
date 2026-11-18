# 56 Step 1 · patch=2 / w768-d16 / 50k DiT 单臂：执行结果与裁决（模板，训练中）

> 日期：____　｜　性质：**结果文档（待回填）**　｜　预注册：[docs/55](55_Step1_patch2_DiT_预注册.md) v1.0（冻结）
> 一句话：**本文件只在 Step 1 正式 run（D1：b32 + gradient checkpointing，patch=2 / 256 token×16 / w768 / d16 / 50k）完成后填写；所有数字必须来自冻结产物（`runs/genfloor/dit_p2_s0/`），不得手改或挑选。**

## 0. 执行摘要（待回填）

- 执行档位：D1（b32 + `--grad_checkpoint`，true batch 32，`non_formal:false`；本机 4060 结果仍须 4090 复核）
- 训练：`runs/genfloor/dit_p2_s0/`（`train.log`、`loss.csv`、`val_loss.csv`、`model.pt`、`model_best.pt`、`ckpt.pt`）
- 冻结：`runs/genfloor/dit_p2_s0/freeze_manifest.json`（`git_commit=4e88a4f...`，见文件）
- verdict：`runs/genfloor/dit_p2_s0/step1_verdict.json`（唯一出口）

## 1. 训练曲线（待回填）

| 项 | 值 |
|---|---|
| 总步数 / 实际步数 | 50000 / ____ |
| 墙钟 | ____ h |
| 平均 it/s | ____ |
| best_step / best_val | ____ / ____ |
| final val | ____ |
| 峰值显存（allocated/reserved） | ____ / ____ GB |

## 2. 主判据 R（CFG 1.0 主 / CFG 2.5 只报，待回填）

| CFG | R | same-caption seed RMS median | cross-caption RMS median | 备注 |
|---|---:|---:|---:|---|
| 1.0 | ____ | ____ | ____ | 主判据（需 ≥0.30） |
| 2.5 | ____ | ____ | ____ | 只报 |

- seed 守卫：same-RMS(1.0)/1.1700 = ____（需 ≥0.90）
- R bootstrap 95% CI：____

## 3. 盲看（待回填）

- sheet：`runs/genfloor/dit_p2_s0/blind/blind_sheet.png`（Step 1 64 图 vs `dit_base_s0` 64 图；只统计 Step 1 臂）
- 评审 A：____/64 = ____（Wilson 95% CI ____）
- 评审 B：____/64 = ____（Wilson 95% CI ____）
- 判定：**待人工评分**（本期若无两名人工评审，verdict 只能 PENDING，不得写 PASS）

## 4. val-flow（辅助，不过门）

- `eval_step01` 全量 val1500：mean/median/std = ____ / ____ / ____（`eval_step01/val1500_best.json`）
- 与 `dit_base_s0` 逐图配对 Δ：mean = ____，CI95 = ____（`eval_step01/val1500_vs_base.json`）

## 5. 唯一裁决（待回填）

| 条件 | 判定 |
|---|---|
| R(1.0) ≥ 0.30 | ☐ |
| 盲看 ≥ 50%（两名评审均） | ☐ |
| seed 守卫 ≥ 0.90×1.1700 | ☐ |
| **verdict（来自 `step1_verdict.json`）** | **PENDING** |

## 6. 诚实边界

1. 本机 4060 D1（b32+gradient checkpointing）不是正式 4090 复现；按 docs/55 §10，本机结果须 4090 b32 复核后才可正式引用。
2. patch=2 的收益是结构性推断（docs/54 §3）；本协议是组合升级（patch/width/depth/步数/batch），不能归因到单一变量。
3. qwen15k 是 Qwen-Image 合成域、256²；不外推真实照片域或更高分辨率。
4. 单 seed（seed0 / init0 / data20240101）；无 seed 方差，不得写成"显著优于"任何基线。
5. 盲看主观性：64 图/评审的 Wilson CI 约 ±12 个百分点；接近 50% 时按两名评审均≥50% 保守判。
6. val-flow 不是生成质量；本协议不拿 val-flow 单独裁决。

## 7. 产物路径清单（待回填实际文件）

- `runs/genfloor/dit_p2_s0/freeze_manifest.json`
- `runs/genfloor/dit_p2_s0/train.log` / `loss.csv` / `val_loss.csv`
- `runs/genfloor/dit_p2_s0/model.pt` / `model_best.pt` / `ckpt.pt`
- `runs/genfloor/dit_p2_s0/eval_step01/val1500_best.json` / `val1500_vs_base.json`
- `runs/genfloor/dit_p2_s0/eval_cfg/s0_cfg_r.json` + `cfg1.0/`、`cfg2.5/`
- `runs/genfloor/dit_p2_s0/blind/blind_sheet.png` / `blind_key.csv` / `blind_scores.csv` / `blind_manifest.json`
- `runs/genfloor/dit_p2_s0/step1_verdict.json`
- `runs/genfloor/dit_p2_s0/deviation_log.md`（无偏离）
