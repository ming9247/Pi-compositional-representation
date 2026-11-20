# 56 Step 1 · patch=2 / w768-d16 / 50k DiT 单臂：执行结果与裁决

> 生成时间：2026-11-21T01:33:36+08:00　｜　性质：**结果文档（由 `scripts/step1_report.py` 从冻结产物自动生成；PENDING = 文件/字段缺失，不代表结果）**
> 预注册：[55_Step1_patch2_DiT_预注册.md](55_Step1_patch2_DiT_预注册.md) v1.0　｜　数据源：`runs/genfloor/dit_p2_s0`
> 一句话：**在「20k 步 / 12k 图 / 64 token / 84M」这一档的本机非正式结论（docs/53 §10）指向"生成地板未过"之后，Step 1 用一个更强的 DiT 单臂把 token 带宽拉回标准（patch 4→2，256 token × 16 维），同时把容量升到 w768/d16、把预算拉到 50k；它不评架构，只回答"这条栈在 qwen15k 合成域 / 256² / 12k 训练图预算内能不能生成可辨认、且对 caption 有反应的图像"，为后续任何 π vs DiT 比较造一把可复用的尺子。**

## 0. 执行摘要
| 项 | 值 | 来源 |
|---|---|---|
| 执行档位 | D1 | freeze_manifest.json / status.json |
| non_formal | false | freeze_manifest.json |
| 协议版本 | v1.0 | docs/55_Step1_patch2_DiT_预注册.md |
| git_commit | 4e88a4fd55c6512d0a5102371a73468f603fa5b3 | freeze_manifest.json |
| git_status_clean | true | freeze_manifest.json |
| 训练开始 (UTC) | 2026-11-18T16:08:14+00:00 | status.json / freeze_manifest.json |
| 训练结束 (UTC) | 2026-11-19T07:26:47+00:00 | status.json |
| 实际步数（截至生成） | 50000 | status.json progress.step / val_loss.csv 末点 |
| 计划步数 | 50000 | status.json progress.total |
| 墙钟（日历，含睡眠） | 15.309 h（55113 s） | status.json:wall_sec_calendar |
| 训练日志累计（含睡眠，非日历） | 15.268 h（54966 s） | status.json:wall_sec |
| 睡眠停顿（本地） | 2026-11-19T07:39:08+08:00 → 2026-11-19T10:01:00+08:00（2.364 h / 8512 s） | status.json:sleep / Windows Kernel-Power 506/507 |
| 有效训练墙钟（剔除睡眠） | 12.904 h（46454 s） | status.json:wall_sec_active |
| 平均 it/s（日历，含睡眠） | 0.907 | status.json:it_per_s_calendar |
| 平均 it/s（训练日志累计，含睡眠） | 0.910 | status.json progress.it_per_s |
| 平均 it/s（有效训练，剔除睡眠） | 1.076 | status.json:it_per_s_active |
| preflight it/s（参考） | 0.800 | freeze_manifest.json preflight |
| preflight 50k 估算（参考） | 17.36 h | freeze_manifest.json preflight |
| 峰值显存 allocated | 6.23 GB | status.json / freeze_manifest.preflight |
| 峰值显存 reserved | 6.56 GB | status.json / freeze_manifest.preflight |
| status | completed | status.json |

- **口径更正（2026-11-21）**：`status.json:note` 曾把睡眠记为 “~03:44–10:02”（约 6.3 h），为记录错误（原记录：`OS sleep paused training ~03:44-10:02; powercfg standby/hibernate disabled at 10:03; training resumed.`）。Windows Kernel-Power 事件显示实际睡眠为 **2026-11-19 07:39:08 → 10:01:00（2h21m52s = 8,512 s = 2.364 h）**；`train.log` step 21000（elapsed 25,930 s = 本地 07:20:24）→ step 22000（elapsed 35,727 s = 本地 10:03:41）的 9,797 s gap 可精确拆为 1,124 s 睡前计算 + 8,512 s 睡眠 + 161 s 醒后计算。日历墙钟（`ended_utc − started_utc`）= 55,113 s = **15.309 h / 0.907 it/s**；`train.log` 累计（含睡眠）= 54,966 s = 15.268 h / 0.910 it/s；有效训练（54,966 − 8,512）= 46,454 s = **12.904 h / 1.076 it/s**。此项**不影响任何过门数字或 verdict**；详见 `deviation_log.md` D3。

**冻结启动命令**

```powershell
$py = D:\Pi\.venv\Scripts\python.exe ; cd D:\Pi ; & $py -u scripts\train_v2_fast.py --arm dit --data runs\real\qwen15k\latents.npy --split_json runs\real\qwen15k\split_v2.json --text_npz runs\real\qwen15k\text_emb.npz --patch 2 --text_mask --text_dropout 0.1 --text_dropout_mode sample --steps 50000 --batch 32 --lr 1e-4 --width 768 --depth 16 --heads 8 --val_every 1000 --val_batch 32 --val_max 0 --save_best --ema_decay 0.999 --ema_every 10 --seed 0 --init_seed 0 --data_seed 20240101 --log_every 1000 --ckpt_every 5000 --max_hours 60 --grad_checkpoint --out runs\genfloor\dit_p2_s0 ;  ; 
```

## 1. 训练曲线
| 项 | 值 | 来源 |
|---|---|---|
| val_loss 采样点数 | 50 | val_loss.csv |
| 首点 | step 1000 / 1.949439 | val_loss.csv |
| 末点 | step 50000 / 0.970780 | val_loss.csv |
| 最小 val | 0.922285 @ step 34000 | val_loss.csv |
| best_step | 34000 | val_loss.csv（min val 对应步） |
| Δ（末−首） | -0.978659 | val_loss.csv |

- `loss.csv`：存在（50000 行数据）
- `train.log`：存在（16670 bytes）

## 2. 主判据 R（CFG 1.0 主 / CFG 2.5 只报）
| CFG | R | same-caption seed RMS median | cross-caption RMS median | 判定 |
|---|---|---|---|---|
| 1.0 | 0.6582 | 1.0619 | 0.6990 | PASS（主判据 R≥0.30） |
| 2.5 | 1.0357 | 1.0645 | 1.1025 | 只报（不参与过门） |
- seed 守卫：same-RMS(1.0)/1.1700 = **0.9076**（需 ≥0.90，PASS；基准来自 docs/55 §5.3）
- R bootstrap 95% CI（按 caption 分组，1000 次）：**[0.6092, 0.7070]**（来源：step1_verdict.json）

## 3. 盲看
- 目标臂：`dit`；key 臂计数：dit=64, base=64；目标臂 image 数：64
| reviewer | 可辨认 k/n | 比例 | Wilson 95% CI | 判定 |
|---|---|---|---|---|
| 111 | 11/64 | 17.19% | [0.0988, 0.2821] | FAIL |
| oh | 59/64 | 92.19% | [0.8298, 0.9662] | PASS |
| zzy | 57/64 | 89.06% | [0.7910, 0.9460] | PASS |
| 张三 | 1/64 | 1.56% | [0.0028, 0.0833] | FAIL |
- 盲看判定：**FAIL**（至少一名完整评审的可辨认比例 < 50%；expected n=64）
- sheet：`runs/genfloor/dit_p2_s0/blind/blind_sheet.png` 存在

- **辅助分析（同一评审内横向配对，不过门）**：同一评审对同一 `caption × seed` 的 dit 与 base 配对比较，评审个人严格度在配对内抵消；**本分析不改变 §5 的绝对分裁决**（docs/55 §5.2）。
| reviewer | 目标 k/n | 基线 k/n | 差 | 目标胜 | 基线胜 | McNemar 精确 p |
|---|---|---|---|---|---|---|
| 111 | 11/64 | 0/64 | +17.19pp | 11 | 0 | 0.0010 |
| oh | 59/64 | 8/64 | +79.69pp | 51 | 0 | <0.0001 |
| zzy | 57/64 | 5/64 | +81.25pp | 53 | 1 | <0.0001 |
| 张三 | 1/64 | 0/64 | +1.56pp | 1 | 0 | 1.0000 |
- 配对数：64；全部评审在配对内更偏好目标臂：true（来源：`blind/paired_analysis.json`，脚本 `scripts/step1_blind_paired_analysis.py`）。
- 解读：绝对分较低的评审（如 111、张三）在配对内仍给目标臂更高分，说明其低分更多来自个人严格的可辨认标尺，而非认为目标臂劣于基线；但该分析**不能替代** §5.2 的绝对可辨认硬门。
- **用户目视复核（2026-11-21，辅助，不过门）**：4 名评审从未讨论，独立作答；用户已确认；几乎没有“好图”（连像素块不花都做不到）；整体生成效果很差，支持 STEP1-FAIL 与负结果定位。（详见 `blind/review_audit.json`）

## 4. val-flow（辅助，不过门）
- 主模型（`eval_step01/val1500_best.json`）：mean=0.922285 / median=0.945855 / std=0.197248 / pooled=0.922285
- 基线 `dit_base_s0`：mean=1.092983（来源：eval_step01/val1500_vs_base.json:compare.loss）
- 配对 Δ（definition=loss_b - loss_a（negative = ckpt_b lower/better））：mean=0.170698，CI95=[0.1650, 0.1764]
- 说明：val-flow 只作辅助，不参与 Step 1 过门（docs/55 §5.4）。

## 5. 唯一裁决
| 条件 | 检查 | 值 |
|---|---|---|
| R(1.0) ≥ 0.30 | true | 0.6582 |
| 盲看 ≥ 50%（两名评审均） | false | FAIL |
| seed 守卫 ≥ 0.90×1.1700 | true | 1.0619 |
- **verdict（来自 step1_verdict.json）**：**STEP1-FAIL**
- verdict 字段：`FAIL`；原因：任一 False: ['Blind_pass']
- execution_tier=D1，non_formal=false

## 6. 诚实边界（摘自 docs/55 §10）
1. **本机 4060 的 b16/D2 结果一律 `non_formal:true`**：不是正式对照，不得作为正式结论引用；正式引用需 4090 b32 + 冻结 manifest 复现（docs/54 §8 同款边界）。
2. **patch=2 的收益是结构性推断**：docs/54 §3 的"每步 5–7×"是外推，未在本项目实测；Step 1 可能 PASS 也可能 FAIL，协议不预设结果。
3. **qwen15k 是 Qwen-Image 合成分布、256²**：所有结论只适用于该数据/分辨率；不得外推真实照片域、其他数据分布或更高分辨率。
4. **R 是 caption 敏感度代理，不是语义正确率**：docs/53 §9.3 已证 CFG 可把 R 从 0.148 刷到 0.411 而图仍不可辨认；因此本协议把"盲看 ≥50%"设为与 R 并列的硬门，**禁止只看 R 下结论**。
5. **组合升级不可归因**：Step 1 同时改 patch/width/depth/步数/batch；PASS 不能写成"patch=2 的功劳"，FAIL 不能写成"patch=2 无效"；真正的变量拆解需另立多臂预注册。
6. **单 seed**：只有 seed 0（init 0 / data 20240101）；没有 seed 方差，PASS 的点估计不是效应量；禁止把单 seed 结果写成"显著优于"任何基线。
7. **盲评主观性**：64 图/臂 + 两名评审的 Wilson CI 约 ±12 个百分点；若比例接近 50%，按"两名评审均≥50%"保守判；最终以正式复现的盲评复核为准。
8. **val-flow 不是生成质量**：docs/43 §10 / docs/53 §10 已证 val-flow 可下降而图仍不可辨认；本协议不拿 val-flow 单独裁决。
9. **D2 的 b16×grad_accum2 只是等效 batch 的工程近似**：若实现/烟测不通过（§4.3），不得用它冒充 b32；其结论一律 non_formal。
10. **不改变既有 NO-GO**：docs/50（C2 重建）、docs/52（F1 generation）继续有效；本协议不翻案、不把 Step 1 的 PASS/FAIL 解释为对函数基元或集合生成的原则性判决。
11. **若 Step 0 的 mask A/B 后续显示 `--text_mask` 不是主因**：Step 1 仍按本协议执行（mask 开），因为 Step 1 要回答的是"带宽+容量"而非"mask 归因"；不得把 Step 1 的结果回溯解释成 mask 的功劳/责任。
12. **预注册本身的可执行性依赖 `eval_step01.py` 与冻结 manifest**：若两者未就绪，任何"结果"都只是 smoke，不得进入结果文档的正式表。

## 7. 产物路径清单
| 路径（相对 run-dir） | 状态 |
|---|---|
| `freeze_manifest.json` | ✅ 存在 |
| `status.json` | ✅ 存在 |
| `val_loss.csv` | ✅ 存在 |
| `loss.csv` | ✅ 存在 |
| `train.log` | ✅ 存在 |
| `model.pt` | ✅ 存在 |
| `model_best.pt` | ✅ 存在 |
| `ckpt.pt` | ✅ 存在 |
| `eval_step01/val1500_best.json` | ✅ 存在 |
| `eval_step01/val1500_vs_base.json` | ✅ 存在 |
| `eval_cfg/s0_cfg_r.json` | ✅ 存在 |
| `eval_cfg/cfg1.0/dit` | ✅ 存在（目录） |
| `eval_cfg/cfg2.5/dit` | ✅ 存在（目录） |
| `blind/blind_manifest.json` | ✅ 存在 |
| `blind/blind_key.csv` | ✅ 存在 |
| `blind/blind_scores.csv` | ✅ 存在 |
| `blind/blind_sheet.png` | ✅ 存在 |
| `blind/paired_analysis.json` | ✅ 存在 |
| `blind/review_audit.json` | ✅ 存在 |
| `step1_verdict.json` | ✅ 存在 |
| `deviation_log.md` | ✅ 存在 |
| `docs/55_Step1_patch2_DiT_预注册.md` | ✅ 存在 |

## 8. PENDING / 缺失清单
- 无（全部输入文件存在且可读）。
