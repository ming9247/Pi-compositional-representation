# Step 1 偏离日志（docs/55 v1.0）

- 协议：`docs/55_Step1_patch2_DiT_预注册.md` v1.0（冻结于 2026-11-18）
- 执行档位：**D1**（b32 + `--grad_checkpoint`，true batch 32；本机 4060 结果按协议须 4090 复核）
- 偏离：**无**。D0 在 20 步 preflight 中因 `peak_allocated=10.39GB`（WDDM 换页、0.104 it/s）被 §4.2 判为不可用；D1 按 §4.1 预登记档位执行，属于协议内选择，不属于偏离。
- 预检查记录：
  - D0：`runs/genfloor/dit_p2_s0/_preflight/bench_D0.json`
  - D1：`runs/genfloor/dit_p2_s0/_preflight/bench_D1.json`
  - P1 对齐：`runs/genfloor/dit_p2_s0/preflight/eval_step01_align.json`（mean=1.103572 vs best_val=1.1035718619823456，<1e-6）
  - 磁盘：`runs/genfloor/dit_p2_s0/preflight/disk.txt`（177 GB free）

---

## 2026-11-20 补记：盲评与裁决的修复（由审计发现触发）

### D1. 盲看评审：AI 预筛 → 4 名人工评审

- **背景**：原 `step1_verdict.json`（2026-11-19T08:01:24Z）的盲看由 `AI-reviewer-A`/`AI-reviewer-B` 完成，`Blind_pass=true`，给出 `STEP1-PASS`。协议 §5.2 要求"human blind review / 两名评审"，AI 评审不满足该硬条件，`STEP1-PASS` 不成立。
- **处置**：
  - 原 AI 评分保留为 `blind/blind_scores_AI_prescreen.bak.csv`（SHA256=247c6fc0…），原裁决保留为 `step1_verdict_AI_prescreen.bak.json`，仅作预筛存档，不作正式判据。
  - 用冻结的 `blind_sheet.png`/`blind_key.csv`（未改动）由 **4 名人工评审**（`111`、`oh`、`zzy`、`张三`）独立打分；每人均完成 128 图、无重复/无效/缺失。
  - 合并产物 `blind/blind_scores_human.csv`（512 行），并复制为规范路径 `blind/blind_scores.csv`；人类评分为唯一正式判据。
  - 用 `scripts/step1_verdict.py`（带 `--guard_ref 1.1700 --blind_scores … --execution_tier D1`，全程日志 `verdict_human.log`）重跑唯一裁决，结果 `STEP1-FAIL`（盲看未过门）。
  - `docs/56` 由 `scripts/step1_report.py` 重新自动生成（日志 `report_human.log`），不再手工插入任何定性文字。
- **评审人数偏离说明**：协议 §5.2 登记为"两名评审"；本次实际使用 4 名。`step1_verdict.py` 的规则是"任一完整评审 <50% 即 FAIL"，4 名全过才 PASS，属**更保守**执行，不放松门限；但评审人数与预注册不一致，须在此登记。4 名中 `oh`(92.19%)、`zzy`(89.06%) 过门，`111`(17.19%)、`张三`(1.56%) 未过，`Blind_pass=false`。
- **数据质量提示（不作剔除依据）**：`张三` 在目标臂 64 图仅 1 张判 1、基线臂 0/64；`111` 目标臂 11/64、基线臂 0/64。两人评分模式异常偏低，但不事后剔除（协议禁止为改判而挑评审）；若确认为未认真作答，须另立新预注册重做盲评。

### D4. 报告生成器加入配对辅助分析（不改变裁决）

- 为解释"不同评审可辨认标尺宽严不一"，新增 `scripts/step1_blind_paired_analysis.py`（只读，输出 `blind/paired_analysis.json`）：同一评审在同一 `caption × seed` 上对 dit/base 配对比较，评审个人严格度在配对内抵消。
- `scripts/step1_report.py` 增加 `read_paired()` 与 §3 末尾的"辅助分析（同一评审内横向配对，不过门）"表；该节显式声明**不改变 §5 的绝对分裁决**（docs/55 §5.2）。`step1_report.py` 不在 `freeze_manifest.files_sha256` 冻结清单内，改动不影响冻结产物。
- `docs/56` 重新由脚本生成（`report_human.log`，strict_missing=0）。裁决仍为 `STEP1-FAIL`（R 与守卫 PASS、盲看绝对分 FAIL）；配对分析只是辅助证据：4/4 评审在配对内偏好目标臂，3 名统计显著（McNemar 精确 p<0.05），张三 1 vs 0 不显著。
- 结论口径：配对分析支持"目标臂相对旧基线有提升"，但**不能替代** §5.2 绝对可辨认硬门；要把它升格为正式判据需另立预注册。

### D2. 裁决翻转的无日志重跑（历史记录）

- 自动流水线日志 `eval_all.log`/`eval_all_status.json`（2026-11-19T07:35:08Z）记录的 `step1_verdict.py` 调用**未带 `--blind_scores`**，输出 `Blind_pass=None / verdict=PENDING`。
- 当前（修复前）`step1_verdict.json` 创建于 08:01:24Z、`Blind_pass=true`，来自另一次未记录的调用。该次重跑无日志可追溯。
- 本次（D1）重跑已补全日志 `verdict_human.log`；该历史缺口如实记录，不掩盖。

### D3. 冻结元数据与命令行一致性

- `freeze_manifest.json` 的 `environment.bf16=null`（生成器为 CPU-only，未探测），协议 §8.2 schema 期望 `bf16:true`；训练实际为 bf16 autocast（`train_v2_fast.py` 实现）。
- 启动命令相对 §3.3 模板的差异：`--max_hours 48→60`、新增 `--grad_checkpoint`（D1 档，§4.1 授权）、尾部 ` ;  ; `。完整实际命令已在 `docs/56` §0 贴出；差异在此登记。
- `train.log` 首行为 `[split] train=12000 val=1500 (from 15000)`，非冻结命令逐字行（§3.3 要求）；冻结命令保存在 `freeze_manifest.json:command` 与 `train_cmd.txt`。
- `status.json` note 原记 "OS sleep paused training ~03:44–10:02"（约 6.3h），为记录错误：03:44 时训练仍在正常推进（train.log step 12000 elapsed=13014s→本地 03:45:08），且 step 20000→25000 全段 gap 仅 13,354s（3.709h）＜6.3h，原记录算术上不可能。Windows System 日志显示 07:39:08 Kernel-Power 506（Sleep Button）进入新型待机、10:01:00 507（Input Keyboard）退出，实际睡眠 **2h21m52s = 8,512s = 2.364h**。train.log step 21000（elapsed=25930s，本地 07:20:24）→ step 22000（elapsed=35727s，本地 10:03:41）的 9,797s gap = **1,124s 睡前计算 + 8,512s 睡眠 + 161s 醒后计算**，逐秒对齐。已按此更正 `status.json:note`，并补 `note_original` / `sleep` / `wall_sec_calendar=55,113` / `wall_sec_active=46,454` / `it_per_s_calendar=0.907` / `it_per_s_active=1.076` 字段；`wall_sec=54,966` 与 `it_per_s=0.910` 为 train.log 累计口径（非严格日历），保留原值。墙钟/步数/任何过门数字均不受影响。

### D5. 盲评语义与用户目视复核补充（2026-11-21，非协议偏离）

- **评审独立性澄清**：用户确认 4 名评审在打分过程中从未讨论、彼此独立；此前把 `111`/`张三` 的高 raw 一致率解释为“同源风险”不成立，保留为“评审标尺严格度差异”（raw 90.62% 是低基率伪象，Cohen's κ≈−0.015）。
- **用户目视分类**：①完全脏图（像素块独立割裂，按协议不可辨认）；②场景对得上描述但主体对不上（按协议不可辨认）；③场景+主体都对得上但有花掉像素块（可辨认但质量差）。用户结论：几乎没有“好图”，整体效果很差。
- **口径**：协议 §5.2 的“可辨认”只要求辨认出 caption 描述的主体/场景，不等于“图像质量好/无伪影”；上述观察支持 `STEP1-FAIL` 与负结果定位，**不构成重评依据**，也不改变任何过门数字。
