# qwen15k 最终审计报告（14 run 完整版）

> 审计员：run-auditor（独立审计，只读）
> 审计时间：2026-11-14 02:16（Asia/Shanghai）
> 审计范围：`scan_pi_op_20k`、`scan_dit_ref_20k` + 8 个 10k 消融 cell + 4 个 20k ext20 cell = **14 个 run**
> 方式：只读 `val_loss.csv` / `loss.csv` / `train_console.log` / `model.pt` / `model_best.pt` / `report/summary.json` / `report/*.md`，CPU numpy 独立重算；**未运行训练、未占用 GPU、未修改 scripts/docs/runs 训练目录**
> 独立结果文件：`D:\Pi\runs\_qwen15k\audit\final_audit_check.out.json`（更新版 `final_audit_check.py` 覆盖 14 run；`n_complete=14/14`，`summary_report.n_mismatches=0`，`stale_possible=false`）

## 0. 结论摘要

**14/14 run 全部完成，审计通过：无 fail；`report/summary.json` 与独立重算 0 处数字不一致；无 NaN；所有 loss.csv 步数完整（10k/20k 精确）；所有 model.pt 大小正常（约 342–347 MiB）。**

关键事实：

- scan：`scan_pi_op_20k = 1.111663 @ 20000`、`scan_dit_ref_20k = 1.084222 @ 20000`（两者 final 同值；20/20 val 点）。
- 10k 消融：`abl_p0_o1_g0=1.494368`、`abl_p0_o1_g1=1.495926`、`abl_p1_o1_g0=1.526720`、`abl_p1_o1_g1=1.524731`；与 report 一致。
- ext20：`abl20_p0_o0_g1=1.885574@8000`（**collapse/degenerate**，final 2.003017）、`abl20_p0_o1_g1=1.112382@20000`、`abl20_p1_o1_g0=1.076545@20000`、`abl20_p1_o1_g1=1.076205@20000`。
- **10k/20k 的 pos 效应符号确实翻转**：10k stable_subset pos = **+0.030579**（Fourier 更差），20k ext20 pos = **−0.035648**（Fourier 更好）；这是由 CSV 重算得到的真实数据事实，不是报告 bug。详见 §3。
- **预算截断：14 个 run 中 10 个 best_step == steps**（scan 2 + 10k 5 + ext20 3）；所有这类 best 都是预算端点，不是收敛最优点。
- **collapse 3 个 / degenerate 4 个**：10k 的 `abl_p0_o0_g0`、`abl_p1_o0_g0`，以及 ext20 的 `abl20_p0_o0_g1` 为 collapse；`abl_p1_o0_g1` 为额外 degenerate（best 1.9624 > 1.9）。
- `summary.json.warnings` 只剩 `忽略的未登记目录：audit`（本审计目录自身）；最终文档建议忽略该目录。

## 1. 逐 run 独立重算

### 1.1 scan + 10k 消融（10 个 run）

| run | steps | val点数 | best_val | best_step | final_val | 末200 train | 塌陷 | 退化 | 预算截断 |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| scan_pi_op_20k | 20000 | 20 | 1.111663 | 20000 | 1.111663 | 0.9780 | 否 | 否 | 是 ⚠️ |
| scan_dit_ref_20k | 20000 | 20 | 1.084222 | 20000 | 1.084222 | 0.9449 | 否 | 否 | 是 ⚠️ |
| abl_p0_o0_g0 | 10000 | 10 | 1.960381 | 3000 | 2.024300 | 2.0059 | **是** | **是** | 否 |
| abl_p0_o0_g1 | 10000 | 10 | 1.651786 | 10000 | 1.651786 | 1.1935 | 否 | 否 | 是 ⚠️ |
| abl_p0_o1_g0 | 10000 | 10 | 1.494368 | 10000 | 1.494368 | 1.0319 | 否 | 否 | 是 ⚠️ |
| abl_p0_o1_g1 | 10000 | 10 | 1.495926 | 10000 | 1.495926 | 1.0337 | 否 | 否 | 是 ⚠️ |
| abl_p1_o0_g0 | 10000 | 10 | 1.820598 | 9000 | 1.844657 | 2.0060 | **是** | **是** | 否 |
| abl_p1_o0_g1 | 10000 | 10 | 1.962363 | 2000 | 1.982884 | 1.8502 | 否 | **是** | 否 |
| abl_p1_o1_g0 | 10000 | 10 | 1.526720 | 10000 | 1.526720 | 0.9877 | 否 | 否 | 是 ⚠️ |
| abl_p1_o1_g1 | 10000 | 10 | 1.524731 | 10000 | 1.524731 | 0.9879 | 否 | 否 | 是 ⚠️ |

### 1.2 ext20（4 个 20k run，外加 scan 参考 cell）

| run | pos/op/geo | steps | val点数 | best_val | best_step | final_val | 末200 train | 塌陷 | 退化 | 预算截断 | Δ vs 10k |
|---|---|---|---:|---:|---:|---:|---:|---|---|---|---:|
| scan_pi_op_20k（参考） | none/bounded/off | 20000 | 20 | 1.111663 | 20000 | 1.111663 | 0.9780 | 否 | 否 | 是 ⚠️ | −0.3827 vs `abl_p0_o1_g0` |
| abl20_p0_o0_g1 | none/legacy/cap | 20000 | 20 | 1.885574 | 8000 | 2.003017 | 2.0010 | **是** | **是** | 否 | +0.2338 vs `abl_p0_o0_g1` |
| abl20_p0_o1_g1 | none/bounded/cap | 20000 | 20 | 1.112382 | 20000 | 1.112382 | 0.9852 | 否 | 否 | 是 ⚠️ | −0.3835 vs `abl_p0_o1_g1` |
| abl20_p1_o1_g0 | fourier/bounded/off | 20000 | 20 | 1.076545 | 20000 | 1.076545 | 0.9473 | 否 | 否 | 是 ⚠️ | −0.4502 vs `abl_p1_o1_g0` |
| abl20_p1_o1_g1 | fourier/bounded/cap | 20000 | 20 | 1.076205 | 20000 | 1.076205 | 0.9476 | 否 | 否 | 是 ⚠️ | −0.4485 vs `abl_p1_o1_g1` |

> `abl20_p0_o0_g1` 的 best 在 CSV 为 **1.885574@8000**（Lead 备忘中的 1.885573 是 1e-6 级显示差异；report/summary.json 也是 1.885574）。它 10k 时 `abl_p0_o0_g1=1.651786` 曾被列为稳定 cell，但 20k schedule 下最终 collapse；这是 ext20 的关键新信息。

## 2. 与最终 `summary.json` / 报告核对

- `report/summary.json` 生成时间 **2026-11-14T02:13:10**，晚于最后 `model.pt` 02:12:59；`stale_possible=false`。
- 14 个 run 的 `status` 均为 **ok**；`summary_report.record_mismatches = []`，即：
  - `best_val` / `best_step` / `final_val` / `n_val_points` / `n_train_points` / `train_last200` / `collapse` / `degenerate` 全部与独立重算一致；
  - 独立读取每个 `model_best.pt` 的 `best_val/best_step`，与 `val_loss.csv` 重算值一致；
  - 每个 `model.pt` 的 `steps_done` 等于设计 steps（10k/20k）。
- **loss.csv 完整性**：scan 两臂各 20,000 行、8 个 10k cell 各 10,000 行、4 个 ext20 各 20,000 行（均不含表头且精确）；`val_loss.csv` 点数分别 20/10/20，精确等于 steps/1000。
- **无 NaN/inf**：所有 14 个 run 的 `train_has_nan=false`、`val_has_nan=false`；`train_console.log` 末行均 `RESULT: OK`。
- **文件大小**：所有 `model.pt` 358,389,944–363,931,153 bytes（**341.8–347.1 MiB**）；`model_best.pt` 同量级；`ckpt.pt` 约 1.43–1.45 GB，均正常。
- `summary.json.warnings` **只有一项**：`忽略的未登记目录：audit`（本审计目录触发）；没有训练/配置类 warning。最终文档可忽略 `audit` 目录，或在 report 忽略名单加入它。

## 3. ext20 effects 与 10k/20k 结论变化

### 3.1 `ext20_effects.md` 数值核对

| 效应 | 报告值（md） | 独立复算 | 结论 |
|---|---:|---:|---|
| pos（fourier − none，仅 op=bounded） | −0.0356 | **−0.035648**（none 均值 1.112023，fourier 均值 1.076375） | pass |
| geo（cap − off，仅 op=bounded） | +0.0002 | **+0.000189**（off 均值 1.094104，cap 均值 1.094294） | pass |
| op（bounded − legacy，仅 p0） | −0.7739 | **−0.773911**（1.111663 − 1.885574） | pass（但见 §3.3） |
| Δ vs 10k：scan vs `abl_p0_o1_g0` | −0.3827 | **−0.382705** | pass |
| Δ vs 10k：`abl20_p0_o0_g1` vs `abl_p0_o0_g1` | +0.2338 | **+0.233788** | pass |
| Δ vs 10k：`abl20_p0_o1_g1` vs `abl_p0_o1_g1` | −0.3835 | **−0.383544** | pass |
| Δ vs 10k：`abl20_p1_o1_g0` vs `abl_p1_o1_g0` | −0.4502 | **−0.450175** | pass |
| Δ vs 10k：`abl20_p1_o1_g1` vs `abl_p1_o1_g1` | −0.4485 | **−0.448526** | pass |

### 3.2 pos 符号翻转的证据链（数据事实，不是报告 bug）

1. **10k profile（stable_subset，op=bounded 的 4 个 cell）**：
   - pos=none：`abl_p0_o1_g0=1.494368`、`abl_p0_o1_g1=1.495926` → 均值 **1.495147**
   - pos=fourier：`abl_p1_o1_g0=1.526720`、`abl_p1_o1_g1=1.524731` → 均值 **1.525726**
   - pos effect = **+0.030579**（Fourier 更差）
2. **20k ext20（同样 op=bounded 的稳定 cell）**：
   - pos=none：`scan_pi_op_20k=1.111663`（none/bounded/off）+ `abl20_p0_o1_g1=1.112382`（none/bounded/cap） → 均值 **1.112023**
   - pos=fourier：`abl20_p1_o1_g0=1.076545` + `abl20_p1_o1_g1=1.076205` → 均值 **1.076375**
   - pos effect = **−0.035648**（Fourier 反而更好）
3. **预算变化是解释变量**：从 10k 到 20k，none 组两个 cell 分别改善 **−0.3827 / −0.3835**，fourier 组两个 cell 改善 **−0.4502 / −0.4485**——Fourier 在更长预算下收益更大，导致 10k 的“Fourier 更差”在 20k 反转为“Fourier 更好”。
4. 结论：**10k/20k 预算改变 pos 结论**（10k +0.0306 → 20k −0.0356）；两边都是单 seed、单预算的端点比较，不是报告计算错误。最终文档必须同时给出两个预算并标注 budget 截断，不能只用其中一个预算下的 pos 符号下结论。

### 3.3 geo 与 op 的注意事项

- **geo**：10k stable_subset = **−0.000215**（约 −0.0002），20k ext20 = **+0.000189**（约 +0.0002），两次都接近 0 → geo cap 在两个预算下都是中性操作；这一结论相对稳健。
- **op**：10k 纯稳定配对 `abl_p0_o0_g1` vs `abl_p0_o1_g1` = **−0.1559**（1.495926−1.651786）；但 ext20 的 op = −0.773911 是 `scan_pi_op_20k`（bounded）对 `abl20_p0_o0_g1`（legacy+geo cap），而后者在 20k 下 **collapse**（final 2.003，末200 2.001）——该 op 值**包含 legacy 的塌陷/防塌陷收益，不是纯算子质量效应**。不要把 −0.7739 当作“bounded 算子比 legacy 好 0.77”的模块结论；纯配对证据仍只有 10k 的 −0.1559（n=1 对）。

## 4. 图表与文件核对

- `val_scan.png`（1152×672，82,234 bytes，02:13:10）：两条曲线分别收于 ~1.11/1.08，best 标注 1.1117/1.0842@20k；与 CSV 一致。
- `val_ablation.png`（1344×768，137,548 bytes，02:13:10）：8 条消融曲线端点/峰谷与 CSV 一致（p0_o0_g0 在 8k 附近约 2.18；bounded 四条收于 1.49–1.53）。
- `val_ext20.png`（1344×768，115,063 bytes，02:13:10）：实际打开核对：`abl20_p0_o0_g1`（legacy+cap）从 ~1.97 降到 ~1.89@8k 后回升到 ~2.00@20k；`abl20_p0_o1_g1` 收于 ~1.11；`abl20_p1_o1_g0/g1` 收于 ~1.076；与 CSV 端点一致。
- 所有 14 个 run 的 `model.pt`/`model_best.pt` 大小正常（见 §2）；ext20 四个 run 的 `loss.csv` 均 20,000 行、`val_loss.csv` 20 点、无 NaN、`RESULT: OK`。

## 5. 发现的问题（按严重度）

### fail（阻断）
- **无**。

### warn
- **W1｜10/14 run 为预算截断（best_step == steps）**：scan 2 个（两臂都 20k）、10k 5 个（`abl_p0_o0_g1`、`abl_p0_o1_g0`、`abl_p0_o1_g1`、`abl_p1_o1_g0`、`abl_p1_o1_g1`）、ext20 3 个（`abl20_p0_o1_g1`、`abl20_p1_o1_g0`、`abl20_p1_o1_g1`）。best 都只是预算端点；不能表述为“收敛/最终最优”，尤其 scan 20k 与 ext20 bounded 组仍在下降。
- **W2｜3 collapse / 4 degenerate**：10k `abl_p0_o0_g0`、`abl_p1_o0_g0` collapse；ext20 `abl20_p0_o0_g1` 在 20k schedule 下 collapse（10k 时 `abl_p0_o0_g1` 还未 collapse）；`abl_p1_o0_g1` best 1.9624 >1.9 degenerate。报告 stable_subset 已排除，结论必须沿用其 5 个 stable cell 的范围。
- **W3｜pos 效应符号随预算翻转**：10k stable_subset +0.0306 → 20k ext20 −0.0356；是数据事实，不是报告 bug。**不得把 10k 的“Fourier 更差”当作最终架构结论**；20k 也只是单 seed、20k 预算，仍需复核。
- **W4｜ext20 op −0.7739 被 collapsed legacy cell 污染**：仅 `abl20_p0_o0_g1` vs scan 一对，不能当作纯算子质量差；唯一相对干净的 op 证据是 10k `abl_p0_o0_g1` vs `abl_p0_o1_g1 = −0.1559`（n=1 对，统计功效有限）。
- **W5｜单 seed、单预算**：所有 run 仅 seed 0；ext20 只有 20k 一档，10k 只有 10k 一档；不能给出跨 seed 置信区间。报告已注明“复核性质，不能替代 10k 全消融统计功效”，最终文档也需要保留这句。

### info
- `summary.json.warnings` 只有 `忽略的未登记目录：audit`；这是本审计目录被 report 脚本当作未知目录，属于报告工具口径提示，不是训练/配置问题。最终文档可忽略 `audit`，建议 report 脚本把 `audit` 加入忽略名单。

## 6. 最终建议

1. **report 数字可信**：14 个 run 的 summary 指标与独立 CSV 重算 0 mismatch，最终 `summary.json`/`summary.md`/`ext20_effects.md` 可直接作为结果底稿；引用时必须同时标注 10/14 budget 截断。
2. **写结论时明确区分预算**：pos 在 10k stable_subset 为 +0.0306（Fourier 更差），20k ext20 为 −0.0356（Fourier 更好）——这是“预算改变模块结论”的最直接证据；不要合并两个预算做单一“Fourier 好/坏”声明。
3. **geo 可写“中性”**：两个预算都在 ±0.0002 量级。
4. **op 只引用 10k 纯配对 −0.1559，并注明 n=1**；ext20 的 −0.7739 是 collapse 污染，不得作为纯算子效应。
5. 若要给最终架构结论，建议补 seed 或更长预算，并保留 `best_step == steps` 的 ⚠️ 标记。

## 7. 审计证据文件

- `audit/final_audit_check.py`（更新版，覆盖 14 run）→ `audit/final_audit_check.out.json` / `final_audit_check.out.txt`：每 run 的 best/final/last200/collapse/degenerate/budget 与 `summary.json` 对比；`n_complete=14/14`、`n_mismatches=0`、`stale_possible=false`
- `audit/final_audit.md`：本报告
- 报告：`runs\_qwen15k\report\summary.json`、`summary.md`、`ablation_effects.md`、`ext20_effects.md`、`val_scan.png`、`val_ablation.png`、`val_ext20.png`
- 数据与模型：`runs\_qwen15k\{scan_*, abl_*, abl20_*}\{val_loss.csv, loss.csv, model.pt, model_best.pt, ckpt.pt}`
