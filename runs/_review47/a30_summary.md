# A-min 30k 汇总（qwen15k）

## 协议

- 依据：`docs/47_阶段审查_20k之后_30k还是转下一步.md` §4.2 第 2 步（A-min 30k，C PASS 后执行）。
- 队列：`scripts/_qwen15k_a30_queue.ps1`，单卡顺序执行 3 个**从头** 30k cosine run（不可从 20k 续训）：`a30_p1_o1_g0`（fourier+bounded+off）、`a30_p0_o1_g0`（none+bounded+off）、`a30_dit_ref`（DiT w576）；batch 32、lr 1e-4、depth 12 / heads 8 / width 560（DiT 576）、text_dropout 0.1、val_every 1000、val_batch 32、save_best、EMA 0.999/10、seed 0。
- 执行窗口：2026-11-14 18:29:36 → 21:27:35，总计 **2h57m59s**；3/3 run 均为 `RESULT: OK`，无 FAIL / SKIP / WARN。
- 运行时长：a30_p1_o1_g0 1h04m53s、a30_p0_o1_g0 1h05m00s、a30_dit_ref 48m06s。
- 未修改任何 20k run。

## 每个 run 的 best val

| 臂 | run 目录 | best_val | best_step | last_val | val 点数 | 是否塌陷 |
|---|---|---:|---:|---:|---:|---|
| fourier+bounded+off | `a30_p1_o1_g0` | **0.978758** | 30000 | 0.978758 | 30 | 否 |
| none+bounded+off | `a30_p0_o1_g0` | **1.002845** | 30000 | 1.002845 | 30 | 否 |
| DiT_ref (w576) | `a30_dit_ref` | **0.977801** | 30000 | 0.977801 | 30 | 否 |

- 塌陷检查：3 个 run 的 30 个 val 点全部**严格单调下降**（0 次回升），best_step 均为 30000，无 NaN/Inf，训练日志均为 `RESULT: OK` → 全部**未塌陷**。
- 30k 相对 20k seed0 的改善：π_fourier 1.076545 → 0.978758（−0.097787）；π_none 1.111663 → 1.002845（−0.108818）；DiT 1.084222 → 0.977801（−0.106421）。三者 best_step=30000，**30k 预算仍在下降**。

## Δ30 与关键比较

- **Δ30 = best_val(none) − best_val(fourier) = 1.002845 − 0.978758 = 0.024087**。
- Δ20（C 的 3-seed 均值差）= 0.030625 → **Δ30 / Δ20 = 78.65%**。
- 0.5×Δ20 = 0.0153125；0.8×Δ20 = 0.0245。
- π_fourier − DiT = 0.978758 − 0.977801 = **+0.000957**（fourier 仅比 DiT 差 0.00096，满足 π_fourier ≤ DiT+0.005）。
- mean(π_best) = (0.978758 + 1.002845)/2 = 0.9908015；mean(π) − DiT = **+0.0130005**（< 0.02 停损线）。

## A 门判定（docs/47 §4.2，顺序 STOP → FREEZE → PASS → GRAY）

判据（单 seed/臂；C 的 SD_max=0.0061 < 0.02，按 docs/47 注记单 seed 判据可用）：

- **STOP**：任一 π 臂坍塌？否（3/3 无塌陷）。mean(π_best)=0.9908015 > DiT+0.02=0.997801？否（0.9908 < 0.9978）→ **不触发 STOP**。
- **FREEZE**：Δ30 = 0.024087 < max(0.015, 0.5×Δ20=0.0153125)？否（0.024087 ≥ 0.0153125）→ **不触发 FREEZE**。
- **PASS**：Δ30 = 0.024087 ≥ max(0.025, 0.8×Δ20=0.0245)=0.025？**否（差 0.000913）**；其余条件（π_fourier ≤ DiT+0.005、无坍塌）虽满足，但数值门槛未过 → **不判 PASS**。
- **GRAY**（兜底）：**0.0153125 ≤ Δ30 = 0.024087 < 0.025**，落入数值灰区 → **GRAY**。

**结论：A-min 30k 判定为 GRAY。** 具体为：fourier 相对 none 仍有 0.0241 的 val 优势（方向与 C 一致，约为 Δ20 的 78.7%），但未达到 PASS 的 0.025 数值门槛，也未低到触发 FREEZE（<0.0153）；π_fourier 与 DiT 基本持平（+0.00096），未触发 STOP。

按 docs/47 §4.2：**GRAY → 不扩 40k；只补 seed，不再加步数**。三个 run 的 best_step 均为 30000（仍在降），按关键停止规则也不得自动再跑 40k；40k 仅在“GRAY 且是唯一能区分 B1 与噪声的实验”时允许一次，需 Lead 决策。本任务未启动 40k，等待 Lead 指示。

## 原始数据与产物

- 队列状态日志：`runs/_qwen15k/queue_status_a30.log`（最后一行 `QUEUE a30 DONE`，2026-11-14 21:27:35）。
- 每个 run 的 `val_loss.csv` 位于各自目录，均为 30 个 val 点（step 1000–30000）；`model.pt` 大小 345.8–347.1 MB，`model_best.pt` 同步生成。
- JSON 版本见 `runs/_review47/a30_summary.json`。
