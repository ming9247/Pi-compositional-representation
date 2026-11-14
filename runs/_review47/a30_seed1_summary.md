# A-min 30k seed1 复核汇总（qwen15k，A 门 GRAY follow-up）

## 协议

- 依据：`docs/47_阶段审查_20k之后_30k还是转下一步.md` §4.2 第 2 步的 A 门 GRAY 后续（只补 seed、不扩 40k、不再加步数）。
- 队列：`scripts/_qwen15k_a30_seed1_queue.ps1`，单卡顺序执行 2 个新的 30k cosine run：`a30_p1_o1_g0_seed1`（fourier+bounded+off）、`a30_p0_o1_g0_seed1`（none+bounded+off）；seed=1、batch 32、lr 1e-4、depth 12 / heads 8 / width 560、text_dropout 0.1、val_every 1000、val_batch 32、save_best、EMA 0.999/10、max_hours 3。
- 执行窗口：2026-11-14 21:30:12 → 23:40:12，总计 **2h10m00s**；2/2 run 均为 `RESULT: OK`，无 FAIL / SKIP / WARN。a30_p1_o1_g0_seed1 1h06m36s，a30_p0_o1_g0_seed1 1h03m24s。
- 未修改任何 seed0 或 20k run；DiT 参考沿用 `a30_dit_ref` seed0（A gate 只需“不劣于 DiT+0.005”检查）。

## 每个 run 的 best val（两臂各 2 seeds + DiT 参考）

| 臂 | run | seed | best_val | best_step | last_val | val 点数 | 是否塌陷 |
|---|---|---:|---:|---:|---:|---:|---|
| fourier+bounded+off | `a30_p1_o1_g0` | 0 | 0.978758 | 30000 | 0.978758 | 30 | 否 |
| fourier+bounded+off | `a30_p1_o1_g0_seed1` | 1 | 0.979760 | 30000 | 0.979760 | 30 | 否 |
| none+bounded+off | `a30_p0_o1_g0` | 0 | 1.002845 | 30000 | 1.002845 | 30 | 否 |
| none+bounded+off | `a30_p0_o1_g0_seed1` | 1 | 1.005010 | 30000 | 1.005010 | 30 | 否 |
| DiT_ref (w576) | `a30_dit_ref` | 0 | 0.977801 | 30000 | 0.977801 | 30 | 否 |

- 塌陷检查：全部 run 的 30 个 val 点**严格单调下降**（0 次回升），best_step 均为 30000，无 NaN/Inf，日志均为 `RESULT: OK` → **全部未塌陷**。

## 两臂 2 seeds 汇总与 Δ30_2seed

| 臂 | n seeds | best_val 列表 | mean best_val | SD（样本, n−1） | SD（总体, n） |
|---|---:|---|---:|---:|---:|
| none+bounded+off | 2 | 1.002845 / 1.005010 | **1.0039275** | **0.0015309** | 0.0010825 |
| fourier+bounded+off | 2 | 0.978758 / 0.979760 | **0.9792590** | **0.0007085** | 0.0005010 |
| DiT_ref (w576) | 1 | 0.977801 | 0.977801 | — | — |

- **Δ30_2seed = mean(none) − mean(fourier) = 1.0039275 − 0.9792590 = 0.0246685**。
- 与 Δ20 = 0.030625 比较：**Δ30_2seed / Δ20 = 80.55%**；0.5×Δ20 = 0.0153125，0.8×Δ20 = 0.0245。
- 逐 seed 配对差：seed0 0.024087、seed1 0.025250 → **两 seed 同向（none 更差）**。
- SD_max = max(0.0015309, 0.0007085) = **0.0015309**；2×SD_max = 0.0030618。
- 参考：π_fourier mean − DiT = 0.9792590 − 0.977801 = **+0.0014580**（满足 π_fourier ≤ DiT+0.005）；mean(π_best)（4 个 30k π 点均值）= 0.9915933，mean(π) − DiT = **+0.0137922**（< 0.02 停损线）。

## A 门重新判定（docs/47 §4.2，顺序 STOP → FREEZE → PASS → GRAY）

- **STOP**：任一 π 臂坍塌？否。mean(π_best)=0.9915933 > DiT+0.02=0.997801？否（0.9916 < 0.9978）→ **不触发 STOP**。
- **FREEZE**：Δ30_2seed = 0.0246685 < max(0.015, 0.5×Δ20=0.0153125)？否（0.0246685 ≥ 0.0153125）；两 seed 方向不一致？否（两 seed 配对差均为正）→ **不触发 FREEZE**。
- **PASS**：Δ30_2seed = 0.0246685 ≥ max(0.025, 0.8×Δ20=0.0245)=**0.025**？**否（差 0.0003315）**；≥2×SD_max（0.0030618）✓；两 seed 同号 ✓；π_fourier ≤ DiT+0.005 ✓；无坍塌 ✓——但数值门槛未过 → **不判 PASS**。
- **GRAY**（兜底）：**0.0153125 ≤ Δ30_2seed = 0.0246685 < 0.025**，落入数值灰区 → **GRAY**。

**结论：A-min 30k（2 seeds/臂）仍为 GRAY。** fourier 相对 none 的 val 优势方向稳定（2/2 seeds 同向，Δ30_2seed 为 Δ20 的 80.6%，且远大于 2×SD_max），但均值差 0.0246685 仍比 PASS 数值门槛 0.025 低 0.0003315；未触发 FREEZE/STOP。

## 建议

- **不启动 40k**：按 docs/47，GRAY 不授权 40k；当前差异已补到 2 seeds 仍落在灰区，40k 不是“唯一能区分 B1 与噪声”的实验（补 seed 已达到方向一致性），没有必要再扩步。
- **建议冻结 B1（保留 B2）**：A-min 30k 无法把 fourier 的 val 小效应推过 PASS 门槛（Δ30_2seed 0.0247 < 0.025），按 GRAY 处理冻结 B1；B2 保留。
- **转 C2 重建 Go/No-Go 规划**（docs/47 档 2 方向 C：K=256 PSNR≥30 dB、率失真优于 patch AE、解码 <20ms）。

## 原始数据与产物

- 队列状态日志：`runs/_qwen15k/queue_status_a30_seed1.log`（最后一行 `QUEUE a30_seed1 DONE`，2026-11-14 23:40:12）。
- 每个 run 的 `val_loss.csv` 位于各自目录（30 个 val 点，step 1000–30000）；`model.pt` 345.8–347.1 MB，`model_best.pt` 同步生成。
- JSON 版本见 `runs/_review47/a30_seed1_summary.json`。
