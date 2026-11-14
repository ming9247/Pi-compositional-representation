# C 20k seed 方差（qwen15k）

## 协议

- 依据：`docs/47_阶段审查_20k之后_30k还是转下一步.md` §4.2 第 1 步（C：20k seed 方差）。
- 队列：`scripts/_qwen15k_c_seed_queue.ps1`，单卡（RTX 4060 Laptop 8 GB）顺序执行 6 个新 run；每个 run 20k cosine、batch 32、lr 1e-4、depth 12 / heads 8 / width 560（DiT 576）、text_dropout 0.1、val_every 1000、val_batch 32、save_best、EMA 0.999/10、seed 1/2。脚本会跳过已有 `model.pt` 的目录。
- seed0 对照：沿用已有 `scan_pi_op_20k`（none+bounded+off）、`abl20_p1_o1_g0`（fourier+bounded+off）、`scan_dit_ref_20k`（DiT w576），未修改其任何文件。
- 执行窗口：2026-11-14 14:28:40 → 18:27:12，总计 3h58m32s；6/6 run 均为 `RESULT: OK`，队列日志无 FAIL / SKIP / WARN。运行时长：p0_seed1 48m14s、p1_seed1 43m05s、dit_seed1 30m52s、p0_seed2 42m23s、p1_seed2 42m38s、dit_seed2 31m20s。

## 每个 run 的 best val

| 臂 | run 目录 | seed | best_val | best_step | last_val | val 点数 | 是否塌陷 |
|---|---|---:|---:|---:|---:|---:|---|
| none+bounded+off | `scan_pi_op_20k` | 0 | 1.111663 | 20000 | 1.111663 | 20 | 否 |
| none+bounded+off | `abl20_p0_o1_g0_seed1` | 1 | 1.112277 | 20000 | 1.112277 | 20 | 否 |
| none+bounded+off | `abl20_p0_o1_g0_seed2` | 2 | 1.101409 | 20000 | 1.101409 | 20 | 否 |
| fourier+bounded+off | `abl20_p1_o1_g0` | 0 | 1.076545 | 20000 | 1.076545 | 20 | 否 |
| fourier+bounded+off | `abl20_p1_o1_g0_seed1` | 1 | 1.083757 | 20000 | 1.083757 | 20 | 否 |
| fourier+bounded+off | `abl20_p1_o1_g0_seed2` | 2 | 1.073171 | 20000 | 1.073171 | 20 | 否 |
| DiT_ref (w576) | `scan_dit_ref_20k` | 0 | 1.084222 | 20000 | 1.084222 | 20 | 否 |
| DiT_ref (w576) | `scan_dit_ref_20k_seed1` | 1 | 1.077331 | 20000 | 1.077331 | 20 | 否 |
| DiT_ref (w576) | `scan_dit_ref_20k_seed2` | 2 | 1.070912 | 20000 | 1.070912 | 20 | 否 |

- 塌陷检查：9 个 run 的 20 个 val 点全部**严格单调下降**（0 次回升），best_step 均为 20000，无 NaN/Inf，训练日志均为 `RESULT: OK` → 全部**未塌陷**。

## 均值 / SD 与 Δ20

| 臂 | n seeds | mean best_val | SD（样本, n−1） | SD（总体, n） | min | max | range |
|---|---:|---:|---:|---:|---:|---:|---:|
| none+bounded+off | 3 | **1.108450** | **0.006105** | 0.004985 | 1.101409 | 1.112277 | 0.010868 |
| fourier+bounded+off | 3 | **1.077824** | **0.005408** | 0.004415 | 1.073171 | 1.083757 | 0.010586 |
| DiT_ref (w576) | 3 | 1.077488 | 0.006656 | 0.005435 | 1.070912 | 1.084222 | 0.013310 |

- **Δ20 = mean(none) − mean(fourier) = 1.108450 − 1.077824 = 0.030625**。
- **SD_max = max(0.006105, 0.005408) = 0.006105**；2×SD_max = 0.012210。
- C 门阈值 = max(0.022, 2×SD_max) = max(0.022, 0.012210) = **0.022**。
- 逐 seed 配对差（none_seed i − fourier_seed i）：seed0 0.035118、seed1 0.028520、seed2 0.028238 → **3/3 同向（none 更差）**。且完全分离：none 最小值 1.101409 > fourier 最大值 1.083757。
- 参考：π_fourier − DiT = 1.077824 − 1.077488 = **+0.000336**（fourier 与 DiT 基本持平，fourier 略差 0.0003）。

## C 门判定（docs/47 §4.2）

判据：PASS = `Δ20 ≥ max(0.022, 2×SD_max)` 且 `≥2/3 seeds 同向`；GRAY = `0.011 ≤ Δ20 < max(...)`；FAIL = `Δ20 < 0.011` 或方向混杂。

- Δ20 = **0.030625 ≥ 0.022** ✓
- 2×SD_max = 0.012210，Δ20 亦 ≥ 2×SD_max ✓
- 方向：**3/3 seeds 同向** ✓

**结论：C PASS。** 20k 下 fourier+bounded 相对 none+bounded 的 val 优势（0.0306）大于 seed 噪声（SD_max 0.0061），且三个 seed 方向一致。按 docs/47 §4.2，C PASS 允许进入 A-min 30k（是否启动及 seed 数由 Lead 决定；因 SD_max = 0.0061 < 0.02，单 seed A-min 判据可用，但最终以 Lead 决策为准）。

## 原始数据与校验

- 队列状态日志：`runs/_qwen15k/queue_status_c_seed.log`（最后一行 `QUEUE c_seed DONE`，2026-11-14 18:27:12）。
- 每个 run 的 `val_loss.csv` 位于各自目录，均为 20 个 val 点（step 1000–20000）；`model.pt` 大小 345.8 MB（π 两臂）/341.8 MB（DiT），`model_best.pt` 同步生成。
- 本汇总只读以上 CSV，未修改任何 seed0 run 文件。

JSON 版本见 `runs/_review47/c_seed_summary.json`。
