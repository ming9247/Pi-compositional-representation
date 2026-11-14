# qwen15k 训练汇总

> 生成时间：2026-11-14T02:13:10+08:00
> 数据根：`D:\Pi\runs\_qwen15k`　｜　输出：`D:\Pi\runs\_qwen15k\report`
> 指标：val flow loss（越低越好）；末200 train 取 loss.csv 最后 ≤200 个记录点的均值。

## 0. 基线

| 基线 | val flow loss |
|---|---|
| v≡0（解析） | 2.0000 |
| shared-covariance Gaussian（64×64 共享协方差 + 均值，逐 token 独立） | 1.2366（train 子集 1.2327） |

> **低于 1.237 才算超过无空间结构的分布基线。**

## 1. 总体状态

| 组 | 完成 | pending |
|---|---|---|
| 早停扫描（20k） | 2/2 | — |
| 2×2×2 消融（10k, seed=0） | 8/8 | — |
| 20k 稳定子集复核（5 runs） | 5/5 | — |

> ⚠️ = best_step 等于预期步数（val 仍在下降、预算被截断，best 只是截断点）。

## 2. 早停扫描（20k cosine，每 1k val）

| run（别名） | arm | pos | op | geo | best val ↓ | best step | final val | 末200 train | val 点数 | vs Gaussian Δ | 塌陷 | 退化 | 状态 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scan_pi_op_20k（π_op(bounded)） | pi_v2a | none | bounded | off | 1.1117 | 20000 ⚠️ | 1.1117 | 0.9780 | 20 | -0.1250 | 否 | 否 | ok |
| scan_dit_ref_20k（DiT_ref(w576)） | dit | none | legacy | off | 1.0842 | 20000 ⚠️ | 1.0842 | 0.9449 | 20 | -0.1524 | 否 | 否 | ok |

![val_scan](val_scan.png)

## 3. 2×2×2 消融（10k 步，seed 0）

| run（别名） | arm | pos | op | geo | best val ↓ | best step | final val | 末200 train | val 点数 | vs Gaussian Δ | 塌陷 | 退化 | 稳定 | 状态 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| abl_p0_o0_g0 | pi_v2a | none | legacy | off | 1.9604 | 3000 | 2.0243 | 2.0059 | 10 | +0.7238 | 是 | 是 | 否 | ok |
| abl_p0_o0_g1 | pi_v2a | none | legacy | cap | 1.6518 | 10000 ⚠️ | 1.6518 | 1.1935 | 10 | +0.4152 | 否 | 否 | 是 | ok |
| abl_p0_o1_g0 | pi_v2a | none | bounded | off | 1.4944 | 10000 ⚠️ | 1.4944 | 1.0319 | 10 | +0.2577 | 否 | 否 | 是 | ok |
| abl_p0_o1_g1 | pi_v2a | none | bounded | cap | 1.4959 | 10000 ⚠️ | 1.4959 | 1.0337 | 10 | +0.2593 | 否 | 否 | 是 | ok |
| abl_p1_o0_g0 | pi_v2a | fourier | legacy | off | 1.8206 | 9000 | 1.8447 | 2.0060 | 10 | +0.5840 | 是 | 是 | 否 | ok |
| abl_p1_o0_g1 | pi_v2a | fourier | legacy | cap | 1.9624 | 2000 | 1.9829 | 1.8502 | 10 | +0.7257 | 否 | 是 | 否 | ok |
| abl_p1_o1_g0 | pi_v2a | fourier | bounded | off | 1.5267 | 10000 ⚠️ | 1.5267 | 0.9877 | 10 | +0.2901 | 否 | 否 | 是 | ok |
| abl_p1_o1_g1 | pi_v2a | fourier | bounded | cap | 1.5247 | 10000 ⚠️ | 1.5247 | 0.9879 | 10 | +0.2881 | 否 | 否 | 是 | ok |

> ⚠️ 当前有 **3 个消融 cell 退化**（其中 2 个塌陷：`abl_p0_o0_g0`、`abl_p1_o0_g0`），`stable_subset` 已排除全部塌陷/退化 cell；主效应解读以 `stable_subset` 为准，全 8 cell 主效应仅作总效应参考。

![val_ablation](val_ablation.png)

## 4. 20k 稳定子集复核（单 seed，20k cosine）

| run（别名） | arm | pos | op | geo | best val ↓ | best step | final val | 末200 train | val 点数 | vs Gaussian Δ | 塌陷 | 退化 | 稳定 | 状态 | 10k 对应 cell | Δ vs 10k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scan_pi_op_20k（π_op(bounded)） | pi_v2a | none | bounded | off | 1.1117 | 20000 ⚠️ | 1.1117 | 0.9780 | 20 | -0.1250 | 否 | 否 | 是 | ok | abl_p0_o1_g0 | -0.3827 |
| abl20_p0_o0_g1 | pi_v2a | none | legacy | cap | 1.8856 | 8000 | 2.0030 | 2.0010 | 20 | +0.6490 | 是 | 是 | 否 | ok | abl_p0_o0_g1 | +0.2338 |
| abl20_p0_o1_g1 | pi_v2a | none | bounded | cap | 1.1124 | 20000 ⚠️ | 1.1124 | 0.9852 | 20 | -0.1242 | 否 | 否 | 是 | ok | abl_p0_o1_g1 | -0.3835 |
| abl20_p1_o1_g0 | pi_v2a | fourier | bounded | off | 1.0765 | 20000 ⚠️ | 1.0765 | 0.9473 | 20 | -0.1601 | 否 | 否 | 是 | ok | abl_p1_o1_g0 | -0.4502 |
| abl20_p1_o1_g1 | pi_v2a | fourier | bounded | cap | 1.0762 | 20000 ⚠️ | 1.0762 | 0.9476 | 20 | -0.1604 | 否 | 否 | 是 | ok | abl_p1_o1_g1 | -0.4485 |

> 20k 组只有 seed 0、单个 20k cosine 预算，属于复核性质；Δ vs 10k 为同配置 10k cell 的 best_val 差值。

![val_ext20](val_ext20.png)

## 5. 主效应

10k 全 8 cell 详见 [ablation_effects.md](ablation_effects.md)（全 8 cell 状态：**ok**；稳定子集状态：**ok**）。20k 复核详见 [ext20_effects.md](ext20_effects.md)（状态：**ok**）。
