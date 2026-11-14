# qwen15k 20k 稳定子集复核

> 生成时间：2026-11-14T02:13:10+08:00　｜　指标：best_val（val flow loss，越低越好）
> **单种子、20k cosine 复核**；shared-cov Gaussian 基线 = 1.2366，v≡0 ≈ 2.0000。
> 参考 cell：`scan_pi_op_20k` best_val = 1.1117。
> ⚠️ 该组只有 seed 0、20k 一个预算，结论是复核性质，不能替代 10k 全消融的统计功效。

## 0. 状态

- 状态：**ok**（5/5 个 ext20 cell 达到可分析状态）

## 1. 各 cell best_val / best_step（相对 10k 同配置 cell）

| run（别名） | pos | op | geo | best_val ↓ | best_step | 10k 对应 cell | Δ vs 10k | 塌陷 | 退化 | 状态 |
|---|---|---|---|---|---|---|---|---|---|---|
| scan_pi_op_20k（π_op(bounded)） | none | bounded | off | 1.1117 | 20000 ⚠️ | abl_p0_o1_g0 | -0.3827 | 否 | 否 | ok |
| abl20_p0_o0_g1 | none | legacy | cap | 1.8856 | 8000 | abl_p0_o0_g1 | +0.2338 | 是 | 是 | ok |
| abl20_p0_o1_g1 | none | bounded | cap | 1.1124 | 20000 ⚠️ | abl_p0_o1_g1 | -0.3835 | 否 | 否 | ok |
| abl20_p1_o1_g0 | fourier | bounded | off | 1.0765 | 20000 ⚠️ | abl_p1_o1_g0 | -0.4502 | 否 | 否 | ok |
| abl20_p1_o1_g1 | fourier | bounded | cap | 1.0762 | 20000 ⚠️ | abl_p1_o1_g1 | -0.4485 | 否 | 否 | ok |

## 2. 20k 模块效应

| 效应 | 基线水平 | 变体水平 | 基线均值 | 变体均值 | 差值（变体−基线） | 相对 ref cell % | n(基线/变体) | 状态 |
|---|---|---|---|---|---|---|---|---|
| pos（fourier−none，仅 op=bounded） | none | fourier | 1.1120 | 1.0764 | -0.0356 | -3.21% | 2/2 | ok |
| geo（cap−off，仅 op=bounded） | off | cap | 1.0941 | 1.0943 | +0.0002 | +0.02% | 2/2 | ok |
| op（bounded−legacy，仅 p0） | legacy | bounded | 1.8856 | 1.1117 | -0.7739 | -69.62% | 1/1 | ok |

> pos：none 组 = `scan_pi_op_20k` + `abl20_p0_o1_g1`（2 个 cell）；fourier 组 = `abl20_p1_o1_g0` + `abl20_p1_o1_g1`。geo：off 组 = `scan_pi_op_20k` + `abl20_p1_o1_g0`；cap 组 = `abl20_p0_o1_g1` + `abl20_p1_o1_g1`。op：`scan_pi_op_20k` vs `abl20_p0_o0_g1`。

> 单种子、20k cosine 复核；pos/geo 仅使用 op=bounded（p0_o1_g0=scan 也纳入 none/off 组），op 仅使用 p0（bounded vs legacy）；不用于替代 10k 全消融的统计功效。
