# P1 Tokenizer 因子化结果汇总（自动生成）

> 协议：`docs/66_形状颜色因子化tokenizer_预注册_v1.md`

| 臂 | seen | heldout | swap shape | swap color | hue probe (ho) | mask IoU (ho) | params(M) | PASS |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| A2_CB | 1.000 | 0.970 | 0.975 | 0.975 | 0.075 | 1.000 | 2.29 | YES |
| A0_pi_t | 0.950 | 0.165 | — | — | 1.000 | — | 2.20 | no |
| A0_10k | 1.000 | 0.215 | — | — | 0.970 | — | 2.20 | no |
| A1 | 0.350 | 0.030 | — | — | 0.870 | — | 2.96 | no |
| A2 | 1.000 | 0.155 | 0.975 | 1.000 | 0.745 | 0.866 | 2.13 | no |
| A3_Sraw | 1.000 | 0.845 | 0.875 | 1.000 | 0.405 | 0.957 | 2.29 | no |
| A3_Snorm | 1.000 | 0.820 | 0.875 | 1.000 | 0.385 | 0.969 | 2.29 | no |
| A3_Smask | 1.000 | 0.915 | 0.900 | 1.000 | 0.085 | 1.000 | 2.29 | YES |
| A4_TVAE | 1.000 | 1.000 | — | — | 0.955 | — | 2.52 | YES |

- T1 winner：**A3_Smask**（规则：heldout 最高，<0.02 时取 hue probe 泄漏更小，再取 S-mask）
- T1 泄漏判读：{"Sraw_minus_max_others": 0.020000000000000018, "leak_significant": false}
- T2 verdict：**FACTORIZATION_PASS**；PASS 臂：['A2_CB', 'A3_Smask', 'A4_TVAE']

> 备注：A0_pi_t 为 docs/63 官方 6k baseline；A0_10k 是步数匹配控制（辅助臂，不替代 A0）。
