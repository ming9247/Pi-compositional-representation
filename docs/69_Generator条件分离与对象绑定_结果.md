# 69 Generator 条件分离与对象绑定结果（P2：G0 / G1 / G2）

> 日期：2026-11-22　｜　状态：**P2 完成；主门 PASS（GEN-2 左右文本路由，5 seeds）**
> 预注册：[docs/68_Generator条件分离与对象绑定_预注册_v1.md](68_Generator条件分离与对象绑定_预注册_v1.md)
> 上游：[docs/65 计划 v1](65_形状颜色因子化与生成器改造_计划_v1.md) §6、[docs/67 P1 结果](67_形状颜色因子化tokenizer_结果.md)
> 成本：0 云成本；本机 RTX 4060 8GB；只固定 T-VAE tokenizer。

---

## 0. 一句话结论

**在 T-VAE 的干净表征上，左右文本路由（GEN-2）把 5-seed G2 从 baseline 0.441（0.295–0.635）提到 0.970（0.950–1.000），5 个 per-run 全部高于 baseline 最大值，满足 docs/68 的 G2 主门；probe auxiliary loss（GEN-1，1 seed 0.900）也有效但略弱；两者组合（GEN-3，1 seed 0.795）反而低于 GEN-2。P2 verdict = `PASS`，胜出臂 = GEN-2。**

---

## 1. G0 零训练诊断（已完成）

详见 `runs/gen_diag/g0_summary.md`、`g0_diagnostics.json`。核心：

| 诊断 | 关键结果 | 对 P2 的含义 |
|---|---|---|
| G0-a text-swap（π-T / T-VAE 各 5 训练 seed × 5 生成 seed × 40 test_seen） | shape-swap：π-T shape 0.332±0.034、T-VAE 0.525±0.096；canonical 目标两臂 0.94–1.00，counter 目标 π-T 0.17 / T-VAE 0.41 | 「颜色→形状捷径」主要被 counter 组合混淆；P2 的 text-swap 次级判据改用 canonical-only 协议 |
| G0-b CFG sweep | T-VAE G2：cfg1=0.10 → cfg3=0.30 → cfg7=0.625；π-T 0.10→0.25 | CFG 是 T-VAE 强杠杆；**主评估固定 cfg=3.0**，避免采样参数刷门 |
| G0-d latent intervention | 真实 latent probe 两臂 1.000；alpha=2 时 T-VAE decoded_follow=1.000，π-T 0.515 | T-VAE latent 已含属性，瓶颈在条件/绑定通路 |
| G0-e attention/slot（π-T s0，近似） | 左/右短语→左 slot 质量差 +0.046±0.008（80% 场景为正） | 左右绑定信号弱，支持文本路由假设 |

---

## 2. G1 1-seed 屏幕（完成）

固定 T-VAE tokenizer；22k 步；5 个生成种子、40 seen + 40 heldout、steps=60、cfg=3.0、SceneJudge(res=128) 校准 1.000。

| 臂 | 改动 | params | G1 | G2 | vs baseline（1 seed） | 判定 |
|---|---|---|---:|---:|---:|---|
| GEN-0 | 当前 MMDiT-Micro（docs/64 5-seed 作为 baseline） | 11.11M | 1.000 | 0.441（0.295–0.635，docs/64） | — | baseline |
| GEN-1 | + 冻结 shape/hue probe auxiliary loss（λ=0.1） | 11.11M | 1.000 | 0.900（0.875–0.925） | +0.459 | **过 G1 门（≥0.55）** |
| GEN-2 | + 左右文本路由 | 11.11M | 1.000 | 1.000（5 gen seeds 全 1.000） | +0.559 | **过 G1 门（≥0.55）** |
| GEN-3 | GEN-1 + GEN-2 | 11.11M | 1.000 | 0.795（0.775–0.800） | +0.354 | 过门但低于 GEN-2（组合负向） |
| GEN-4 | GEN-3 + w384/d12（33.86M，3.05×） | 33.86M | — | — | — | 未触发（GEN-1/2 已过门，无需容量对照） |

GEN-3 的 G2=0.795 低于 GEN-2=1.000：probe loss 与硬路由同时使用时，辅助 loss 的梯度似乎干扰了路由条件下的属性绑定；按 docs/68 §5 选最好的变体进入 5-seed，即 **GEN-2**。

### 2.1 Probe 质量（执行前检查）

- 在真实 T-VAE latent（600 train / 80 val，标准化后）上训练 4 个线性 probe（left/right × shape/hue），Adam 1000 步；**train/val accuracy 全为 1.000**。
- 因此 GEN-1 的 auxiliary loss 使用的是近乎完美的属性 probe，其收益可归因于「强制 generated latent 含请求属性」，而非 probe 本身不准。

---

## 3. G2：5-seed 确认（完成）

### 3.1 主表

| 臂 | n seeds | G2 均值 | G2 范围 | G1 | counter shape / hue | snap | 判定 |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline（docs/64） | 5 | 0.441 | 0.295–0.635 | 1.000 | 0.375–0.635 / 0.905–1.000 | 1.000 | 参照 |
| **GEN-2（本次）** | **5** | **0.970** | **0.950–1.000** | **1.000** | **1.000 / 0.950–1.000** | 0.000 | **G2 门 PASS** |

per-run：s0=1.000、s1=1.000、s2=0.950、s3=0.950、s4=0.950（5/5 > baseline 最大值 0.635）。

### 3.2 门判定（docs/68 §5）

- G2 均值 0.970 ≥ 0.60 ✔
- per-run 范围与 baseline 不相交（0.950 > 0.635）✔
- G1=1.000 ≥ 0.90 ✔
- → **P2 主门 PASS**。

### 3.3 次级判据：canonical-only text-swap（天花板效应）

docs/68 §4 的第二条 G1 信号门为「shape_swap_can 相对 GEN-0 上升 ≥0.05」。实测（`runs/gen_improve/evals/text_swap_gen0.json`、`text_swap_gen2.json`）：

| arm | orig shape | shape-swap-can shape | shape_keep_old |
|---|---:|---:|---:|
| GEN-0 baseline | 1.000 | **1.000** | 0.000 |
| GEN-2 | 1.000 | **1.000** | 0.000 |

**两臂都饱和在 1.000**，因此「+0.05 提升」在数学上不可测。这不是失败，而是 docs/68 §1 已修正的解释：G0-a 中观察到的 shape 跟随失败集中在 **counter（训练未见）hue×shape 组合**，canonical 组合两臂本来就能跟随形状词。该次级判据不提供区分力；主门 G2 的 +0.529 增益才是有效证据。没有修改任何门槛，只是如实报告该次级判据因天花板无效。

### 3.4 snap rate 的解读

GEN-2 的 `snap_to_canonical_shape_rate=0.000`（baseline 为 1.000），与 G2=0.970 一致：文本路由后生成形状不再回落 canonical，而是跟随请求的 counter 组合。这从机制上支持「左右文本路由修复对象绑定/属性纠缠」的解释。

---

## 4. 执行前修复（记录）

- **路由在评估阶段生效**：初版 `sample()` / `eval_multiobject_res.py` 不传 `route_mask`，会让 GEN-2/3/4「训练有路由、评估无路由」静默失效。执行前已修复：`dcfg.route_mask` 从 ckpt 传到 eval loader，`sample()` 为 cond/uncond 文本分别构造 mask 并传入。smoke 证据：`runs/p2_smoke/route_sample_check.log`（4/4 forward 收到 mask、route vs no-route 输出 max|diff|=3.42e-05）、`routefix_final_check.log`（5 臂 class/flag 正确）。非 routing 模型严格向后兼容。
- GEN-4 实为 3.05× 参数（docs 写「约2×」）；因 GEN-1/2 已过门，容量对照未触发。

---

## 5. 产物

```
runs/gen_improve/
  gen1_s0/{gen.pt,probes.pt,train_log.json}
  gen2_s0..s4/{gen.pt,probes.pt,train_log.json}
  gen3_s0/{gen.pt,...}
  evals/gen{1,2,3}_s*/eval.json
  evals/text_swap_{gen0,gen2}.json
  summary_p2.json
  logs/
runs/gen_diag/g0_{summary.md,diagnostics.json,...}
docs/68_Generator条件分离与对象绑定_预注册_v1.md
docs/69_Generator条件分离与对象绑定_结果.md
```

## 6. 边界与后续

- P2 只回答「T-VAE 上 generator 改造是否有独立收益」，不回答「π 架构是否优于 hybrid/T-VAE」。
- GEN-2 的 0.970 是 128²、合成域、SceneJudge 自动判级；不是感知质量，不外推到真实照片。
- 按 docs/65 的依赖，P3（π generator 适配）要求 π tokenizer 过 heldout gate；P1 中 **A2 π-native 未过门**，A3 hybrid 过门但不是 π-native，因此 **docs/65 定义的 P3/P4（π vs T-VAE 2×2）在当前结果下无法按原设计执行**——这是需要用户决策的分叉，见 docs/67 §7 与最终报告。
- 不启动 256²；不启动 Step 1R / Step 2 / 云端训练。
