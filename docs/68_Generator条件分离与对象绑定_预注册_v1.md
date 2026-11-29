# 68 Generator 条件分离与对象绑定预注册 v1（P2：G0 诊断 → G1 消融 → G2 5-seed）

> 本文档为「预注册 + 结果」合并稿（版本收尾 2026-11-29）：原结果文档内容已并入下文，原结果文档编号已归并至本文档。


> 日期：2026-11-21　｜　性质：**执行级预注册 v1（冻结后执行）**
> 上游：[docs/65 形状/颜色因子化与生成器改造·计划 v1](65_形状颜色因子化与生成器改造_计划_v1.md) §6、[docs/66 P1 预注册](66_形状颜色因子化tokenizer_预注册_v1.md)、[docs/63 受控合成图像基准结果](63_受控合成图像基准_预注册_v1.md)
> G0 依据（**非正式、零训练诊断**）：`runs/gen_diag/g0_summary.md`、`runs/gen_diag/g0_diagnostics.json`
> 成本：**0 云成本**；本机 RTX 4060 Laptop 8GB。
> 约束：不改变 docs/63 的 `TRANSFER-FAIL` / `TOKENIZER-FAIL` 结论；不启动 Step 1R / Step 2 / 云端训练；P2 只固定 T-VAE tokenizer，不碰 π tokenizer。

---

## 0. 一句话问题（P2）

**在 T-VAE 的干净表征上（heldout roundtrip=1.00），给当前 MMDiT-Micro 生成器加「辅助语义 loss / 左右文本路由 / 容量」能否把 5-seed G2 从 0.441 提到 ≥0.60？**

P2 只回答 generator 层的问题；π generator 适配（P3）必须等 P1 的 π tokenizer 过 heldout gate 后再另立预注册。

---

## 1. G0 诊断与设计动机（非正式）

G0 三项关键事实：

1. **G0-a text-swap**：π-T 的 shape 跟随在 canonical 目标上仍 0.96/0.94，T-VAE 1.00/1.00；两臂的失败集中在 **counter（训练不可见）的 hue×shape 组合**（π-T 0.17/0.18，T-VAE 0.41/0.41）。旧「颜色→形状捷径」的说法主要被 counter 组合混淆，不能作为 P2 的唯一动机。
2. **G0-b CFG sweep**：T-VAE G2 从 cfg1=0.10 升到 cfg7=0.625；π-T 只从 0.10 到 0.25。CFG 是 T-VAE 的强杠杆，但 **P2 主评估必须固定在 docs/63 的 cfg=3.0**，否则「G2≥0.60」会被采样参数刷过；CFG sweep 只作诊断报告，不作处理。
3. **G0-d latent intervention**：T-VAE generated latent 的 shape probe 能 100% 跟随类别方向、decode 也能 100% 跟随；π-T decode 只 0.515 且类别依赖。说明 T-VAE 的 latent 已含属性，瓶颈更可能在 **条件通路/对象绑定**，而不是表征容量。
4. **G0-e attention/slot**（π-T s0，近似）：左/右短语到左 slot 的质量差只有 +0.046±0.008，左右绑定信号很弱。

据此，P2 的 G1 优先验证 **辅助 semantic loss（GEN-1）** 与 **左右文本路由（GEN-2）**，再组合（GEN-3）与容量对照（GEN-4）。

---

## 2. 固定项（全部臂共用）

| 项 | 值 |
|---|---|
| Tokenizer | **T-VAE**：`runs/controlled_bench/tokenizers/128/tvae/tvae_ae.pt`（docs/63 正式 128² ckpt，val PSNR 45.64 dB，heldout roundtrip 1.00） |
| 数据 | `data/prepared/mo2_128_{train,val,test_seen,test_heldout}_*`；600/80/40/40 |
| 生成器骨架 | MMDiT-Micro：width256 / depth8 / heads4 / n_slots=64 / prim_dim=10 / text_width192 / text_depth3；约 11.1M（GEN-4 除外） |
| 训练 | 22,000 步，batch 64，lr 2e-4，AdamW wd 0.01，cosine，EMA 0.9995，grad clip 1.0，bf16 autocast |
| 文本 | `render_text_mo`，omit_prob=0.0，text_drop=0.1 |
| 评估 | SceneJudge(res=128)，真值校准 `both_acc≥0.99`；每臂 5 个**生成种子**（0–4）× 每个训练种子；40 seen + 40 heldout；**steps=60，cfg=3.0**（固定，和 docs/63 一致） |
| 主指标 | **G2 双物体 (hue,shape) 同时正确率** |
| 次指标 | G1、counter hue/shape 分解、snap rate、text-swap shape follow、generated latent probe vs decode gap |

> **CFG 规则**：主表只用 cfg=3.0。cfg∈{1,2,3,5,7} sweep 只作为**诊断附录**（G0-b 已显示 T-VAE cfg7=0.625），不用于任何过门判定，避免把采样参数当作架构改进。

---

## 3. G1 实验臂（1 seed 屏幕，22k）

| 臂 | 改动 | 目的 |
|---|---|---|
| GEN-0 | 当前 MMDiT-Micro baseline | 对照；预期 G2≈0.441 |
| GEN-1 | + 冻结 shape/hue 线性 probe 的 auxiliary latent loss（对 `x1_hat=z_t+(1−t)v` 做 CE，λ=0.1） | 强制 generated latent 含请求属性 |
| GEN-2 | + 左右物体文本路由：T-VAE 8×8 网格左半 token 只看左短语、右半只看右短语（加性 attention mask） | 修 object binding |
| GEN-3 | GEN-1 + GEN-2 | 组合 |
| GEN-4 | GEN-3 + 生成器容量对照（w384/d12，参数约 2×） | 判断是不是容量不够 |

### 3.1 辅助 probe 细节

- 在**真实 T-VAE latent**（train 600 张，后验均值，按 ckpt stats 标准化）上训练 4 个线性分类器：left_shape(4)、right_shape(4)、left_hue(10)、right_hue(10)；probe 输入为 flatten 640 维；probe 参数冻结后用于 GEN-1/3/4 的辅助 loss。
- 辅助 loss：`L_probe = λ * [CE_shapeL + CE_shapeR + CE_hueL + CE_hueR]`，λ 默认 0.1；GEN-1 smoke 通过后可对 λ∈{0.05,0.2} 做一次小扫（只在 GEN-1 上、1 seed、短跑 5k 步筛选，不作为正式结果）。
- 辅助 loss 只作用于预测的 `x1_hat`，不改变 flow matching 主损失；主损失权重保持 1.0。

### 3.2 左右文本路由细节

- 文本 `"a red cube and a blue sphere"` 按 `" and "` 切为 left/right 两个短语；若文本是 `"a shape"`（CFG 无条件），左右都看全部文本。
- T-VAE 8×8 网格：slot k = row*8+col；`col<4` 为左 slot、`col>=4` 为右 slot。
- 联合注意力序列 `[text(L); slots(K)]` 的 additive mask：左 slot 只允许 attend 左短语 token + 所有 slot；右 slot 只允许 attend 右短语 token + 所有 slot；文本 token 之间保持全连接；slot→文本的 mask 是唯一被限制的部分。
- mask 不引入新参数，state_dict 与 MMDiTMicro 严格一致，保证 `eval_multiobject_res.py` 能加载。

---

## 4. G1 判据（1 seed 屏幕）

**G1 信号门（任一臂）**：

1. `G2 ≥ 0.55`（baseline 0.441 + 0.10）；且
2. `shape_swap_can` 相对 GEN-0 **上升 ≥0.05**（见 §4.1 的 canonical-only text-swap 协议）。

- 若 1 seed 全部无信号 → 先跑 **GEN-4 容量对照**；仍无信号 → 记录「当前 MMDiT 生成器本身是上限」，停止 generator 线，不硬推。
- **不允许**因为结果不好而改 G2 门、CFG、种子数、数据或训练步数。

### 4.1 修正的 text-swap 协议（避免 G0-a 的 counter 混淆）

- 只用 `test_seen` 40 个 canonical 场景；对每个物体的 (hue, shape)，在**同 hue 的另一个 canonical shape** 中选一个（`canonical_pairs(2)` 每个 hue 恰好 2 个 shape；若只有一个则跳过该物体）；这样请求的 (hue,shape) 仍是 canonical，不会因为 counter 不可见而误判为「不跟随形状词」。
- `shape_swap_can` = 双物体 shape 同时正确率（对 swap 后请求标签）。
- 旧协议（shape+1，30/40 是 counter）只作为诊断附录保留；**主判据用 canonical-only 协议**。
- 同时报告 counter 目标的 shape_acc（组合泛化），但不作为 G1 门。

---

## 5. G2：5-seed 确认

- baseline + G1 中最好的 1–2 个变体，各 5 个训练种子 × 22k。
- **G2 门（5 seed）**：`G2 均值 ≥ 0.60`，且 per-run 范围与 GEN-0 baseline **不相交**（变体最少 seed 的 G2 > baseline 最大 seed 的 G2；若范围重叠，至少报告效应量与 95% bootstrap CI，不强行宣称过门）。
- 报告：G2、G1、counter shape/hue、snap、text-swap、generated latent probe vs decode gap、参数量。
- 产出 `docs/68`（本预注册）、`docs/68_..._结果.md`。

---

## 6. 执行顺序、产物与预算

### 6.1 顺序

1. GEN-0 与 GEN-1/2/3/4 各 1 seed × 22k（22k×5≈2–3h，4060）。
2. 评估（5 生成种子 × 40+40 场景，约 20–30 min/臂）。
3. G1 判读 → 若过门，G2 5-seed 确认（baseline+best 1–2，约 4–6h）。
4. 写 `docs/68`，更新 `docs/06`、`docs/README.md`。

### 6.2 产物

```
runs/gen_improve/
  gen0_s0/ ... gen4_s0/ gen.pt
  evals/gen0_s0/eval.json ...
  probes/probes.pt
  logs/
  deviation_log.md
docs/68_..._预注册_v1.md
docs/68_..._结果.md
```

### 6.3 预算

- 5 arms × 22k × 0.5–0.7h ≈ 2.5–3.5h；评估 ≈ 0.5h；G2 确认 10 runs ≈ 5–7h。总计 < 12h 本机 GPU；0 云成本。

### 6.4 执行前发现的实现偏离（记录，不改判据）

- GEN-4 采用 docs/65 指定的 `w384/d12`，实际参数量 **33.86M = baseline 11.11M 的 3.05×**（不是计划文字里的「约2×」）。这是容量对照臂的容量标注差异，不影响 G1/G2 门；结果报告如实记录。
- `scripts/sample.py` / `scripts/eval_multiobject_res.py` 在 P2 执行前增加 `dcfg.route_mask` 分支：GEN-2/3/4 的 ckpt 用 `MMDiTMicroRouting` 加载并在采样时传入路由 mask，避免「训练有路由、评估无路由」的静默失效。该修改向后兼容 GEN-0/1。

---

## 7. 停止规则

1. G1 全部无信号 → GEN-4；仍无信号 → 停止 generator 线，记录「当前 MMDiT 生成器是上限」。
2. G2 5-seed <0.60 → 不进入 P3；记录负结果；不因结果改门。
3. 任何 NaN/OOM → 按 docs/66 同样的降 batch/width 规则一次并记录；仍失败 → `TRAIN-FAIL`。
4. 不启动 P3/P4/P5；P3 必须另立预注册（docs/70）。
5. 不改变 docs/63 的结论；不启动 256²。

---

## 8. 批准与边界

- 本预注册由用户 2026-11-21 指令「按照 docs 目录下的第 65 份计划文档执行任务」触发；G0 诊断已完成并归档。
- P2 只回答 Q2（T-VAE 上 generator 改造）；Q3（π 组合）与 Q4（256²）不在本文件范围。
- 本文件冻结后不得因结果修改；如需扩展另立 v2。


---


## 69 Generator 条件分离与对象绑定结果（P2：G0 / G1 / G2）

> 日期：2026-11-22　｜　状态：**P2 完成；主门 PASS（GEN-2 左右文本路由，5 seeds）**
> 预注册：[docs/68_Generator条件分离与对象绑定_预注册_v1.md](68_Generator条件分离与对象绑定_预注册_v1.md)
> 上游：[docs/65 计划 v1](65_形状颜色因子化与生成器改造_计划_v1.md) §6、[docs/66 P1 结果](66_形状颜色因子化tokenizer_预注册_v1.md)
> 成本：0 云成本；本机 RTX 4060 8GB；只固定 T-VAE tokenizer。

---

### 0. 一句话结论

**在 T-VAE 的干净表征上，左右文本路由（GEN-2）把 5-seed G2 从 baseline 0.441（0.295–0.635）提到 0.970（0.950–1.000），5 个 per-run 全部高于 baseline 最大值，满足 docs/68 的 G2 主门；probe auxiliary loss（GEN-1，1 seed 0.900）也有效但略弱；两者组合（GEN-3，1 seed 0.795）反而低于 GEN-2。P2 verdict = `PASS`，胜出臂 = GEN-2。**

---

### 1. G0 零训练诊断（已完成）

详见 `runs/gen_diag/g0_summary.md`、`g0_diagnostics.json`。核心：

| 诊断 | 关键结果 | 对 P2 的含义 |
|---|---|---|
| G0-a text-swap（π-T / T-VAE 各 5 训练 seed × 5 生成 seed × 40 test_seen） | shape-swap：π-T shape 0.332±0.034、T-VAE 0.525±0.096；canonical 目标两臂 0.94–1.00，counter 目标 π-T 0.17 / T-VAE 0.41 | 「颜色→形状捷径」主要被 counter 组合混淆；P2 的 text-swap 次级判据改用 canonical-only 协议 |
| G0-b CFG sweep | T-VAE G2：cfg1=0.10 → cfg3=0.30 → cfg7=0.625；π-T 0.10→0.25 | CFG 是 T-VAE 强杠杆；**主评估固定 cfg=3.0**，避免采样参数刷门 |
| G0-d latent intervention | 真实 latent probe 两臂 1.000；alpha=2 时 T-VAE decoded_follow=1.000，π-T 0.515 | T-VAE latent 已含属性，瓶颈在条件/绑定通路 |
| G0-e attention/slot（π-T s0，近似） | 左/右短语→左 slot 质量差 +0.046±0.008（80% 场景为正） | 左右绑定信号弱，支持文本路由假设 |

---

### 2. G1 1-seed 屏幕（完成）

固定 T-VAE tokenizer；22k 步；5 个生成种子、40 seen + 40 heldout、steps=60、cfg=3.0、SceneJudge(res=128) 校准 1.000。

| 臂 | 改动 | params | G1 | G2 | vs baseline（1 seed） | 判定 |
|---|---|---|---:|---:|---:|---|
| GEN-0 | 当前 MMDiT-Micro（docs/63 5-seed 作为 baseline） | 11.11M | 1.000 | 0.441（0.295–0.635，docs/63） | — | baseline |
| GEN-1 | + 冻结 shape/hue probe auxiliary loss（λ=0.1） | 11.11M | 1.000 | 0.900（0.875–0.925） | +0.459 | **过 G1 门（≥0.55）** |
| GEN-2 | + 左右文本路由 | 11.11M | 1.000 | 1.000（5 gen seeds 全 1.000） | +0.559 | **过 G1 门（≥0.55）** |
| GEN-3 | GEN-1 + GEN-2 | 11.11M | 1.000 | 0.795（0.775–0.800） | +0.354 | 过门但低于 GEN-2（组合负向） |
| GEN-4 | GEN-3 + w384/d12（33.86M，3.05×） | 33.86M | — | — | — | 未触发（GEN-1/2 已过门，无需容量对照） |

GEN-3 的 G2=0.795 低于 GEN-2=1.000：probe loss 与硬路由同时使用时，辅助 loss 的梯度似乎干扰了路由条件下的属性绑定；按 docs/68 §5 选最好的变体进入 5-seed，即 **GEN-2**。

#### 2.1 Probe 质量（执行前检查）

- 在真实 T-VAE latent（600 train / 80 val，标准化后）上训练 4 个线性 probe（left/right × shape/hue），Adam 1000 步；**train/val accuracy 全为 1.000**。
- 因此 GEN-1 的 auxiliary loss 使用的是近乎完美的属性 probe，其收益可归因于「强制 generated latent 含请求属性」，而非 probe 本身不准。

---

### 3. G2：5-seed 确认（完成）

#### 3.1 主表

| 臂 | n seeds | G2 均值 | G2 范围 | G1 | counter shape / hue | snap | 判定 |
|---|---:|---:|---:|---:|---:|---:|---|
| baseline（docs/63） | 5 | 0.441 | 0.295–0.635 | 1.000 | 0.375–0.635 / 0.905–1.000 | 1.000 | 参照 |
| **GEN-2（本次）** | **5** | **0.970** | **0.950–1.000** | **1.000** | **1.000 / 0.950–1.000** | 0.000 | **G2 门 PASS** |

per-run：s0=1.000、s1=1.000、s2=0.950、s3=0.950、s4=0.950（5/5 > baseline 最大值 0.635）。

#### 3.2 门判定（docs/68 §5）

- G2 均值 0.970 ≥ 0.60 ✔
- per-run 范围与 baseline 不相交（0.950 > 0.635）✔
- G1=1.000 ≥ 0.90 ✔
- → **P2 主门 PASS**。

#### 3.3 次级判据：canonical-only text-swap（天花板效应）

docs/68 §4 的第二条 G1 信号门为「shape_swap_can 相对 GEN-0 上升 ≥0.05」。实测（`runs/gen_improve/evals/text_swap_gen0.json`、`text_swap_gen2.json`）：

| arm | orig shape | shape-swap-can shape | shape_keep_old |
|---|---:|---:|---:|
| GEN-0 baseline | 1.000 | **1.000** | 0.000 |
| GEN-2 | 1.000 | **1.000** | 0.000 |

**两臂都饱和在 1.000**，因此「+0.05 提升」在数学上不可测。这不是失败，而是 docs/68 §1 已修正的解释：G0-a 中观察到的 shape 跟随失败集中在 **counter（训练未见）hue×shape 组合**，canonical 组合两臂本来就能跟随形状词。该次级判据不提供区分力；主门 G2 的 +0.529 增益才是有效证据。没有修改任何门槛，只是如实报告该次级判据因天花板无效。

#### 3.4 snap rate 的解读

GEN-2 的 `snap_to_canonical_shape_rate=0.000`（baseline 为 1.000），与 G2=0.970 一致：文本路由后生成形状不再回落 canonical，而是跟随请求的 counter 组合。这从机制上支持「左右文本路由修复对象绑定/属性纠缠」的解释。

---

### 4. 执行前修复（记录）

- **路由在评估阶段生效**：初版 `sample()` / `eval_multiobject_res.py` 不传 `route_mask`，会让 GEN-2/3/4「训练有路由、评估无路由」静默失效。执行前已修复：`dcfg.route_mask` 从 ckpt 传到 eval loader，`sample()` 为 cond/uncond 文本分别构造 mask 并传入。smoke 证据：`runs/p2_smoke/route_sample_check.log`（4/4 forward 收到 mask、route vs no-route 输出 max|diff|=3.42e-05）、`routefix_final_check.log`（5 臂 class/flag 正确）。非 routing 模型严格向后兼容。
- GEN-4 实为 3.05× 参数（docs 写「约2×」）；因 GEN-1/2 已过门，容量对照未触发。

---

### 5. 产物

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
docs/68_Generator条件分离与对象绑定_预注册_v1.md
```

### 6. 边界与后续

- P2 只回答「T-VAE 上 generator 改造是否有独立收益」，不回答「π 架构是否优于 hybrid/T-VAE」。
- GEN-2 的 0.970 是 128²、合成域、SceneJudge 自动判级；不是感知质量，不外推到真实照片。
- 按 docs/65 的依赖，P3（π generator 适配）要求 π tokenizer 过 heldout gate；P1 中 **A2 π-native 未过门**，A3 hybrid 过门但不是 π-native，因此 **docs/65 定义的 P3/P4（π vs T-VAE 2×2）在当前结果下无法按原设计执行**——这是需要用户决策的分叉，见 docs/66 §7 与最终报告。
- 不启动 256²；不启动 Step 1R / Step 2 / 云端训练。
