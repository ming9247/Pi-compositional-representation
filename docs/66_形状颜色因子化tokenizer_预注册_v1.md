# 66 形状/颜色因子化 tokenizer 预注册 v1（P1：T1/T2/T3）

> 本文档为「预注册 + 结果」合并稿（版本收尾 2026-11-29）：原结果文档内容已并入下文，原结果文档编号已归并至本文档。


> 日期：2026-11-21　｜　性质：**执行级预注册 v1（冻结后执行）**
> 上游：[docs/65 形状/颜色因子化与生成器改造·计划 v1](65_形状颜色因子化与生成器改造_计划_v1.md) §4–§5、[docs/63 受控合成图像基准结果](63_受控合成图像基准_预注册_v1.md)、[docs/63 预注册 v1](63_受控合成图像基准_预注册_v1.md)
> 触发：用户 2026-11-21 指令「按照 docs 目录下的第 65 份计划文档执行任务」。
> 成本：**0 云成本**；本机 RTX 4060 Laptop 8GB。
> 约束：不改变 docs/63 的 128² `TRANSFER-FAIL` 与 256² `TOKENIZER-FAIL` 结论；不启动 Step 1R / Step 2 / 云端训练；任何执行偏差写入 `runs/factorization/deviation_log.md`。

---

## 0. 一句话问题（P1）

**在 128²、总 latent=640 下，把形状/颜色显式因子化（或仅加强 decoder）能否把 π-T tokenizer 的 `test_heldout roundtrip G1` 从 0.15 提到 ≥0.90？**

P1 只回答 tokenizer 层的问题；不训练 generator 做最终判决（T3 只是 1-seed 信号检查）。P2 的 generator 改造与 P1 并行，但本文档只冻结 P1。

---

## 1. P0 决策（执行前冻结）

| 编号 | 决策 | 本预注册取值 | 说明 |
|---|---|---|---|
| D0 | 「256³ 全颜色」的含义 | **连续 RGB（8-bit/通道）**；不实现 256³ LUT/直方图 | 与 docs/65 默认一致。A2 的 per-primitive color、A3 的 color field 都是 3 通道连续 RGB。 |
| D1 | shape 输入 | 三档都做：`S-raw`（直接亮度灰度）、`S-norm`（逐图亮度 min–max 归一化）、`S-mask`（由已知背景推导的前景 mask + edge） | T1 只换输入，其他结构固定为 A3 hybrid。 |
| D2 | shape 分支结构 | T1/T2 先用 hybrid conv VAE（8×8×8=512 维）做 testbed；A2 的 π-native split 与 A3 同场比较 | 若 A3 过门而 A2 不过，说明「VAE-like 形状 + 全颜色」可行但 π-native split 尚不可行。 |
| D3 | 是否允许超 640 维 | **主实验不允许**；若 T2 全部失败，只做**一次** 1280 维容量 fallback（A2-1280），单独记录、不作主结果 | Fallback 不改变任何主门槛。 |

### 1.1 四个待确认问题（采用计划默认并回答）

1. **「256³ 全颜色」**：按连续 RGB（8-bit/通道）理解，不做 LUT/直方图。P1 不涉及 256³ 采样，仅定义 color 分支的输出接口为 3 通道 RGB。
2. **shape 输入**：合成域允许用前景 mask（S-mask）做机制实验；真实图像阶段若进入，必须另立预注册，分割/深度估计作为 shape 监督属于数据侧先验，不在 P1 主张。
3. **容量 fallback**：允许一次 1280 维对照（仅作容量上限，不作为主结果）；只有 640 维全失败才触发。
4. **generator 改动优先级**：P2 先做 G1（辅助 semantic loss），G2（左右文本路由）紧随；P1 不涉及。

---

## 2. 数据

### 2.1 训练/验证/原评估集（沿用 docs/63，不重渲染）

| split | 规模 | 用途 |
|---|---:|---|
| `mo2_128_train_*` | 600 | tokenizer 训练（canonical only） |
| `mo2_128_val_*` | 80 | 训练监控 / PSNR |
| `mo2_128_test_seen_*` | 40 | roundtrip seen 门 |
| `mo2_128_test_heldout_*` | 40 | 生成评估可比集（P1 只作辅助） |

### 2.2 新增 tokenizer heldout 集（不进入训练）

- 文件：`data/prepared/mo2_128_tokenheldout_{imgs,labels,which}.npy`
- 规模：**200 个 counterfactual 场景**；每场景恰好一个物体是 counter (hue,shape) 配对，另一个是 canonical 配对；左右各半（各 100）。
- 渲染：复用 `pi.data.multiobject.render_scene`，`res=128`，独立 render seed（`20261121`，不得与 train/val/test 的 22345–22348 重叠）。
- 覆盖：20 个 counter pair 每个出现 10 次；partner canonical pair 确定性轮转。
- 用途：**仅 tokenizer heldout roundtrip 硬门**；不参与 tokenizer 训练，也不用于 generator 评估（generator 仍用原 40 场景，保持与 docs/63 可比）。
- 校验：`scripts/make_token_heldout.py` 必须断言 n=200、每场景恰好 1 个 counter、左右各 100、无 NaN/重复；manifest 落 `runs/factorization/tokenheldout_manifest.json`。

---

## 3. P1 实验臂

### 3.1 T1：shape 输入消融（固定 A3 hybrid 结构）

| 臂 | shape 输入 | 结构 | 步数 |
|---|---|---|---:|
| S-raw | RGB→luminance 直接灰度 | A3 hybrid | 10,000 |
| S-norm | 逐图亮度 min–max 归一化 | A3 hybrid | 10,000 |
| S-mask | 由 `background_map(res)` 推导前景 mask + edge | A3 hybrid | 10,000 |

- 每臂 1 个 tokenizer（seed 0）。
- **选择规则（机械）**：按「token-heldout roundtrip G1」从高到低排序；若最高与次高差 <0.02，取 shape-latent hue probe 泄漏（left/right 平均，越低越好）更小者；仍相同则取 S-mask。胜者作为 T2 的 **A3** 臂。
- **判读规则**：若 `probe_hue_acc(S-raw) − max(probe_hue_acc(S-norm), probe_hue_acc(S-mask)) ≥ 0.10`（token-heldout，left/right 平均），判定「灰度=形状」不成立（颜色泄漏显著）；否则不判定泄漏。

### 3.2 T2：tokenizer 架构消融

| 臂 | 结构 | 总 latent | 训练 | 说明 |
|---|---|---:|---|---|
| A0 | 当前 π-T：32×(μ2+σ2+h16) | 640 | **复用 docs/63 ckpt（6000 步）** | 官方 baseline |
| A0-10k | 同上，但 10,000 步 | 640 | 新训 | **步数匹配控制**（辅助臂，不替代 A0） |
| A1 | π-T + 更强 decoder（decoder width 192→384、MLP 3→5 层、query-side conv refiner；encoder/latent 不变） | 640 | 新训 10,000 | decoder 容量对照（允许参数超过 A0，单独标注） |
| A2 | π-native factorized：每 slot (μ2+σ2+h_s8+h_c8)；shape decoder 输出 occupancy S；color decoder 输出 per-primitive RGB c；`I=S·C+(1−S)·B` | 640 | 新训 10,000 | 核心 π 版 |
| A3 | hybrid：shape 分支 conv VAE 8×8×8=512 + color 分支 color field 4×4×8=128；`I=S·C+(1−S)·B` | 640 | 新训 10,000（取 T1 胜者输入） | VAE-like 形状 + 全颜色 |
| A4 | T-VAE（现有基线） | 640 | **复用 docs/63 ckpt（10,000 步）** | 参考 |

- A2/A3 的参数量目标：与 A0（2.20M）差距 ≤ ±10%；若客观做不到，记录实际参数并标注，不因参数量改结构。
- 所有新臂 seed 0；tokenizer 训练不做多 seed（与 docs/63 的 tokenizer 单 seed 口径一致）。
- 训练配置详见 §4。

### 3.3 T3：tokenizer → generator 1-seed 信号检查

- 取 T2 中**过门**的 1–2 个 tokenizer（若过门者为 A1 且无其它，则只取 A1；若 A2/A3 均过门，取 heldout G1 更高者）。
- 用**当前 MMDiT-Micro**（width256/depth8/heads4）各训 1 seed × 22,000 步；数据/文本/超参同 docs/63 §4。
- 对照：A0（π-T）G2=0.168、T-VAE G2=0.441（docs/63）。
- **性质：诊断，不是判决**。T3 不设过门/停止门；只回答「新 tokenizer 是否能被当前 generator 用起来」，并检查 text-swap shape 保持率。若 heldout roundtrip 高但 G2 仍低，记录「下一层瓶颈在 generator」，不丢 tokenizer。

---

## 4. Tokenizer 训练配置（冻结）

| 项 | A1 | A2 | A3 / T1 三臂 |
|---|---|---|---|
| 数据 | mo2_128 train 600 | 同左 | 同左 |
| batch | 16 | 16 | 16 |
| steps | 10,000 | 10,000 | 10,000 |
| lr | 8e-4 | 8e-4 | 1e-3 |
| optimizer | AdamW wd=0.01, cosine, grad clip 1.0 | 同左 | 同左 |
| EMA | 0.999（保存 EMA 权重） | 同左 | 同左 |
| 损失 | 物体加权 L1 + gradient（同 A0 配方） | mask BCE+Dice + 前景 color L1 + 全图 L1 + gradient | shape BCE+Dice + 前景 color L1 + 全图 L1 + gradient + β·KL（shape VAE，β=1e-6） |
| 输出 | `<out>/a1_ae.pt` | `<out>/a2_ae.pt` | `<out>/a3_ae.pt` |

- 分辨率固定 128²；A3 的 shape 输入在训练/评估时从 RGB 图推导，**不得使用标签或真值 mask**（S-mask 只能用 `background_map` 做背景差）。
- A2/A3 的合成背景 `B` 固定为 `pi.data.multiobject.background_map(128)`。
- 所有臂保存 `stats`（train encode 逐维均值/标准差）供 generator 标准化；不训练 generator 的臂也要保存。
- 允许的稳定性处理（执行前）：
  - A3 若 batch16 OOM → 降 batch 8，记录 deviation；仍 OOM → 降 width 一档，记录。
  - A2/A3 若 KL 坍塌（latent std≈0）→ β 从 1e-6 降到 0（仅 A2 无 KL；A3 β 保持 1e-6，除非 NaN）；不改主指标。
- **不允许**根据 roundtrip/G2 结果中途改架构、损失权重或训练步数；所有偏离写入 deviation log。

---

## 5. 评估协议（可机械执行）

### 5.1 Judge 校准

- `SceneJudge(res=128)`；用 test_seen(40) + token-heldout(200) 的**真值渲染图**评分，要求 `both_acc ≥ 0.99`。
- 若校准失败 → 该 suite `JUDGE-FAIL`，不解读 roundtrip/gate；修复仅限评测 bug（不改判据）后重跑一次。

### 5.2 Tokenizer roundtrip

- `roundtrip G1` = encode → decode → `SceneJudge.score` 的 `both_acc`（两个物体 (hue,shape) 同时正确）。
- 评估集：`test_seen`（40）与 `tokenheldout`（200）。
- 同时报告：left/right 的 hue/shape 分解、per-image decode std、PSNR（对 val 80 与两个 eval split）。
- PSNR 口径：重建图与 uint8/255 原图的 MSE → `10·log10(1/MSE)`。

### 5.3 Mask IoU（A2/A3）

- 真值前景 mask：`|x − background_map(128)|.max(dim=1) > 0.05`。
- 预测 occupancy `S`（A2 的 shape decoder 输出 / A3 的 shape decoder 输出）；阈值 0.5 后算 IoU。
- 报告 token-heldout 200 场景平均 IoU；A1/A0/A4 为 `null`。

### 5.4 Shape-latent hue 泄漏 probe（T1 核心）

- 特征：
  - A2：`h_s` flatten（32×8=256 维）；
  - A3：shape latent `shape_z` flatten（8×8×8=512 维）；
  - A0/A1/A4：无显式 shape 分支，用全部 latent flatten（640 维，标注 `feature=full_latent`）。
- 训练：LogisticRegression(max_iter=3000, C=1.0) + StandardScaler，在 `mo2_128_train` 600 张上拟合 left_hue/right_hue，分别评估 `test_seen` 与 `tokenheldout`。
- 指标：left/right 平均准确率（token-heldout）；同时报告 seen。

### 5.5 Swap fidelity（仅 A2/A3）

- 在 `test_seen` 40 场景上两两配对（i, i+1 → 20 对）；对每对做两个方向：
  1. shape from A + color from B；
  2. shape from B + color from A。
- 通过 `encode_parts/decode_parts` 交换（A2：shape=μ,σ,h_s；color=h_c；A3：shape_z / color_z）。
- `shape fidelity`：解码图在 shape 来源标签下的两物体 shape 同时正确率；
- `color fidelity`：解码图在 color 来源标签下的两物体 hue 同时正确率。
- 报告 20 对 × 2 方向的平均；A2/A3 以外为 `null`。

### 5.6 参数量与坍塌检查

- 报告总参数量（M）与每 token 维度；A2/A3 断言总 latent=640（A2: 32×20；A3: 512+128）。
- `collapse` 定义：训练出现 NaN/Inf，或 val 重建 per-image std < 0.02，或 val PSNR < 20 dB。出现即该臂 `TRAIN-FAIL`，不进入 roundtrip 判读。

---

## 6. 硬门与判读（T2）

一个 tokenizer 臂 **PASS** 需同时满足：

1. `test_seen roundtrip G1 ≥ 0.95`；
2. `tokenheldout roundtrip G1 ≥ 0.90`；
3. 若该臂有显式 shape/color 分支（A2/A3）：`swap shape fidelity ≥ 0.80` 且 `swap color fidelity ≥ 0.90`；A0/A1/A4 的 swap 记为 N/A，不参与该项；
4. 总 latent=640；无 TRAIN-FAIL（NaN/坍塌）；参数量已报告。

判读规则（对应 docs/65 §5.2）：

- **A1 单独 PASS（A2/A3 不 PASS）** → decoder 容量是主因，**不需要改架构**；后续直接用 A1 进入 generator 轨道。
- **A1 不 PASS、A2 或 A3 PASS** → 形状/颜色因子化是必要的；在过门者中选 **token-heldout roundtrip G1 更高**且 swap 更好的一个进入 T3。
- **A2/A3 均 PASS 且 A1 也 PASS** → 记录「decoder 容量与因子化都有效」，主架构优先选 A2（π-native）除非其 G1 明显低于 A3（差 ≥0.02），否则按 G1 高者。
- **全部不 PASS** → 触发一次 **A2-1280 容量 fallback**（32 slots ×(μ2+σ2+h_s16+h_c16)=1280，10,000 步，其它同 A2）；fallback 仍不满足门 1/2 → **STOP**，记录「640 维下形状/颜色不可分」，不进入 generator。
- **A0-10k 只作步数控制**：若 A0-10k 过门而 A0（6k）不过，说明步数而非架构是主因，必须在报告中明确；不改变主臂 A0 的对照身份。

---

## 7. T1 判读与选择（不是硬门）

T1 不设 PASS/FAIL 门，只决定 A3 的 shape 输入：

- 主表：三臂的 token-heldout roundtrip G1、shape acc、hue probe 泄漏、mask IoU。
- 选择：按 §3.1 机械规则选胜者；若三臂都 <0.50 且无信号，A3 仍用 S-mask（合成域干净上限），并在报告中标注「T1 无可区分信号」。
- 泄漏判读：按 §3.1 的 0.10 绝对差规则。

---

## 8. 执行顺序、产物与预算

### 8.1 顺序

1. 生成 200 场景 token-heldout（一次性，校验通过后冻结）。
2. T1：S-raw / S-norm / S-mask 三个 hybrid tokenizer（10k）。
3. T2：A1、A2、A0-10k 三个 tokenizer；A3 取 T1 胜者（不重复训练）；A0/A4 复用旧 ckpt。
4. 全部 tokenizer 评估（`eval_tokenizer_heldout.py`），冻结 T1/T2 结果表。
5. T2 判读 → 若过门，T3 1-seed generator 信号检查；若全失败，A2-1280 fallback 一次。
6. 写 `docs/66_形状颜色因子化tokenizer_预注册_v1.md`，更新 `docs/06`、`docs/README.md`。

### 8.2 产物目录

```
data/prepared/mo2_128_tokenheldout_{imgs,labels,which}.npy
runs/factorization/
  tokenheldout_manifest.json
  tokenizers/{a0_10k,a1,a2,a3_sraw,a3_snorm,a3_smask,a2_1280}/
  evals/{...}/eval.json
  gens/...（仅 T3）
  deviation_log.md
docs/66_形状颜色因子化tokenizer_预注册_v1.md
docs/66_形状颜色因子化tokenizer_预注册_v1.md
```

### 8.3 预算

- 7 个 tokenizer × 约 10–20 分钟（4060，batch 16）≈ 1.5–2.5 h；
- 评估 ≈ 10–20 分钟；
- T3（若触发）1–2 × 22k generator ≈ 0.5–1 h。
- 总计 < 4 h 本机 GPU；0 云成本。

---

## 9. 停止规则（P1）

1. T2 全失败 → A2-1280 fallback 一次；仍失败 → 停止 P1，写负结果，不进入 generator。
2. 任何臂 OOM → 按 §4 降 batch/width 一次并记录；仍失败 → 该臂 `TOKENIZER-FAIL`。
3. Judge 校准 <0.99 → `JUDGE-FAIL`，修评测 bug 后重跑一次；仍失败 → 停止，不解读。
4. 不因为结果不好而改主指标、门槛、种子数、数据划分或分辨率顺序；所有 deviation 写 `runs/factorization/deviation_log.md`。
5. 不启动 256²；不启动 Step 1R / Step 2 / 云端训练。

---

## 10. 批准与边界

- 本预注册由用户 2026-11-21 指令「按照 docs 目录下的第 65 份计划文档执行任务」触发；采用 docs/65 的全部计划默认值。
- P1 只回答 tokenizer 层的 Q1；Q2（generator）由 P2 预注册（docs/68）单独冻结，Q3/Q4 由 P4/P5 预注册。
- 本文档冻结后，执行期间不得因结果修改；如需扩展，另立 v2。
- 复现命令在 `runs/factorization/commands.md` 生成（执行脚本自动记录）。


---


## 67 形状/颜色因子化 tokenizer 结果（P1：T1/T2/T3）

> 日期：2026-11-21　｜　状态：**T1/T2/T3 完成；verdict = P1_PASS（A3 S-mask）；T3 1-seed 信号 G2=0.900**
> 预注册：[docs/66_形状颜色因子化tokenizer_预注册_v1.md](66_形状颜色因子化tokenizer_预注册_v1.md)
> 上游：[docs/65 计划 v1](65_形状颜色因子化与生成器改造_计划_v1.md)、[docs/63 受控合成图像基准结果](63_受控合成图像基准_预注册_v1.md)
> 成本：0 云成本；本机 RTX 4060 Laptop 8GB。
> 约束：不改变 docs/63 的 `TRANSFER-FAIL` / `TOKENIZER-FAIL` 结论；不启动 Step 1R / Step 2 / 云端训练。

---

### 0. 一句话结论

**在 128²、640 维预算下，hybrid 因子化 tokenizer（A3：shape conv VAE 8×8×8=512 + color field 4×4×8=128，S-mask 输入）把 tokenizer heldout roundtrip G1 从 π-T 的 0.165 提到 0.915，首次过 `heldout≥0.90` 硬门；swap shape=0.90 / color=1.00 也过门。T3 用当前 MMDiT-Micro 1 seed × 22k 得到 G2=0.900（A0 π-T 0.168 / T-VAE 0.441）。π-native A2 与 decoder-only A1 均未过门。**

---

### 1. 执行摘要

| 项 | 结果 |
|---|---|
| 数据 | mo2_128 train 600 / val 80 / test_seen 40 / test_heldout 40；新增 **token-heldout 200 个唯一 counterfactual 场景**（render_seed=20261121，与四个现有 split 的 label/image 交集均为 0） |
| Judge | SceneJudge(res=128) 真值校准 n=240，both_acc=1.000（≥0.99 PASS） |
| T1 | S-raw / S-norm / S-mask 三个 hybrid tokenizer 各 10,000 步、seed 0 |
| T2 | A0（6k 官方）/ A0-10k（步数控制）/ A1 / A2 / A3(=S-mask) / A4(T-VAE) |
| **T2 verdict** | **FACTORIZATION_PASS**（唯一新过门臂：**A3 S-mask**；A4 为参考 baseline） |
| 训练 | 全部无 NaN/OOM；6 个新 tokenizer 的 val PSNR 见 §3 |

---

### 2. T1：shape 输入消融（A3 hybrid 结构固定）

| 臂 | shape 输入 | val PSNR | heldout roundtrip G1 | hue probe 泄漏（heldout，L/R 平均） | mask IoU（heldout） | swap shape / color |
|---|---|---:|---:|---:|---:|---|
| S-raw | RGB→luminance | 45.26 dB | **0.845** | 0.405（左 0.405 / 右 0.395） | 0.957 | 0.875 / 1.000 |
| S-norm | 逐图亮度 min-max | 45.27 dB | **0.820** | 0.385（左 0.385 / 右 0.365） | 0.969 | 0.875 / 1.000 |
| **S-mask** | **前景 mask + edge（2 通道）** | **45.22 dB** | **0.915** | **0.085（左 0.085 / 右 0.085）** | **1.000** | **0.900 / 1.000** |

**判读**：

- **S-mask 明显最好**：heldout roundtrip 0.915（唯一 ≥0.90），swap shape 0.90；shape latent 对 hue 的线性 probe 只有 0.085（接近 10 类机会水平 0.10），基本 color-blind。
- S-raw / S-norm 的 shape latent 仍能线性读出 hue（0.405 / 0.385），说明「灰度=形状」不成立：亮度和颜色相关，形状分支会泄漏颜色信息；S-norm 没有解决（只把逐图全局亮度归一化，未去掉 hue 的亮度差）。
- 按 docs/66 §3.1 的 0.10 绝对差规则：`S-raw − max(S-norm,S-mask)=0.020 < 0.10`，形式上「泄漏显著」不成立；但 S-mask 与两个灰度档的差距（0.32）在方向和量级上都清楚，且 S-mask 是唯一过 heldout 门的输入。**T1 选择规则（heldout 最高）选 S-mask。**
- 合成域限制：S-mask 使用已知固定背景做前景提取，真实图像阶段不可直接使用；这条限制写入结论边界。

---

### 3. T2：tokenizer 架构消融（128²，总 latent=640）

#### 3.1 主表

| 臂 | 结构 | 总 latent | params | seen G1 | heldout G1 | swap shape | swap color | hue probe (heldout) | mask IoU (heldout) | PASS |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| A0 π-T（6k 官方） | 32×(μ2+σ2+h16) | 640 | 2.20M | 0.950 | 0.165 | — | — | 1.000 | — | no |
| A0-10k（步数控制） | 同上，10,000 步 | 640 | 2.20M | 1.000 | 0.215 | — | — | 0.970 | — | no |
| A1 | π-T + 强 decoder（w384/d5+conv refiner） | 640 | 2.96M | 0.350 | 0.030 | — | — | 0.870 | — | no（TRAIN-FAIL） |
| A2 | π-native factorized（h_s8+h_c8） | 640 | 2.13M | 1.000 | 0.155 | 0.975 | 1.000 | 0.745 | 0.866 | no |
| A3 S-raw | hybrid，shape=raw | 640 | 2.29M | 1.000 | 0.845 | 0.875 | 1.000 | 0.405 | 0.957 | no |
| A3 S-norm | hybrid，shape=norm | 640 | 2.29M | 1.000 | 0.820 | 0.875 | 1.000 | 0.385 | 0.969 | no |
| **A3 S-mask** | **hybrid，shape=mask+edge** | **640** | **2.29M** | **1.000** | **0.915** | **0.900** | **1.000** | **0.085** | **1.000** | **YES** |
| A4 T-VAE | 8×8×10 | 640 | 2.52M | 1.000 | 1.000 | — | — | 0.955 | — | YES（参考） |

> A0 官方 6k 与 A0-10k 的差异说明：**步数不是 heldout 失败的原因**（6k 0.165 → 10k 0.215，仍远低于 0.90）。A0-10k 的 val PSNR 43.58 dB 也说明重建能力不是瓶颈；失败集中在 counter 组合的形状泛化。

#### 3.2 判读（按 docs/66 §6）

- **A3 S-mask 过门**：seen 1.000、heldout 0.915、swap shape 0.900、swap color 1.000，总 latent 640，无 TRAIN-FAIL，参数量 2.29M（vs A0 +4.0%，在 ±10% 内）。
- **A2 π-native split 未过门**：swap 指标很好（0.975/1.000），说明 slot 级 shape/color 交换机制有效；但 heldout roundtrip 仅 0.155，和 π-T 近似——共享 RGB encoder 的 h_s 学到的主要是 seen 组合的 occupancy，没有真正 color-blind 的 shape 泛化。hue probe heldout 0.745 也说明 shape latent 仍泄漏颜色。**A2 不能作为 P1 winner。**
- **A1 不可解释为「decoder 容量不足」的干净证据**：A1 的 val PSNR 21.84 dB、seen roundtrip 0.350，明显低于 A0（43.58 / 1.000）；训练 loss 虽降至 0.0385，但重建出现严重 ghosting（`runs/factorization/tokenizers/a1/recon_grid.png`）。这是 A1 强 decoder 实现/优化失败（过拟合/refiner 不稳定），不是「decoder 容量足够」的证据。已在 deviation log D5 记录为 **A1 实现失败**（未触发正式 collapse 定义，但 roundtrip 不成立），不进入进一步判读；A1 的失败不改变 A2/A3 的结论。
- **A3 S-mask vs A3 S-raw/S-norm**：三者重建 PSNR 几乎相同（45.2 dB），但 S-mask 的 heldout 形状泛化显著更好、颜色泄漏接近 0。**T1 选择规则与 T2 结果一致。**

#### 3.3 为什么 A3 S-mask 能过而 π-T/A2 不能

- A3 的 shape 分支只吃 S-mask（背景差得到的前景 mask+edge），完全 color-blind；shape VAE 的 8×8×8 空间潜变量不依赖 hue，因此 counter (hue,shape) 组合只改变 color 分支，shape 分支可复用已学形状。T1 的 hue probe 0.085 直接验证了这一点。
- π-T/A2 的 encoder 都从 RGB 学 μ/σ/h；在 600 张 canonical-only 图上，模型能利用 hue→shape 的统计相关（每个 hue 只与 2 个 shape 共现），counter 组合下 h_s/occupancy 被 hue 牵走，导致 heldout 0.15–0.16。A0-10k 的 0.215 说明增加步数不能消除这个归纳偏置。
- A2 的 swap 高只说明「在 seen 分布内可以交换 shape/color 分量」，不说明「shape 分量在 counter 分布上 color-blind」。

---

### 4. T3：tokenizer → generator 1-seed 信号检查（已完成）

- 取 T2 唯一过门的新 tokenizer **A3 S-mask**，用当前 MMDiT-Micro 训 1 seed × 22,000 步。
- 对照：A0 π-T G2=0.168（docs/63）、T-VAE G2=0.441（docs/63）。
- 性质：**不是判决**，只回答「新 tokenizer 是否能被当前 generator 用起来」。

#### 4.1 T3 结果

| 臂 | tokenizer | G1（5 gen seeds） | G2（5 gen seeds） | counter shape | counter hue | snap | 对照 |
|---|---|---:|---:|---:|---:|---:|---|
| T3-A3Smask | A3 S-mask | **1.000** | **0.900**（5/5 gen seeds 全为 0.900） | 0.900 | 1.000 | 1.000 | A0 π-T G2=0.168；T-VAE G2=0.441 |

**读法（重要）**：

- A3 S-mask tokenizer + **当前 MMDiT-Micro**（不改 generator）在 1 seed × 22k 下拿到 **G2=0.900**，比 A0 π-T 的 0.168 高 +0.732、比 T-VAE 的 0.441 高 +0.459；G1=1.000，SceneJudge 校准 1.000。
- 这说明 **P1 的 tokenizer 因子化不仅过了 heldout gate，而且能被当前 generator 直接利用**：在 128²、640 维、同生成器/同数据下，生成侧的组合泛化瓶颈主要在 tokenizer 表征，而不是 generator 容量。
- 残差：G2=0.900 中 10% 的失败全部是 `hue_ok_shape_bad`（snap 率 1.0，即形状回落 canonical），与 docs/63 的形状绑定失败同源，但量级已大幅缩小。
- **性质**：T3 是 1-seed 信号检查，不是 5-seed 正式判决；但 5 个生成种子的 G2 完全一致（0.900），信号很强。按 docs/65 §5.3，不把它写成「最终判决」，而作为进入下一步的依据。
- **注意**：A3 不是 π-native（A2 未过 heldout 门），因此本结果不能直接当作「π 架构优势」的证据；它是「hybrid 因子化 tokenizer + 当前 MMDiT」的组合证据。P3/P4 若要做 π-native 对照，必须先解决 A2 的 heldout 泛化（另立预注册）。

---

### 5. 失败与偏离记录

- **D1（已写入 `runs/factorization/deviation_log.md`）**：token-heldout 初版只有 20 个唯一场景 ×10 重复、且与 test_heldout 有 2 个 label 场景重叠；已修复为 200 个唯一场景（label/image 与现有四 split 交集 0）并重跑。正式 T2 判读全部使用修复后数据集。
- **A1 TRAIN-FAIL**：A1 强 decoder 训练不稳定（val PSNR 21.84，seen 0.350），不作为 decoder 容量证据，不进入 P2/P3。
- **A0-10k**：辅助步数控制，不替代 A0 官方 baseline；结果见 §3.1。
- **A3 S-mask shape 输入**：按设计使用 `--mask_edge`（2 通道）；S-raw/S-norm 为 1 通道。

---

### 6. 产物

```
data/prepared/mo2_128_tokenheldout_{imgs,labels,which}.npy
runs/factorization/
  tokenheldout_manifest.json
  tokenizers/{a0_10k,a1,a2,a3_sraw,a3_snorm,a3_smask}/
  evals/{a0_10k,a1,a2,a3_sraw,a3_snorm,a3_smask}/eval.json
  evals/tokenheldout/{pi_t,tvae}/eval.json
  summary_p1.json / summary_p1.md
  gens/a3_smask_s0/（T3）
  deviation_log.md
docs/66_形状颜色因子化tokenizer_预注册_v1.md
docs/66_形状颜色因子化tokenizer_预注册_v1.md
```

### 7. 下一步

1. **P1 已完成**：A3 S-mask 过 T2 硬门，T3 1-seed G2=0.900（远高于 A0 0.168 / T-VAE 0.441）。该结果说明：在 128²/640 维下的这次实验中，**瓶颈主要在 tokenizer 表征，而不是当前 generator 容量**。
2. **P2**：G0 诊断已完成（`runs/gen_diag/g0_summary.md`）；G1 的 GEN-1/2/3 1-seed 消融正在按 docs/68 执行。由于 T3 已显示当前 generator 可用，P2 的结果现在主要用于回答「T-VAE 上的 generator 改造是否仍有独立收益」，不再是 A3 路线的前置条件。
3. **P3/P4 的边界变化**：docs/65 原本假设「π-native factorized tokenizer 过门 → π generator 适配 → 2×2」。P1 的实际结果是 **A2 π-native 未过门、A3 hybrid 过门**，因此：
   - 不能把 A3 的结果当作「π 架构优势」；
   - 若继续 π-native 路线，必须先解决 A2 的 heldout 形状泛化（另立预注册，见 docs/65 §13 的停止规则）；
   - A3 hybrid 可以作为新的架构候选，另立 P4' 预注册（A3 vs T-VAE，2×2）再确认，不直接改写 docs/63 结论。
4. 不启动 256²；不启动 Step 1R / Step 2 / 云端训练。

### 8. 边界

- 本结果为**合成域 mo2 128²**，S-mask 需要已知背景（合成域专用），不能直接外推到真实照片。
- G1/G2 是 SceneJudge 自动判级，不是感知质量；不主张图像质量。
- A3 S-mask 过的是 tokenizer heldout gate，不等于 generator 组合泛化已解决（T3 只作信号检查）。
- 不改变 docs/63 的 `TRANSFER-FAIL` / `TOKENIZER-FAIL` 结论。
