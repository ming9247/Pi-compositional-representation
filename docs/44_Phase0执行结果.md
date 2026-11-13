# 44 Phase-0 执行结果：去重真留出、text dropout、位置/算子修复与 10k A/B 筛选

> 日期：2026-11-13　｜　性质：**按 docs/43 档 0 执行**（本机 RTX 4060 Laptop 8GB，¥0）
> 上游：[docs/43](43_架构下一步路线图.md)（路线图）、[docs/42](42_A组正式对照结论.md)（A 轮）
> 代码：`pi/models/arms_v2.py`（v2_pos / v2_op_mode / v2_geo_cap）、`scripts/train_v2_fast.py`（text_dropout / save_best）、`scripts/sample_v3.py`（cfg / save_latents）、`scripts/make_dedup_split.py`、`scripts/phase0_val_ckpts.py`、`scripts/eval_protocol_v2.py`

---

## 0. 一句话结论

**按顺序执行完成档 0 的全部工程项，并跑出第一轮干净 A/B：`bounded operator`（B2）在真留出上稳定优于 legacy（10k：1.658 vs 1.719，−3.6%；20k-schedule：1.687 vs DiT 1.742，−3.2%），且 legacy 在 20k 复跑中第 6k 步塌陷（loss→2.0）、bounded 不塌；`Fourier 位置编码`（B1）反而显著变差（1.945，+13%），原因是它让模型更快记住训练图（train loss 0.80 vs 1.16，val 更差）；`geo cap`（B3）中性（1.6578 vs 1.6576）。** 这直接改变 docs/43 的优先级：B2 应保留并放大，B1 应换成"低频谱/可学习 pos"再试或暂时放弃；**1223 张唯一图的最佳训练预算约 10k，20k 只会过拟合——下一步瓶颈是数据量，不是步数**。

---

## 1. 数据：从 2430 到 1529（真留出）

| 项 | 数值 |
|---|---|
| 原图 | 2430 |
| 精确重复组 | 788（741×1 / 677×2 / 109×3 / 2×4）|
| 丢弃重复 | 901 |
| **唯一图** | **1529** |
| 近重复（RMS<0.02） | 0 对（最近邻最小 RMS 0.0430）|
| 新 split（seed 0, 8:1:1） | **train 1223 / val 153 / test 153** |
| 跨 split 哈希重叠 | 0 / 0 / 0 |
| 旧 val 230 在新 split 的分布 | train 192 / val 21 / test 17；旧 val 与旧 train 本身重叠 149/230=64.8% |

产物：`runs/real/guofeng1529/{latents.npy, caps_v2.json, text_emb.npz, manifest.json, split_v2.json, dedup_report.json, eval_caps_v2.json}`。
注：`manifest.json` 沿用旧的 `latent_channel_mean/std` 与 `scaling_factor=0.18215`，保证旧 ckpt 可直接在新数据上推理。

> 重要说明：新 split 是为**新训练**准备的。旧 A 轮 ckpt 见过旧 train 的 1453 张唯一图，新 val 的 153 张里只有 7 张是旧模型没见过的——所以"旧 ckpt 的真留出"仍只能用旧 81 张未见图。
>
> **旧 ckpt 真留出复算**（`runs/_phase0/old_ckpt_true_holdout.json`，旧 split 的 81 张未见图）：v≡0 **2.006** / 共享协方差高斯 **1.413** / π **7.365** / π_v2a **10.099** / π_v2b **7.570** / DiT **16.513** / MMDiT **15.522**。结论不变：**所有 90M 模型都远差于"什么都不做"和 2 千参数高斯**。

---

## 2. 代码改动（全部向后兼容）

### 2.1 `pi/models/arms_v2.py`
- `ArmConfig` 新增 `v2_pos="none"`（`fourier`）、`v2_op_mode="legacy"`（`bounded`）、`v2_geo_cap=False`。
- `FourierPosEmbed`：8 频带 sin/cos（32 维）→ MLP（末层零初始化），仅在 `v2_pos=="fourier"` 时创建；接在 `in_proj` 后。
- `PiV2Block` bounded 模式：`x = x + γ_l·(LN(x)·(1+0.5tanh(scale)) + 0.5tanh(shift))`；低秩项 `x = x + γ_o·((LN(x)@U)@Vᵀ)/max(1,‖U‖_F‖V‖_F)`（逐样本谱范数 ≤1）；γ 零初始化。
- `geometry_bias` 在 `v2_geo_cap` 时 `bias_scale=0.2·sigmoid(raw)`、`σ∈[0.5,2.0]`。
- **兼容性验证**：三个旧 ckpt（pi_s0 / pi_v2a_s1 / pi_v2b_s0）`strict=True` 加载成功；legacy 前向与改动前 **bitwise 相同**；2×2×2 组合 48 次 forward 无 NaN。

### 2.2 `scripts/train_v2_fast.py`
- `--text_dropout p`：整 batch 以概率 p 替换为 null 条件（CFG 训练必需）。
- `--save_best`：val 改善时保存 `model_best.pt`（EMA 权重 + best_val/best_step）。
- `--v2_pos / --v2_op_mode / --v2_geo_cap` 透传。
- `--resume` 可加载 `model.pt` 的权重并回填 loss.csv；**但它不含 optimizer/scheduler/EMA shadow，不是等价续训**（实测 LR 重启会把 val 从 1.72 打到 1.96，见 §4）。

### 2.3 `scripts/sample_v3.py`
- `--cfg`：`v = v_uncond + cfg·(v_cond − v_uncond)`。
- `--save_latents`：保存 `(N,64,64)` 生成 latent，供 NN 距离/记忆化评测。

### 2.4 新评测脚本
- `scripts/eval_protocol_v2.py`：真留出参考集 + **CMMD**（CLIP 特征 RBF-MMD + bootstrap CI）+ CLIP-score + 多样性 + **到训练集最近邻 latent 距离 / 复制率**。
- `scripts/phase0_val_ckpts.py`：在任意 split 上重算旧 ckpt 的 val-flow-loss。

---

## 3. 10k 筛选 A/B（seed 0，batch 32，w560，d12，text_dropout 0.1）

| run | 配置 | best val ↓ | best step | final val | 末200 train loss |
|---|---|---|---|---|---|
| `pi_base` | legacy operator | 1.7188 | 10000 | 1.7188 | 1.2084 |
| `pi_op` | **bounded operator** | **1.6576** | 10000 | 1.6576 | 1.1644 |
| `pi_pos` | Fourier pos | 1.9451 | 10000 | 1.9451 | 1.2805 |
| `pi_pos_op` | Fourier + bounded | 1.7066 | 10000 | 1.7066 | **0.7967** |
| `pi_op_geo_10k` | bounded + geo cap | 1.6578 | 10000 | 1.6578 | 1.1858 |
| `dit_ref_10k` | DiT w576（强基线） | 1.6740 | 10000 | 1.6740 | 0.9628 |

**读法**：
1. **bounded operator（B2）是唯一稳定增益**：同一步数 1.658 vs legacy 1.719（−3.6%）；且 val 曲线全程低于 baseline（2k 1.942 vs 1.967；4k 1.873 vs 1.911；6k 1.799 vs 1.845；8k 1.725 vs 1.777）。
2. **修好算子后，π 从"明显差于 DiT"回到"略优于 DiT"**：legacy π 比 DiT 差 2.7%（1.719 vs 1.674），bounded π 比 DiT 好 1.0%（1.658 vs 1.674）。这是"修 bug 回到基线"，**不是"π 架构赢了 DiT"**——它的意义是：后面的模块对比终于可以在一个不落后的基线上做。
3. **Fourier 位置编码（B1）单独使用是负向的**：1.945（+13.2%），且 val 曲线在 6k–8k 还往上走。配合 bounded 后（pi_pos_op）train loss 降到 **0.797**（全场最低）但 val 仍 1.707（差于 pi_op 1.658）——**典型的"更容易记住训练集、但泛化更差"**。这与 Kamb & Ganguli 2025 的"局部性/平移等变阻止记忆化"一致：加绝对位置 = 削弱这种保护。
4. **geo cap（B3）与不 cap 完全重合**：1.6578 vs 1.6576（val 曲线逐点几乎相同）→ **B3 在此规模是中性操作**，可保留（防止未来 σ/bias 失控）但不必作为"性能改进"宣称。
5. **所有配置在 10k 时 val 仍在下降**（best step=10000），说明 10k 只够看方向，不够定终值。

![10k val curves](assets/44_phase0_10k_val.png)

---

## 4. 20k 对照（bounded π vs DiT）

**先记录两个工程负结果**：
1. `--resume` 从 `model.pt` 续训：`model.pt` 不含 optimizer/scheduler，LR 重启把 val 从 1.72 打到 1.96（已隔离 `_invalid_pi_base_20k_resume/`）。**结论：续训必须保存 `ckpt.pt`（含 opt/sched/ema_shadow）。**
2. `pi_base_20k`（legacy，fresh，seed0）：第 6k 步后 train loss 从 1.94 升到 **2.00（= v≡0）**、10k val 1.984 → **A 轮 `pi_v2a_s0` 塌陷的直接复现**（已隔离 `_collapsed_pi_base_20k/`）。这也说明 legacy 算子本身就是要被替换的对象，不必再跑它的 20k 基线。

| run | 配置 | best val ↓ | best step | 备注 |
|---|---|---|---|---|
| `pi_op_20k` | bounded，20k cosine | **1.6871** | 10000 | 10k 后回升：12k 1.702 / 14k 1.777 |
| `dit_ref_20k` | DiT w576，20k cosine | 1.7424 | 10000 | 同样 10k 后爆涨：12k 1.837 / 14k 2.047 |

**20k-schedule 对照结论**：同一 20k cosine 预算下，**bounded π 的 best val（1.6871）比 DiT（1.7424）低 3.2%**，且两者都在 **第 10k 步早停**——说明 **1223 张唯一图的最佳训练预算约 10k，20k 只会过拟合**。这是本项目第一次在"同数据、同参数预算、同 schedule、真留出"下，π 系模型稳定优于 DiT 的正结果；但它来自"修掉 legacy 算子 bug + 早停"，不是来自函数基元表征，因此只能算"回到可竞争基线"，不能当作架构优势。

---

## 5. 生成评测（5 臂 × 2 CFG × 32 caption × 4 seed × 40 步）

参考集：guofeng1529 **val 153 张真留出**；指标：CMMD（CLIP 特征 RBF-MMD，越低越好）、CLIP-score、同 caption 换 seed 多样性、到训练集最近邻 latent 距离。

**绝对量级校准**：真实 val 内部 split-half CMMD = **−0.002（p10 −0.005 / p90 +0.004）**——真实分布自身约等于 0。而所有 10k 模型都在 **1.0 左右**，**离真实分布极远**；此时臂间 0.03–0.10 的差异是二阶量，且对 CFG 敏感（同一臂 CFG 1.0→2.0 可差 0.1）。

| arm | CMMD↓ (CFG1.0) | CLIP↑ | div↑ | NN_train↓ | CMMD↓ (CFG2.0) | CLIP↑ (2.0) |
|---|---|---|---|---|---|---|
| pi_base | 1.0781 | 0.1533 | 0.0498 | 1.0119 | **0.9798** | 0.1534 |
| pi_op | 1.0791 | 0.1506 | 0.0484 | 1.0595 | 1.0762 | 0.1510 |
| pi_pos | 1.0905 | **0.1246** | 0.0461 | 1.1984 | 1.0636 | **0.1279** |
| pi_pos_op | **1.0487** | **0.1555** | **0.0552** | 0.9935 | **1.0336** | **0.1552** |
| dit_ref | 1.0673 | 0.1546 | 0.0491 | 1.0147 | 1.0537 | 0.1555 |
| *真实 split-half 下限* | *≈0.00* | — | — | *0.9065* | — | — |

**诚实解读**：
- 10k 步的生成图**抽样看是抽象色块**（远未收敛），所有指标的绝对值都不可用于"画质"判断；**不要用这轮 CMMD 选架构**。
- 唯一与 val 一致的是 **pi_pos 的 CLIP-score 明显最差（0.125 vs 0.155）**——Fourier 位置编码同时损害泛化与文图一致，进一步支持"B1 不保留"。
- `copy_rate(<0.5×真实参照)=0` 对所有臂成立：**10k 还没有出现 A 轮那种"复刻训练图"**（NN 1.0–1.2 vs 真实参照 0.91，说明生成图比真实图更"不像"训练集，即过度平滑而非复制）。
- `pi_pos_op` 的 CMMD 最好但 val 最差（除 pos 外）——再次说明**单一指标会骗人**；CMMD 在弱模型上奖励"色彩分布宽"而非"条件准确"。

![10k 生成对比（caption0，CFG2.0，seed 0–3）](assets/44_phase0_gen_compare.png)

> 上图直观显示：10k 步四个臂都还是抽象色块；`pi_base` 在 CFG2.0 下明显偏暗（CFG 与 legacy 算子耦合的又一症状），`pi_op`/`pi_pos_op`/`dit_ref` 更接近"彩色马赛克"。**此图只用于说明"远未收敛"，不作为画质排序。**

### 5.2 20k-schedule 生成指标（bounded π vs DiT，8 seed × 32 caption = 256 图/臂）

| arm | CMMD↓ (CFG1.0) | CLIP↑ | div↑ | NN_train↓ | CMMD↓ (CFG2.0) | CLIP↑ (2.0) |
|---|---|---|---|---|---|---|
| `pi_op_20k`（best@10k） | 1.0723 [1.055,1.099] | **0.1555** | 0.0509 | 1.0232 | 1.0625 [1.046,1.089] | **0.1557** |
| `dit_ref_20k`（best@10k） | **1.0561** [1.040,1.082] | 0.1509 | 0.0538 | 0.9556 | **1.0429** [1.028,1.067] | 0.1506 |
| *真实 split-half 下限* | *≈0.00* | — | — | *0.9065* | — | — |

**读法**：CMMD 略偏 DiT（1.056 vs 1.072 / 1.043 vs 1.062），CLIP 略偏 π（0.1555 vs 0.1509）；两者仍远离真实（≈1.0 vs 0）。**val-loss 上 π 的 3.2% 优势没有转化为 CMMD 优势**——这与 docs/42 §3 的"val-flow-loss 与感知质量方向不一致"完全一致。到 20k 为止，生成指标仍不足以支持"π 架构优于 DiT"；只能支持"bounded π 在 val 上不输 DiT"。

---

## 6. 结论与下一步（Go/No-Go）

**本轮结论（按证据强度排序）**：
1. **B2（bounded operator）保留**：10k 真留出 1.658 vs legacy 1.719（−3.6%）；20k-schedule 复核 1.687 vs DiT 1.742（−3.2%）。更关键的是 **legacy 在 20k 复跑中第 6k 步塌陷（loss→2.0），而 bounded 不塌**——稳定性与性能双重价值。
2. **B1（Fourier 位置编码）不保留（按当前实现）**：单独用 −13%，配合 bounded 仍差于 bounded-only；CLIP-score 也最差。机制上它让 train loss 从 1.16 降到 0.80 但 val 变差 → **增加的是记忆化，不是泛化**。
3. **B3（几何封顶）中性**：1.6578 vs 1.6576，曲线重合。可保留作为"防未来失控"的安全阀，但不构成性能理由。
4. **20k 不是更好的预算**：1223 张唯一图下，bounded π 与 DiT 都在 **第 10k 步早停**（π 1.687 / DiT 1.742），之后 val 回升（π 14k 1.777；DiT 14k 2.047）。**这说明下一步的瓶颈是数据量（方向 E），不是步数。**
5. **生成指标仍不支持架构优势**：20k-schedule 下 CMMD 略偏 DiT、CLIP 略偏 π（互有胜负，且都远离真实≈0）。**"π 架构更好"在真实图像上仍没有干净证据；bounded π 只达到"与 DiT 可竞争"。**
6. **工程教训**：`model.pt` 不含 optimizer/scheduler，不能直接续训（会把 val 从 1.72 打到 1.96）。**档 1 必须每 2k 存 `ckpt.pt`（含 opt/sched/ema_shadow）**。

**下一步（档 1 的最小改动版）**：
- **优先扩数据，而不是加步数**：1223 张唯一图下 10k 已是最佳；档 1 先把唯一图扩到 **10k 级**（wikiart 单风格 / DiffusionDB 过滤），再重做 10k→20k 的早停扫描；
- 加跑一个"低频谱 Fourier（k≤3）"或"可学习 per-token pos"作为 B1 的第二次机会（如果仍负向就彻底放弃绝对位置）；
- 生成评测：`32 cap × 16 seed = 512 图/臂`、CFG 扫 {1.0,1.5,2.0}，用 CMMD + CLIP + NN + 人评（50 张 2AFC）四联判据；
- 全消融 2×2×2 在 **10k 图 / 10k 步**上做（而不是 1223 图 / 20k 步），这样才有足够数据把"模块效应"从"记忆化噪声"里分离出来。

---

## 7. 复现命令

```powershell
$py = "D:\Pi\.venv\Scripts\python.exe"
cd D:\Pi
# 数据
& $py scripts\make_dedup_split.py
# 10k 筛选
powershell -ExecutionPolicy Bypass -File scripts\_phase0_queue.ps1 -Steps 10000 -Only "pi_base,pi_pos,pi_op,pi_pos_op"
# 20k 关键对照（bounded π vs DiT；legacy 会塌陷）
powershell -ExecutionPolicy Bypass -File scripts\_phase0e_queue.ps1 -Steps 20000
# 汇总
& $py scripts\_phase0_summarize.py
```

产物：`runs/_phase0/<run>/{train_console.log, loss.csv, val_loss.csv, model.pt, model_best.pt}`。
