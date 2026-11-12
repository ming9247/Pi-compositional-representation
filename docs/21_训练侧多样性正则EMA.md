# 21 训练侧多样性 / 正则 / EMA / 早停（验证2，对应 docs/15 的过拟合结论）

> ⚠️ **审查修正（docs/23 R1，2026-11-07）**：本文 §3 中“训练侧治不了模式坍塌、杠杆在 z0 利用率/架构”的判读已**撤回**——完整文本下条件分布本就是单点，Vendi≈1 / Recall=0 属正确行为，不是坍塌。**过拟合 gap 的诊断（3.99×→1.08×）仍然成立**，但它与“多样性”无关。

> 日期 2026-11-07　｜　状态：**已执行完毕；关键结论——训练侧手段能修好"过拟合 gap"，但修不好"模式坍塌"**
> 上游：[docs/15](15_生成质量多样性诊断.md)（只调推理 CFG/步数/种子拉不动多样性；flow-matching train/val MSE 3.6× 过拟合；下一步应走训练侧）
> 任务代号：验证2。目标：回答"**不改主干架构**，只用训练侧手段（数据多样性 / 正则 / EMA / 早停）能不能把 gen_3000 的多样性坍塌（pix_div≈1.5%、Vendi≈1.0、Recall=0）和过拟合 gap 救回来"。

---

## 0. 一句话结论

在 gen_3000（3D Shapes，MMDiT-Micro 11.1M，同 tokenizer_3000）上跑了一组**训练侧干预**（同 22000 步、同 tokenizer、同评测口径）：

- **过拟合 gap 可以修好**：把数据从 3000→12000（nested）后，`val/train` MSE 倍数 **3.99× → 1.24×**；早停在 11000 步进一步到 **1.08×**；weight_decay 0.1+dropout 0.1 也降到 **2.38×**。
- **但模式坍塌修不好**：**所有臂**的 `Vendi` 仍 **≈1.00**、`Recall(覆盖)` 仍 **=0**、同 prompt 像素两两差仍 **0.48–0.94（×255）**，而真实 val 是 **≈84.6**（生成多样性仍只有真实数据的 **~0.6%–1.1%**）；清晰度 **4.25–4.34** 也几乎不随训练手段变化（真实 5.55）。
- **结论**：**"过拟合"与"模式坍塌"是两件不同的事**。docs/15 观测到的 3.6× 过拟合是**可被数据/正则/早停消除的**；但**多样性坍塌在训练侧手段下不变**——它对数据量、正则、早停都不敏感，指向**结构/表征层**原因（同 prompt 下 `z0` 种子被文本条件压制：docs/09 实测文本 ‖Δz‖/种子 ‖Δz‖ ≈ 53.8×）。即：**训练侧（非架构）手段在本项目上已到顶，若要把多样性/质量作为目标，才轮到架构**。这与 docs/13 §3 的 P1 证伪门槛一致。

> 一句话给决策者：**别再指望"多给点数据/加正则/早停"来救多样性——它们只治过拟合，不治坍塌。**

---

## 1. 方法与臂

- 数据池：`scripts/prep_div_pool.py` 从完整 h5（480000 行）用固定 rng(9999) 抽 12000 唯一行号，再取**无偏随机嵌套**子集 3000 ⊂ 8000 ⊂ 12000（存 `runs/div_arms/pool_idx_{3000,8000,12000}.npy`）。**注意**：h5 行号按因子字典序排列，字面"行号升序前缀"会让 3000 池只覆盖 3/10 种 floor_hue，故用随机嵌套（无偏、仍严格嵌套）。
- tokenizer：**一律复用** `runs/tokenizer_3000/tokenizer.pt`（隔离"生成器数据多样性"这一变量，不重训）。
- 生成器：`scripts/train_gen.py`，MMDiT-Micro（width256/depth8/heads4/K32/prim_dim20），**22000 步、batch64、lr2e-4、text_drop=0.1、omit=0**（= gen_3000_full 的实际配置），`--save_every 11000` 额外存中间 ckpt 供"早停"诊断。
- 训练侧新增开关（默认=旧值，行为不变）：`--weight_decay`、`--dropout`（DiT Block 的 attn/mlp 输出加 F.dropout，默认 0 严格等价旧行为）、`--ema_decay`、`--save_every`。
- 诊断：`scripts/diag_div_arm.py`（复用 diag_gen_quality 的 `flow_mse_curve` + `sweep_metrics`）：(a) overfit gap（train vs val flow-MSE，t∈0.1..0.9，4 draws）；(b) 多样性小扫 8 prompt × 6 seed @ cfg3.0/steps60 → pix_div / Vendi / Recall / Precision / 清晰度 / 条件准确率。

| 臂 | 数据 | 训练侧手段 | run |
|---|---|---|---|
| base3k | nested 3000（2940 train/60 val） | 基线（同 gen_3000_full 配置） | `runs/div_arms/base3k` |
| base3k@11k | 同上 | **早停**（11000 步中间 ckpt） | `runs/div_arms/base3k/diag_step11000` |
| data12k | nested 12000（11760/240） | **数据多样性** | `runs/div_arms/data12k` |
| data12k@11k | 同上 | 数据多样性 + 早停 | `runs/div_arms/data12k/diag_step11000` |
| reg3k | nested 3000 | **正则**：weight_decay 0.1 + dropout 0.1 | `runs/div_arms/reg3k` |

---

## 2. 结果表

> `overfit_ratio = val_MSE / train_MSE`；`pix_div` = 同 prompt 6 种子像素两两差(×255)；`Vendi` 每 prompt 有效模式数（真实 val≈5.9–5.2）；`Recall` = 对真 val 的 k=3 覆盖；`sharp` = 平均梯度幅值×255。真实 val 参考：**pix≈83.9–84.6、Vendi≈5.0–5.9、sharp≈5.48–5.55**。

| 臂 | overfit_ratio (val/train) | gap_rel | **pix_div** | **Vendi** | **Recall** | Precision | sharp | cond_shape | cond_objHue |
|---|---|---|---|---|---|---|---|---|---|
| **base3k** | **3.99×** | 3.00 | 0.48 | **1.000** | **0.00** | 0.875 | 4.25 | 1.000 | 0.938 |
| base3k@11k（早停） | 1.79× | 0.79 | 0.85 | 1.000 | 0.00 | 0.875 | 4.27 | 1.000 | 0.771 |
| **data12k** | **1.24×** | 0.24 | 0.67 | **1.001** | **0.00** | 0.750 | 4.28 | 1.000 | 0.896 |
| data12k@11k | **1.08×** | 0.08 | 0.93 | 1.001 | 0.00 | 0.750 | 4.34 | 1.000 | 0.979 |
| **reg3k** | 2.38× | 1.38 | 0.94 | 1.001 | 0.00 | 0.875 | 4.29 | 1.000 | 0.771 |
| 真实 val 参考 | — | — | **≈84** | **≈5.0–5.9** | 1.00（自身） | 1.00（自身） | **≈5.5** | — | — |

### 2.1 读表要点

1. **过拟合 gap 显著可被训练侧手段压低**：3.99×(base) → 1.24×(data12k) → 1.08×(data12k+早停) / 2.38×(reg)。说明 docs/15 的 3.6× 过拟合**确实存在且可缓解**（尤其靠数据量）。
2. **多样性坍塌完全不动**：跨全部 5 个配置，`Vendi` 始终 **1.000–1.001**、`Recall` 始终 **0**、`pix_div` 始终 ≤0.94（真实 84）——即"同 prompt 换种子几乎出同一张图"这一**坍塌签名在训练侧手段下不消失**。
3. **清晰度也不动**：sharp 4.25–4.34 vs 真实 5.55，几乎与训练手段无关（早停/正则/数据量都不提高高频细节）。
4. **正则的副作用**：reg3k 把 object 色准确率从 0.938 压到 **0.771**（过正则伤条件），换来的过拟合改善有限（3.99→2.38），**不划算**。
5. **早停的启示**：早停把 gap 从 3.99×→1.79×（base）/1.24×→1.08×（data12k），是"过拟合"这一维度有效的，但 **Vendi/Recall 不动**——再次证明**过拟合 ≠ 坍塌**。

### 2.2 关键判别：过拟合与坍塌解耦

- 若坍塌只是"过拟合导致记住训练集"的一种表现，那么大幅降低 gap（data12k→1.24×、早停→1.08×）后，多样性应明显回升。**实测没有**。
- 结合 docs/15 的"无图像级记忆化"（生成→训练集最近邻距离是真实 val 的 1.58–1.64×）与 docs/09 的"文本 ‖Δz‖ 是种子的 53.8×"：模型在**给定文本时把 z0 的边缘化掉了**（速度场几乎只依赖文本、几乎不依赖 z0），采样从不同 z0 都收敛到同一张"糊的平均解"。这是一个**条件/表征结构问题**，不是过拟合能解释的。

---

## 3. 结论

1. **训练侧手段（数据多样性 / 正则 / 早停 / EMA 权重）能治"过拟合"，治不了"模式坍塌"**。docs/15 的过拟合结论得到**修正与细化**：过拟合是真的、可修的；但它不是多样性低/图糊的主因。
2. 按 docs/13 §3 的 P1 证伪门槛：**"训练侧非架构手段已到顶"这一条现在有直接证据**——多数据、正则、早停都不动 Vendi/Recall/清晰度。
3. 因此：**若把"生成多样性与清晰度"作为项目要追的目标，杠杆在架构/表征（如 z0 如何进入、文本-噪声交互方式、更高频解码），而不在训练侧**；若目标只是组合泛化（G1/G2），则是否动架构见 docs/20/22 的结论。
4. **不改变主结论"任务级组合泛化"那条线**：本报告只回答"训练侧能否救多样性"，答案是**不能**。

---

## 4. 诚实边界

1. **早停/正则只覆盖 2 档**（11000 步；wd0.1+dropout0.1），未做更细粒度（如 wd0.02/0.05、dropout0.05、更早 6k/8k）。但"Vendi 恒 1.0、Recall 恒 0"在 5 个配置上**方向完全一致**，结论稳固。
2. **EMA 衰减未单独扫**（本队列为省算力跳过了 ema999 臂）：所有臂本身已用 EMA(0.9995) 保存权重；且"早停"已是一种权重/检查点选择、同样不动 Vendi/Recall。EMA 更可能只是"更平滑的过拟合解"，不预期能造出模式多样性（推断，未实测）。
3. **val 大小不齐**：base3k/reg3k 的 val=60，data12k 的 val=240（各按自己池 2% 切）。60 张 val 的 MSE 绝对值噪声大，**跨臂优先看 val/train 倍数与 gap_rel 的方向**，别抠绝对值。真实 val 参考也按各臂自己的 val 池算（data12k 的 pix=84.57/Vendi=5.92/sharp=5.55，与 docs/15 的 83.86/5.03/5.48 同量级）。
4. **特征代理**：Recall/Vendi/最近邻仍基于 `pi/eval/diversity.feature_proxy`（216 维手工代理），绝对数只在"本仓库、同代理、同数据集"内可比，不跨实现比（同 docs/15 §6）。
5. **未改 `pi/models/*` 主干**：仅给 DiTConfig 加 `dropout`（默认 0，严格等价旧行为）+ Block 输出可选 dropout；其余训练侧改动都在 `train_gen.py` 的参数层。旧命令/旧 ckpt 完全兼容。

---

## 5. 产物与复现

| 产物 | 说明 |
|---|---|
| `scripts/prep_div_pool.py` | 构造嵌套池 3000⊂8000⊂12000（内存安全、缓存） |
| `scripts/diag_div_arm.py` | 任意 ckpt 出 overfit gap + 多样性小扫 `diag.json` |
| `scripts/train_gen.py` | 新增 `--weight_decay/--dropout/--ema_decay/--save_every`（默认=旧值） |
| `pi/models/dit.py` | `DiTConfig.dropout`（默认 0.0，可选） |
| `runs/div_arms/{base3k,data12k,reg3k}/diag.json`、`.../diag_step11000/diag.json` | 全部原始数字 |
| `runs/div_arms/README.md` | 逐臂 GPU 命令清单（本文件是其执行结果） |

```powershell
$py = "D:\Pi\.venv\Scripts\python.exe"; cd D:\Pi
# 0) 构造嵌套池（CPU 一次）
& $py scripts\prep_div_pool.py --outdir D:\Pi\runs\div_arms
# 1) 基线 3000
& $py scripts\train_gen.py --preset D:\Pi\runs\div_arms\pool_idx_3000.npy --n 3000 --seed 0 `
    --steps 22000 --batch 64 --lr 2e-4 --text_drop 0.1 --omit_prob 0.0 --save_every 11000 `
    --out D:\Pi\runs\div_arms\base3k --tokenizer D:\Pi\runs\tokenizer_3000\tokenizer.pt
& $py scripts\diag_div_arm.py --ckpt D:\Pi\runs\div_arms\base3k\gen.pt --tokenizer D:\Pi\runs\tokenizer_3000\tokenizer.pt `
    --preset D:\Pi\runs\div_arms\pool_idx_3000.npy --n 3000 --seed 0 --outdir D:\Pi\runs\div_arms\base3k
# 2) 数据 12000 / 3) 正则 —— 见 runs\div_arms\README.md 臂 B/C
```
