# 93 E-A 结果：A2-CB 的组合泛化到底靠不靠 oracle mask？（shape 输入源消融）

> 日期：2026-12-01　｜　性质：**本机 PoC 实测（1 训练 seed × 5 生成 seed；筛查级）**
> 承接：docs/92 E-A。代码：`pi/models/factorized_tokenizer.py`（新增 `shape_source`）、`scripts/train_tokenizer_factorized.py --shape_source`、`scripts/eval_a2cb_shape_source.py`、`scripts/summarize_shape_source.py`。
> 问题：A2-CB 在 128² 的 G2=0.985 是"color-blind 因子化"架构的功劳，还是"我们直接喂了 oracle 前景 mask"的功劳？

---

## 0. 一句话结论（反直觉、且是**好消息**）

**oracle mask 不是必需的。** 固定 A2-CB 的双 encoder 因子化架构 + MMDiT 生成器，只把 shape 分支输入从 **oracle mask** 换成 **归一化亮度(Y-norm)**，G2 从 1.000 → **1.000**（完全持平）；换原始亮度 lum → 0.945；**连喂原始 R,G 颜色通道（leaky）→ 0.975**。即：**"组合优势"不来自"喂了分割 mask"，而来自"双 encoder + `S·C+(1−S)·B` 的显式形状/颜色因子化解码"这一架构本身**——它对 shape 输入源几乎不敏感。

→ 这**反驳了"A2-CB 只是靠 oracle mask 作弊"的质疑**（对合成域而言）。但请见 §3 的两个诚实边界：**任务已在天花板（G2≈1.0，区分度低）**，且**该解码依赖"已知固定背景 B"**——真问题从"要不要 mask"转移到了"要不要/如何估背景"。

---

## 1. 设置（只变 shape 分支输入，其余全同）

- 数据 mo2_128：600 train / 80 val / 40 seen / 40 heldout（color×shape systematicity）。
- Tokenizer：A2-CB（双 encoder，32×20=640），**唯一变量 = shape 分支输入源**：
  - `mask`：`|x−bg|` 前景 mask(+edge) —— oracle，用已知背景（原 A2-CB）；
  - `lum`：`Y=0.299R+0.587G+0.114B`(+edge) —— 无 oracle；
  - `lumnorm`：逐图 min-max 归一化 Y(+edge) —— 无 oracle；
  - `leaky`：原始 `R,G` 两通道 —— 颜色泄漏对照（最"该失败"的）。
- 训练 tokenizer：6000 步 batch16；生成器：`train_gen_pi --arm piG0`（MMDiT-Micro 11.11M）22000 步 batch64，text_drop0.1；评估：`eval_multiobject_res` 5 生成种子、steps60、cfg3.0、SceneJudge。
- **1 个训练 seed**（筛查级；差异小，后续需补种子）。

## 2. 结果

![E-A](../runs/shape_source/fig_shape_source.png)

| shape 输入 | val PSNR | tokenizer roundtrip heldout | roundtrip counter-shape | hue 探针↓ | shape 探针↑ | G1 | **G2** | counter-shape |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| **mask (oracle)** | 36.9 | 1.000 | 1.000 | 0.184 | 1.000 | 1.000 | **1.000** | 1.000 |
| **lumnorm (Y-norm)** | 36.5 | 0.925 | 0.950 | 0.253 | 0.982 | 1.000 | **1.000** | 1.000 |
| lum (Y) | 37.1 | 0.900 | 0.900 | 0.251 | 0.853 | 1.000 | **0.945** | 0.945 |
| leaky (R,G) | 36.9 | 0.775 | 0.775 | 0.268 | 1.000 | 1.000 | **0.975** | 0.975 |

（hue 探针 chance=0.1，shape 探针 chance=0.25；G2 窗口预登记 10–50%，这里全部远超→任务偏易。）

## 3. 三个读法

1. **oracle mask 可去掉**：lumnorm 完全持平（G2 1.000）。真实/无分割场景下，**归一化亮度就够**（至少对这类固定背景合成任务）。
2. **"color-blind 输入"不是承重点**：连 leaky(R,G) 都 0.975。原因是 A2-CB 的 shape/color 是**两个独立 encoder**：颜色只能经 `color_head(h_c)`（来自 color encoder）上色，shape 分支即使含颜色也不会被用来填色 → **显式因子化解码强制了形状/颜色解耦**。这**修正**了 docs/70 的说法——那里"mask vs 共享RGB"同时改了两件事（**单 encoder→双 encoder** + mask），真正的承重块是**双 encoder 因子化**，不是输入是否 color-blind。
3. **天花板 + 已知背景**（诚实边界，必须写）：
   - G2 全部 ≥0.945，**任务太易**（区分度低），"mask 不影响"可能是"任务没难到能区分"；
   - 解码 `I=S·C+(1−S)·B` 里的 **B 是合成域已知的固定背景**（所有变体都共享这个"拐杖"）。真实照片 B 未知 → 该合成式不直接成立。**所以真正的迁移瓶颈是"背景不可知"，不是"没有 mask"。**

## 4. 结论与下一步

- **对论文**：可正面主张——"**在固定背景的受控合成域，显式形状/颜色因子化解码带来近满的组合泛化，且不依赖 oracle 分割 mask（亮度即可）**"。这条比"π 表征/函数基元"稳、且挡掉"你给了分割"的审稿攻击。
- **不能主张**：跨到真实图（背景未知 / 亮度含复杂背景纹理未测）；也不能说"mask 完全无用"到需要更难任务验证。
- **下一步（按价值）**：
  1. **E-C 更难任务（mo2c3 三物体）**：把 G2 拉到判别窗（0.2–0.7），再比 mask/lum/lumnorm，看"输入源"在**有区分度**时是否仍无关；同时看 3 物体绑定是否崩。
  2. **因子化背景（B 也要预测/分离）**：把 `S·C+(1−S)·B` 的固定 B 换成可学/预测的背景分支，是走向真实域的关键一步（也和"真实域无 mask 但有背景"的卡点直接对口）。

## 5. 产物
```
runs/shape_source/{mask,lum,lumnorm,leaky}/a2cb_ae.pt + eval.json     # tokenizer + 探针
runs/shape_source/gen_<src>/gen.pt + eval/eval.json                  # 生成器 + G2
runs/shape_source/fig_shape_source.png, summary_shape_source.json
scripts/{train_tokenizer_factorized.py,eval_a2cb_shape_source.py,summarize_shape_source.py}
```
