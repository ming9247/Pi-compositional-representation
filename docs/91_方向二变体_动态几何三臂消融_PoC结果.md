# 91 方向二·变体 PoC 结果：patch 表征 + 动态 μ,σ 几何（nogeo / fixed / dyn 三臂消融）

> 日期：2026-12-01　｜　性质：**本机 PoC 实测（非正式、2 seed、短预算；用于方向筛选）**
> 承接：docs/89 §5、docs/90。问题：保留**保真 patch 表征**（不换 tokenizer），把"动态 μ,σ 几何"注入 SetGen 的 geometry_bias，能否**优于固定网格 μ,σ / 无几何**？（这检验"方向二有价值的那一半"——自适应几何——是否真是有效杠杆）

---

## 0. 一句话结论

**没有可靠收益**。三臂（nogeo / fixed / dyn）在真实 qwen latent 上同数据/同步数/同 seed 训练：**几何（fixed 或 dyn）只降低"训练拟合"约 4%（train flow 1.131→1.083/1.080），但对 val-flow / 泛化几乎无影响**（2-seed 均值 1.7984 / 1.7977 / 1.7963，差 ~0.001–0.002，**小于 seed 间波动 ~0.002–0.004，且排序在两个 seed 间翻转**）。动态 μ,σ 头**几乎没被学出来**（μ 相对网格只移动 ~0.019≈坐标范围 1%）。→ **"动态 μ,σ 作为注意力 geometry bias" 在这档预算下不是有效杠杆**，与项目既有"几何 bias 会退化为最近邻 / 模块效应随预算与 seed 翻转"（docs/46/54）一致。

> 注意边界：本实验只测**机制（流匹配拟合）**，**不测画质**——64-token 真实域生成本身是噪声（见 §4），画质要 30k/80k/patch2 才谈得上。结论是"没有便宜的、易见的大收益"，不是"全尺度下一定无用"。

---

## 1. 实验设置（三臂仅差几何）

- 数据：`runs/real/qwen15k/latents.npy`（15000×4×32×32，标准化），`split_v2.json`：train 12000 / val 取前 500（固定噪声算 val-flow）。
- 文本：`text_emb.npz`（冻结 CLIP 预计算），`--text_mask` 开，逐样本 text_dropout 0.1。
- 骨干：`SetGenBackbone`（patch=4 → **64 token×64**，w256/d8/h4，~12M）。三臂：
  - **nogeo**：纯 set attention（无位置、无几何 bias）。
  - **fixed**：固定网格 μ0 + 可学 `dmu` 偏移 + 可学 `logσ` + 几何 bias（项目原 setgen）。
  - **dyn**（新）：在上述基础上加**动态几何头**——从当前 token 特征预测 per-sample (Δμ, Δσ)，**按 t 门控**（t→1 数据期才信任；高噪声期退回网格），零初始化使起点等价 fixed。
- 训练：5000 步，batch32，AdamW 2e-4 + cosine，EMA0.999，bf16，grad clip1.0；**2 个 seed**（seed0/1，`--init_seed`/`--data_seed` 同步）。
- 代码：`pi/models/set_gen.py`（新增 `setgen_dyn_geo` 支路）、`pi/models/arms_v2.py`（注册 `setgen_dyn`）、`scripts/train_v2_fast.py`（`--arm setgen_dyn`）。

## 2. 结果：val-flow 曲线与 2-seed 均值

| seed | arm | @1k | @2k | @3k | @4k | @5k |
|--:|---|--:|--:|--:|--:|--:|
| 0 | nogeo | 1.96659 | 1.92909 | 1.88855 | 1.84502 | 1.80038 |
| 0 | fixed | 1.96783 | 1.93118 | 1.89062 | 1.84638 | 1.80063 |
| 0 | **dyn** | 1.96583 | 1.92661 | 1.88422 | 1.83911 | **1.79420** |
| 1 | nogeo | 1.96613 | 1.92770 | 1.88647 | 1.84213 | 1.79638 |
| 1 | fixed | 1.96637 | 1.92791 | 1.88598 | 1.84099 | **1.79481** |
| 1 | **dyn** | 1.96639 | 1.92782 | 1.88631 | 1.84228 | 1.79831 |

**final@5000 的 2-seed 均值**：

| arm | mean | sd(seed) | 说明 |
|---|--:|--:|---|
| nogeo | 1.79838 | 0.00200 | 无几何 |
| fixed | 1.79772 | 0.00291 | 固定网格 μ,σ |
| dyn | 1.79625 | 0.00205 | 动态 μ,σ |

读法：dyn 均值最低，但**优势 0.0015–0.0021 < seed 间 sd 0.002–0.003**；且 **seed0 里 dyn 最好、seed1 里 dyn 最差**（排序翻转）→ **统计上不可区分**。

## 3. 关键诊断：动态 μ,σ 几乎没被激活

对训练后的 `setgen_dyn` 探针（val latent，t=0.9）：
- per-sample μ 相对网格的偏移 ≈ **0.019**（坐标范围 ±1 的 ~1%）；
- `bias_scale` ≈ **0.103**（初值 0.1，几乎没动）；
- 几何头末层权重幅值 ~0.017（学了一点点）。

→ 模型**不"愿意"用内容自适应几何**：因为 geometry bias 对目标函数贡献太小，优化把几何头留在了接近固定的解。**这不是实现 bug，是"该机制在此目标/预算下不被需要"的直接证据。**

另外：train flow 上 fixed/dyn（1.083/1.080）明显低于 nogeo（1.131），但 val-flow 三臂持平 → **几何 bias 只帮"背训练集"，没帮泛化**（与 docs/46"模块效应随预算翻转"、docs/54"几何偏置退化"一致）。

## 4. 视觉（仅确认"生成地板"与"三臂无可见差异"）

![三臂同图对比：nogeo / fixed / dyn](../runs/geo_ablation/compare_3arms.png)

64-token、5k 步的真实域生成**全是噪声/色块**（与 docs/54/56 的生成地板结论一致），三臂肉眼无差异。**这恰好说明：此预算下只能用 val-flow 做相对比较，且画质结论必须等 30k/80k/patch2 才有意义。**

## 5. 结论与对方向的判断

| 方向二的两半 | PoC 结论（docs/90 + 91） |
|---|---|
| **换表征**：连续基元当 tokenizer | **NO-GO**（重建上限远不如 patch：MSE 0.48 vs 0.30、像素 14.4 vs 17.3dB；调 K/预算/网格救不回）|
| **加几何**：patch 上注入动态 μ,σ | **低价值**（val-flow 无可靠收益、动态头不激活；只提训练拟合不提泛化）|

**综合判断**：方向二（无论"换表征"还是"动态 μ,σ 几何"）在**当前这档预算/目标**下都**没有便宜的、可测的收益**。这与项目主线证据完全一致：**绑定约束是数据量 / token 带宽 / 生成地板，不是几何模块**（docs/54/84），且 **π 的已验证优势在"组合泛化"（mo2 G2），不在真实域保真/几何**。

**若仍要救几何这条线，唯一正当做法**：把它作为一个"附加臂"塞进 **Scale-1 量级**（30k 图 / patch2-256token / 80k 步）去比——那是数小时级、且要人评，本机短跑证明不了。**不建议**在低预算继续加几何模块（正是 docs/54 §6"不要做的事"）。

---

## 6. 产物

| 文件 | 说明 |
|---|---|
| `pi/models/set_gen.py` | 新增 `setgen_dyn_geo` 动态几何支路（t 门控、零初始化）|
| `pi/models/arms_v2.py` | 注册 arm `setgen_dyn` |
| `scripts/train_v2_fast.py` | `--arm setgen_dyn` |
| `runs/geo_ablation/{setgen_nogeo,setgen,setgen_dyn}[_s1]/` | ckpt + val_loss.csv + loss.csv |
| `runs/geo_ablation/samples/` | 三臂采样图 |
| `runs/geo_ablation/compare_3arms.png` | 三臂同图对比 |

复现：
```
& D:\Pi\.venv\Scripts\python.exe scripts\train_v2_fast.py --arm setgen_dyn ^
  --data runs\real\qwen15k\latents.npy --split_json runs\real\qwen15k\split_v2.json ^
  --text_npz runs\real\qwen15k\text_emb.npz --patch 4 --steps 5000 --batch 32 ^
  --width 256 --depth 8 --heads 4 --val_every 1000 --text_mask --text_dropout 0.1 --text_dropout_mode sample
```
