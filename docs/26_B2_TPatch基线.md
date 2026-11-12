# 26 P2 · B2（T-Patch 卷积 AE 主流基线）vs π

> 日期 2026-11-08　｜　性质：**执行结果（新增基线代码 + 3 训练种子）**
> 上游：[docs/24 P0 归因包](24_P0归因包_定稿计划.md) §4 P2 · B2（T-Patch 主流基线，8×8×10=640、同 MMDiT-Micro、同超参、mo2、3 训练种子）
> 上游：[docs/02 方案策划](02_方案策划.md) §3.1（T-Patch=卷积 AE，下采样 8 倍）
> 上游结果：[docs/25 P0 归因结果](25_P0归因结果.md)（A1b 不达标 → 需 B2 分流）
> 产物：`runs/tokenizer_patch_mo2/`、`runs/gen_mo2_tpatch_s{0,1,2}/`、`runs/p2/`（`b2_eval/`、`b2_compare.json`、`b2_ae_check.json`、`b2_report.png`）

---

## 0. 结论先行

用 **T-Patch 卷积 AE（8×8×10=640 维，64 个固定网格 token）+ 同一个 MMDiT-Micro**，在 **mo2 同一数据/超参、3 个训练种子**上训练并评估（cfg3、steps60、同 `SceneJudge`）：

| | G1（已见） | **G2（反规范留出）** | counter hue | counter shape | snap |
|---|---|---|---|---|---|
| **π B0**（docs/18，2 种子） | 1.000 | **0.549**（0.475 / 0.623） | 0.95 | 0.525 | 1.00 |
| **B2 T-Patch**（本次，3 种子） | **1.000** | **0.155**（0.098 / 0.200 / 0.168） | **1.000** | **≈0.10–0.20** | **1.00** |

- **B2 学会了任务**（G1=1.000，AE 重建 45.6 dB），是**有效基线**；
- **B2 的 G2 明显低于 π**：**0.155 vs 0.549，Δ = −0.394**（远大于 π 的种子波动 0.475↔0.623）；
- **两者失败机制相同**：counter 物体 **hue 全对、shape 塌成该色的 canonical 形状、snap=1.000** —— 即“色→形联合绑定、反规范形状被掰回 canonical”在 **T-Patch 上同样存在、且更重**；
- **决定性归因（AE 天花板检查）**：T-Patch AE 对**真实反规范图的 encode→decode roundtrip counter shape = 0.950**（远高于 π tokenizer 的 0.075）⇒ **B2 的解码器/表征保真度不是瓶颈**，其低 G2 是**生成器侧绑定失败**，不是解码器伪影。

**分流判读（docs/24 §5）**：B2-64 明显低于 π → **“π 表征在组合生成上有优势”的信号**。

**已补 token 数对照（T-Patch@32 = 4×8×20，与 π 完全同 token 数/每 token 维）**：
- B2-32 的 **G2 = 0.000**（3 种子全 0），**反而比 64-token 的 0.155 更差（Δ=−0.155）**；
- π 在 **同样的 32 token × 20 维**下 G2 = **0.549**（同 token 数领先 **+0.549**）；
- ⇒ **token 数不是 π 优势的成因**；π 函数基元表征在组合生成上更优。
- **但需诚实注明**：32-token patch AE 自身对 counter 形状的 roundtrip 保真只有 **0.30**（64-token 为 0.95）——粗网格表征也丢了形状保真。这属**表征问题**（而非 token 数问题），反而进一步支持“π 表征更优”，但也意味着 32-token 对照不是“纯生成器”的干净隔离（见 §6/§4）。

综合：**π 表征在“文本条件组合生成”上有优势**的方向稳健；建议再补 T-VAE/T-1D 与更多任务后再写作。

---

## 1. B2 基线实现（严格对齐 docs/24 §4）

| 项 | 取值 |
|---|---|
| 表征 | T-Patch 卷积 AE：图像 64×64×3 → 潜变量 **10×8×8 = 640**，展平为 **64 token × 10 维**（8×8 行优先） |
| AE 结构 | Conv stride-2 ×3（64→32→16→8）+ 1×1 →10ch；对称 ConvTranspose 解码；1.382 M 参数 |
| AE 训练 | mo2 train 600 张，4000 步，batch64，lr1e-3；L1 + 0.5·gradient；**val 重建 PSNR = 45.57 dB** |
| 生成器 | **同一 MMDiT-Micro**：width256 / depth8 / heads4，**只换 `in_proj`（prim_dim=10）与 64 槽位/位置嵌入**（`n_slots=64`）；11.11 M 参数 |
| 训练 | 22000 步，batch64，lr2e-4，text_drop0.1，omit_prob=0.0（=B0 配置）；3 种子 s0/s1/s2；final loss ≈ 0.0064/0.0063/0.0068 |
| 评估 | cfg=3.0、steps=60；G1 5 生成种子、G2 10 生成种子；`SceneJudge` 真值校准 both=1.000 |

> 与 π 的唯一差别是**表征**（固定网格 patch AE vs 自适应函数基元）；生成器、数据、文本、超参、总潜维（640）全部对齐。

---

## 2. 评估结果

### 2.1 G1 / G2（cfg3, steps60）

| run | G1 both | **G2 both** | counter hue | counter shape | snap |
|---|---|---|---|---|---|
| B2_s0 | 1.000 | **0.098** | 1.000 | 0.098 | 1.00 |
| B2_s1 | 1.000 | **0.200** | 1.000 | 0.200 | 1.00 |
| B2_s2 | 1.000 | **0.168** | 1.000 | 0.168 | 1.00 |
| **B2 均值** | **1.000** | **0.155** | 1.000 | ≈0.155 | 1.00 |
| **π B0**（对照） | 1.000 | **0.549** | 0.95 | 0.525 | 1.00 |

- **Δ(B2−π) G2 = −0.394**；3 个 B2 种子的 G2 全落在 **0.098–0.200**，最高者也远低于 π 最差种子（0.475）。
- **机制一致**：B2 的 counter 物体 **hue=1.000**（颜色词完全跟随），但 **shape 只剩 0.10–0.20、snap=1.000**（错形 100% 落在该色的 canonical 形状里）——与 π 的“色→形联合绑定”是**同一失效机制**，只是 **T-Patch 更死**（几乎不残留“形状词独立定形”的能力）。

### 2.2 AE 天花板检查（类比 A0，决定性归因）

| 流程 | counter shape |
|---|---|
| 真实 heldout 图 → **AE encode→decode roundtrip** | **0.950** |
| B2 生成图（decoder-only，生成器输出→解码） | 0.100 |
| B2 生成图 → 再 AE encode→decode | 0.100 |

- T-Patch AE 对**反规范真实图**的 roundtrip 保真 **0.95**（vs π tokenizer 的 0.075）⇒ **B2 解码器完全能渲染 counter 形状**，其低 G2 **不是**解码器/表征保真天花板；
- 生成图（decoder-only）只有 0.10 ⇒ **瓶颈在生成器**：T-Patch 潜空间的文本条件生成学不会“反规范 (hue,shape) 组合”，比 π 生成器更死。

> 反直觉但有据：**T-Patch 的重建保真度更高（45.6 dB / roundtrip 0.95 > π）**，但**生成器侧的组合作业能力更差（G2 0.155 < π 0.549）** ——“重建好”不等于“可被文本组合生成得好”。

---

## 3. 分流判读（docs/24 §5）

| 观察 | 判读 | 下一步 |
|---|---|---|
| B2 G2=0.155 **明显低于** π 0.549（Δ=−0.394），且两者同 snap 机制 | **π 表征在生成器侧组合上有优势**（不仅是任务通病） | 机械分流 → **“转正面证据、准备写作”** |

**但本轮不直接进入写作**，先堵两个洞（见 §4）：token 数混淆、单一基线/任务。

---

## 4. 诚实边界（关键）

1. **Token 数混淆（已补对照，见 §6）**：π=32×20、B2-64=64×10。已训 **T-Patch@32（4×8×20，与 π 同 token 数/维）**：G2=**0.000**，未追平 π=0.549 ⇒ **token 数不是 π 优势的成因**；但 32-token AE 对 counter 形状 roundtrip 仅 **0.30**（形状保真差），该对照被“粗网格表征上限”混淆——仍属**表征**问题，不是 token 数问题。
2. **单一任务 / 单一批线**：只 mo2（色×形 systematicity）、只 T-Patch 一种主流基线；未测 T-VAE / T-1D。
3. **种子数**：π B0 仅 2、B2 有 3 训练种子；G2 对种子敏感（π 0.475↔0.623），但 B2 全 3 种子 <0.20、差距远大于波动，方向稳健。
4. **“π 优势”是生成器侧的组合泛化，不是重建保真**：B2 重建更好（45.6 dB）却生成更差，说明结论只针对**文本条件组合生成**，不能推广为“π 表征处处更优”。
5. **B2 基线充分性**：G1=1.000 说明 B2 已学会任务、非欠拟合；但 22000 步是否对 patch 表征“充分”未做步数消融（与 π 同超参是对齐口径，但对表征难度不一定等价）。

---

## 5. 产物与复现

```powershell
$py = "D:\Pi\.venv\Scripts\python.exe"; cd D:\Pi
# 1) 训练 T-Patch 卷积 AE（~2.3 min，val PSNR 45.6 dB）
& $py scripts\train_patch_ae.py --steps 4000 --out D:\Pi\runs\tokenizer_patch_mo2
# 2) 训练 3 个 B2 生成器（各 ~12.5 min）
foreach($s in 0,1,2){ & $py scripts\train_gen_tpatch.py --ae D:\Pi\runs\tokenizer_patch_mo2\patch_ae.pt --out "D:\Pi\runs\gen_mo2_tpatch_s$s" --seed $s }
# 3) 评估 + AE 天花板检查 + 对照
& $py scripts\p2_b2_eval.py
& $py scripts\_b2_ae_check.py
& $py scripts\p2_b2_compare.py
& $py scripts\p2_make_figure.py
```

| 产物 | 内容 |
|---|---|
| `runs/tokenizer_patch_mo2/patch_ae.pt` / `recon_grid.png` | T-Patch AE（45.6 dB） |
| `runs/gen_mo2_tpatch_s{0,1,2}/gen.pt` | 3 个 B2 生成器 |
| `runs/p2/b2_eval/{arm}_eval.json` + `summary.json` | B2 G1/G2 + 分解 |
| `runs/p2/b2_compare.json` | π vs B2 对照 + 机械分流 |
| `runs/p2/b2_ae_check.json` | AE 天花板检查（解码器非瓶颈） |
| `runs/p2/b2_report.png` | 对照图 |
| `pi/models/patch_ae.py`、`scripts/train_patch_ae.py`、`scripts/train_gen_tpatch.py`、`scripts/p2_b2_eval.py`、`scripts/p2_b2_compare.py` | 新增基线代码 |

---

## 6. 补充实验：T-Patch@32 token 对照（token 数去混淆）

> ⚠️ **v0.15 更新**：本节 32-token 对照用的是"仅 canonical 训练"的旧 32-token AE（counter roundtrip=0.30，受粗网格保真限制）。docs/28 已补一个**在全部 40×40 场景上训练的干净 32-token AE**（roundtrip counter=**1.00**，解码器完美），其生成器 **B2-32f 仍 G2=0.049** ⇒ 干净地排除"解码器/token 数"，结论（π 表征优势、非 token 数）方向不变。详见 docs/28。

**动机**：B2-64（64 token×10）与 π（32 token×20）总潜维同为 640，但 token 数不同。为排除“token 数”这一混淆，补训 **T-Patch@32 = 4×8 网格 × 20 维（32 token×20 维，与 π 完全同 token 数/同每 token 维）**。AE 架构与 64-token 版同族（只是 8×8 后加一个 8×8→4×8 非对称步幅层），**val 重建 PSNR=45.52 dB**（与 64-token 的 45.57 几乎一致）。

### 6.1 结果（cfg3, steps60, 3 训练种子）

| 表征 | token 预算 | G1 | **G2** | counter shape | **AE roundtrip counter shape** |
|---|---|---|---|---|---|
| **π B0** | 32×20 | 1.000 | **0.549**（0.475/0.623） | 0.574 | 0.075（编码器侧，解码器 gen=0.525） |
| B2-64tok | 64×10 | 1.000 | **0.155**（0.098/0.200/0.168） | 0.155 | **0.95** |
| **B2-32tok** | 32×20 | 1.000 | **0.000**（0/0/0） | 0.000 | **0.30** |

- **改 token 数 64→32 让 T-Patch 更差**（G2 0.155→0.000，Δ=−0.155）：**不是“少 token 就更好生成”**，粗网格反而丢了形状细节；
- **π 在 32 token 下 G2=0.549**，同 token 数领先 B2-32 达 **+0.549** ⇒ **token 数不是 π 优势的成因**；
- 但 **32-token patch AE 自身 roundtrip counter 形状只有 0.30**（64-token 为 0.95）：粗 4×8 网格的表征上限本身低于 π 的 0.549 —— 这仍属**表征**问题（固定网格 vs 函数基元），不是 token 数问题。

### 6.2 判读

**`runs/p2/b2t32_compare.json` verdict = `pi_advantage_robust_token_not_cause`**：对齐 token 数后 T-Patch 仍远低于 π，**token 数不能解释 π 的优势**；π 的函数基元表征在“文本条件组合生成”上更优。
**诚实边界**：32-token 对照被“粗网格 AE 形状保真仅 0.30”额外压低，因此它不是“纯生成器”的干净隔离；若要完全干净地分离“表征几何 vs 生成器”，需一个形状保真与 64-token AE 相当的 32-token AE（例如更宽/带跳连的解码器），这属后续可选精修。

### 6.3 复现

```powershell
$py = "D:\Pi\.venv\Scripts\python.exe"; cd D:\Pi
& $py scripts\train_patch_ae.py --steps 4000 --latent_ch 20 --grid_h 4 --grid_w 8 --out D:\Pi\runs\tokenizer_patch_mo2_t32
foreach($s in 0,1,2){ & $py scripts\train_gen_tpatch.py --ae D:\Pi\runs\tokenizer_patch_mo2_t32\patch_ae.pt --out "D:\Pi\runs\gen_mo2_tpatch32_s$s" --seed $s }
& $py scripts\p2_b2_eval.py --arms D:\Pi\runs\gen_mo2_tpatch32_s0 D:\Pi\runs\gen_mo2_tpatch32_s1 D:\Pi\runs\gen_mo2_tpatch32_s2 --ae D:\Pi\runs\tokenizer_patch_mo2_t32\patch_ae.pt --outdir D:\Pi\runs\p2\b2t32_eval
& $py scripts\_ae_check_generic.py --ae D:\Pi\runs\tokenizer_patch_mo2_t32\patch_ae.pt --gen D:\Pi\runs\gen_mo2_tpatch32_s0\gen.pt --out D:\Pi\runs\p2\b2t32_ae_check.json
& $py scripts\p2_b2_compare32.py
& $py scripts\p2t32_make_figure.py
```

产物：`runs/tokenizer_patch_mo2_t32/`、`runs/gen_mo2_tpatch32_s{0,1,2}/`、`runs/p2/b2t32_eval/`、`runs/p2/b2t32_ae_check.json`、`runs/p2/b2t32_compare.json`、`runs/p2/b2t32_report.png`。
