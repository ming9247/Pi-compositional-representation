# 90 方向二 PoC 结果：LatentFunc 连续基元 tokenizer 的"潜空间重建门"

> 日期：2026-12-01　｜　性质：**本机 PoC 实测（非正式、单 seed，仅用于方向筛选）**
> 对应：docs/89 §4 方向二；落地代码 `pi/models/latent_func.py`、`scripts/train_latent_func_gate.py`、`scripts/eval_latent_func_decode.py`
> 问题：把"刚性 patchify"换成"VAE 潜空间连续函数基元（μ,σ,h）"，在**同样的 640 维 latent 预算**下，重建上限能否打平/超过刚性 patch-AE？（这是方向二作为"真实域生成桥"的必要条件）

---

## 0. 一句话结论

**重建门 FAIL，且差距很大**：在 qwen15k 真实 latent（15000×4×32×32）上、同为 640 维预算、同数据/步数/损失，**Patch-AE 的重建全面优于 LatentFunc**（潜空间 MSE 0.301 vs 0.526；解码像素 PSNR 17.28 vs 13.72 dB；LatentFunc 参数量还更大 0.39M vs 0.18M）。而且**加预算（1280/2560 维）、加基元数（K=128）、换细网格(16×16 μ)+低σ+高频**都救不回来——**瓶颈是"高斯基元解码器只能表达低频、平滑的场"，不是基元数量或预算**。视觉上：LatentFunc 全部塌成**彩色色块**，Patch-AE 还能保住人脸/帽子/兔子等粗结构。

→ **"用连续基元替换 patchify 作为真实域生成表征"这一步：NO-GO。**
→ 但注意：**这不否证"组合泛化"主张**（项目早有"重建保真 ⟂ 组合泛化、且反相关"的证据 docs/84 E3）。正确结论是：**方向二有价值的那一半不是"换表征"，而是"在保真的 patch/VAE 表征上叠加动态 μ,σ 几何"**（见 §5 修正建议）。

---

## 1. 实验设置（公平、同口径）

- **数据**：`runs/real/qwen15k/latents.npy`（15000×4×32×32 float16，冻结 SD-VAE `encode.mode()*sf`）。按 manifest 通道均值/方差标准化（std≈1），与 `train_v2_fast` 的 `z1` 同口径。
- **划分**：固定随机 14250 train / 750 val（`split.npz`，两模型共用同一划分）。
- **训练**：5000 step，batch 64，AdamW lr 1e-3 wd0.01 + cosine，bf16，grad clip 1.0；**两模型同损失** `MSE + 0.5·L1`（在标准化 latent 上）。
- **模型**：
  - `PatchLatentAE`（刚性基线，T-Patch 风格）：conv 4×32×32 → **8×8×10 = 640** → conv 重建；0.177M。
  - `LatentFuncTokenizer`：FuncEncoder 竞争式双 softmax → K 个 (μ2+σ2+h)，LatentFuncDecoder（Fourier 坐标 + 马氏局部性 attention）→ 4×32×32；主线 K=32/feat16=640，0.393M。
  - 变体：K64-f6(640)、K64-f16(1280)、细网格 stem/2 + σ∈[0.02,0.4] + 10 频带/16 频率 的 fine_e(640)、fine_x2(1280)、K128(2560)。
- **评测**：
  - 潜空间：MSE / L1 / cosine / latent-PSNR(10log10(1/MSE))。
  - 像素：用冻结 SD-VAE 把 `recon` 与 `orig` **都解码**后算 PSNR（`vae.decode((z*cstd+cmean)/sf)`，与 `sample_v3:219` 一致）；此口径消除解码约定、只量 tokenizer 失真。**VAE 地板 = 27.72 dB（原 latent 自身解码 vs 原图），不在本对比内。**
- 说明：单 seed、val 750、非正式；只用于"这条路值不值得走"的方向判断，不作论文数字。

---

## 2. 结果表

| 变体 | 总 latent 维 | 参数量 | val MSE↓ | val L1↓ | cosine↑ | latent-PSNR↑ | 解码像素 PSNR↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Patch-AE 8×8×10** | **640** | 0.177M | **0.3007** | **0.4088** | **0.8212** | **5.219** | **17.28** |
| LatentFunc K32-f16 | 640 | 0.393M | 0.5255 | 0.5468 | 0.6564 | 2.794 | 13.72 |
| LatentFunc K64-f6 | 640 | 0.395M | 0.5368 | 0.5533 | 0.6470 | 2.702 | 13.69 |
| LatentFunc K64-f16 | 1280 | 0.398M | 0.5208 | 0.5445 | 0.6600 | 2.833 | 13.88 |
| LatentFunc fine_e (K32) | 640 | 0.681M | 0.5056 | 0.5351 | 0.6727 | 2.962 | 14.07 |
| **LatentFunc fine_x2 (K64，最佳)** | 1280 | 0.693M | **0.4811** | **0.5208** | **0.6923** | **3.178** | **14.43** |
| LatentFunc K128 (fine) | 2560 | 0.718M | 0.4970 | 0.5303 | 0.6799 | 3.037 | 14.10 |

（VAE 地板 27.72 dB 供参照；解码列是"recon vs orig 的 latent 都过同一 VAE"后的像素 PSNR。）

## 3. 三个关键读法

1. **等预算（640）下 patch 全面胜出**，且 func 参数量更大 → **不是容量不够，是表征/解码器的表达方式不行**。
2. **加预算/加基元救不回来**：1280→2560 维、K64→K128 后 MSE 反而停在 ~0.48–0.50；**K=128(2560) 比 K=64(1280) 还差**。说明瓶颈是"高斯基元的平滑低频本性"，多几个高斯只是把同一种平滑铺得更密。
3. **细网格/低σ/高频能小幅改善**（14.07→14.43 dB），但离 patch 的 17.28 dB 仍差 **~2.9–3.6 dB**，视觉上仍是色块。**结构高频信息在 tokenizer 阶段就被抹掉了，生成器再强也补不回。**

## 4. 视觉证据

![原图 | Patch-AE | 各 LatentFunc 变体](../runs/latent_func_gate/compare_all.png)

- 第 1 列：原图（VAE 地板）；第 2 列：**Patch-AE**——虽粗但**保住了人脸/帽子/兔子轮廓/场景布局**；第 3–8 列：全部 LatentFunc 变体——**彩色色块**，结构全部丢失。
- 单对比图（func vs patch）见 `runs/latent_func_gate/compare_orig_func_patch.png`。

## 5. 结论与"修正后的方向二建议"

**事实**：把 patchify 换成连续基元做**真实域生成表征 = NO-GO**（重建上限太低，直接决定生成天花板）。
**但不否证组合泛化**：项目早有"重建与组合反相关"（docs/84 E3：π roundtrip 0.08 却 G2 最高；docs/50 C2：Gaussian 24.26dB < patch AE 25.15dB）——本次只是**在真实 latent 上把这条再确认了一遍**。

所以方向二要保留价值，应改成下面三条之一（按推荐度）：

1. **【最推荐】保留保真 patch/VAE 表征，只把"动态 μ,σ"作为侧信息注入几何注意力。**
   即 token 仍是 `patch=2 → 256×16`（当前生成器口径，近无损），另加一个小头预测**每个 token 的 μ,σ**（或 patch 的连续坐标 + 可学尺度），喂给 `geometry_bias`。
   这样既拿到"几何归纳偏置作用在自适应 μ,σ 上"的收益，又**不牺牲重建**。这条其实已半成型：`set_gen.py` 的 `mu0 + 0.25·tanh(dmu)` + 可学 `log_sigma` + `SetGenBackbone.forward(mu,sigma)` 覆盖口就是雏形（docs/54 Step3 的原话路线）。
2. **Hybrid（基元做语义脚手架 + 残差/高频分支补结构）**：基元只负责"语义局部载体/可编辑"，高频细节由一条 patch/conv 残差支路补（类似 A3 hybrid，但在 latent 上）。能同时保"可编辑性"和"保真"，代价是结构更复杂。
3. **仅在受控/合成域用连续基元**做组合泛化研究（fidelity 不是硬约束，π 在那里已 G2 最高）。

**明确不建议**：再在"连续基元当唯一 tokenizer"上加大预算/加基元——数据已表明不解决问题（§3.2）。

---

## 6. 产物与复现

| 文件 | 说明 |
|---|---|
| `pi/models/latent_func.py` | LatentFuncTokenizer / PatchLatentAE（含 stem_div、σ 上下限、频带参数化）|
| `scripts/train_latent_func_gate.py` | 训练/重建门（`--kind func|patch`，多超参、`--tag`）|
| `scripts/eval_latent_func_decode.py` | 冻结 VAE 解码 + 像素 PSNR + 多列对比图 |
| `runs/latent_func_gate/{tag}/` | 各变体 model.pt / metrics.json / recon_val.npy |
| `runs/latent_func_gate/compare_all.png` | 七列对比图（orig + patch + 6 func 变体）|
| `runs/latent_func_gate/decode_metrics_all.json` | 各变体像素 PSNR |

复现：
```
& D:\Pi\.venv\Scripts\python.exe scripts\train_latent_func_gate.py --kind patch --steps 5000 --batch 64
& D:\Pi\.venv\Scripts\python.exe scripts\train_latent_func_gate.py --kind func  --steps 5000 --batch 64
& "D:\ComfyUI-aki-v1.4\ComfyUI-aki-v1.4\python\python.exe" scripts\eval_latent_func_decode.py ^
    --tags patch,func,func_k64_f6,func_k64_f16_x2,func_fine_e,func_fine_x2,func_k128_x4
```
