# 102 论文节：「机制与修复」——π 组合优势为何 64²-local，什么才真正可扩展

> 日期：2026-12-02　｜　性质：**论文 Section 草稿（英文正文）+ 中文说明**
> 整合 docs/99（诊断）+ docs/100（tiling 修复）+ docs/101（tiling×factor 负结果）+ 本轮新增 **A2-CB 单张 @256² G2=1.000**。
> 定位：可并入 docs/98 论文初稿，作为 §4.2 的展开（把"π 优势不迁移"从现象升级为"机制 + 修复 + 边界"）。

---

## Section: Mechanism and Repair — Why Function-Primitive Composition is Resolution-Local, and What Actually Scales

**Setup.** We ask why the function-primitive (π-T) tokenizer's compositional advantage is *64²-local*, and what representation/architecture actually scales.

### 1. Diagnosis: a resolution–fidelity cliff (smooth representation)
Encoding→decoding the mo2 test images (SceneJudge; no generator):

| tokenizer (640-d) | res | recon PSNR | HF-error/signal | roundtrip seen | roundtrip counter-shape |
|---|--:|--:|--:|--:|--:|
| π-T | 64² | **44.9** | 0.01 | 1.00 | 0.075 |
| π-T | 128² | **27.2** | 0.16 | 0.95 | 0.15 |
| π-T | 256² | **19.3** | 0.49 | 0.05 | 0.22 |
| T-Patch | 128² | 45.3 | 0.01 | 1.00 | 0.60 |
| T-VAE | 128² | 45.7 | 0.01 | 1.00 | 1.00 |
| **A2-CB (factorized)** | 128² | 36.9 | — | 1.00 | ~0.95 |

![fidelity cliff](../runs/pi_transfer_diag/fig_pi_transfer.png)

π-T is **near-lossless at 64² (44.9 dB)** but its reconstruction **collapses with resolution** (27.2 → 19.3 dB), with high-frequency error rising 0.01 → 0.49 — while conv patch/VAE latents stay at ~45 dB. **Increasing capacity does not fix it** (128², 6000 steps): 2× slots → 22.3 dB, more Fourier bands → 23.3 dB, an A1 strong-decoder variant → 20.7 dB (all ≤ the 27.2 baseline; at 256² a 2×-slot "capacity probe" was likewise 19.5 ≈ 19.5). The limit is the **smooth, low-pass Gaussian-attention decoding** of the function-primitive, not a token/band/decoder-width knob.

**Consequence for G2.** At 64² the representation is faithful enough that the generator renders the correct (incl. counter) shapes → G2 0.615 (and at *equal* 45 dB, π-T composes far better than patch 0.137 — a genuine structural edge *given* fidelity). At 128² the representation cannot render counter shapes → the generator snaps counter objects to canonical → G2 0.168 (< T-VAE 0.441, which stays at 45 dB).

### 2. Repair: "keep the 64² working scale" via tiling + transformer
Since π-T is only faithful at 64², **tile the image into 64² tiles, encode each with a 64² tokenizer, and let a transformer model across tiles** (token budget grows with area; each tile stays in the faithful regime). The per-tile tokenizer must be **retrained on 64² crops** (naive reuse of the full-scene tokenizer is OOD: 15.6 dB).

![tiled scale](../runs/pi_transfer_diag/fig_tiled_scale.png)

| method | 128² G2 | 256² G2 |
|---|--:|--:|
| π-T single-shot | 0.168 | tokenizer fails |
| **Tiled-π + Transformer** (2×2 / 4×4 tiles) | **0.607** | **0.675** |
| reference: π-T native 64² | 0.615 | — |

**Tiling restores the 64² composition level (~0.61–0.68) and scales to 256²**, where single-shot π-T cannot even reconstruct. So the "64²-local advantage" is **transplantable** — it was a property of the *representation's working scale*, not of the resolution per se.

### 3. Does tiling stack with factorization? No.
We also tiled a **factorized** tokenizer (A2-CB; occupancy×color). This **hurts**: A2-CB drops from 0.985 (single) to 0.34 (tiled) at 128² (G1 0.72), because A2-CB's `S·C+(1−S)·B` decode assumes a *known fixed background* and a *native scene*; 64² crops break both (per-tile recon 21.8 dB).

![tiling x factor](../runs/pi_transfer_diag/fig_tiling_x_factor.png)

### 4. What actually scales: the factorized tokenizer, natively
A2-CB is faithful at native resolution (256²: 36.0 dB vs π-T 19.3) and its generator composes without any tiling:

| 128² | 256² |
|--:|--:|
| **0.985** | **1.000** |

![full story](../runs/pi_transfer_diag/fig_full_resolution_story.png)

### 5. Synthesis
- **Tiling = a *fidelity* repair** (fixes high-frequency reconstruction of a smooth representation); it rescues plain π-T (0.168 → 0.607 → 0.675) but is **not** a compositional lever, and it **breaks** a factorized tokenizer that already assumes a native scene + fixed background.
- **Factorization = a *binding* lever** (explicit occupancy×color decoding) and, crucially, **it also fixes fidelity** at native resolution (a sharp occupancy field reconstructs 256² at 36 dB). Hence **A2-CB composes at both 128² (0.985) and 256² (1.000) with no tiling.**
- Therefore, on this task family, **"what makes composition scale" is explicit factorization, not the function-primitive form and not tiling**: the 64²-local "π advantage" is a low-resolution manifestation of a smooth representation that is faithful only when small; making it scale requires either keeping the working scale (tiling, ~0.6–0.68) or, better, **switching to a factorized representation (native, ~1.0)**.
- To make *tiling × factorization* genuinely additive one must **factorize the per-tile background** (predict/decompose B per tile) rather than reuse a global fixed B — an explicit engineering direction, not a naive stack.

**Scope.** Controlled synthetic systematicity (mo2, 64/128/256²), single training seed for the new arms; scene-judge accuracy metric; tiling assumes objects do not straddle tile boundaries (mo2 is block-friendly; general images need overlapped tiles).

---

## 中文小注（给作者）
- 这条把论文 §4.2"π 优势不迁移"补成**闭环的三段式**：① 现象/机制（分辨率-保真悬崖，且**加 slot/频带/强解码器都救不回**）→ ② 修复（**铺图+transformer 保 64² 工作尺度**，128² 0.607 / 256² 0.675）→ ③ 边界（**铺图×分解不叠加**，tiling 伤 A2-CB；真正的赢家是**原生 factorized A2-CB**，128² 0.985 / 256² 1.000）。
- 一句话可写进 Abstract：**"函数基元的组合优势只在 64² 保真；保持 64² 工作尺度（铺图+transformer）可把它平移到高分辨率（~0.6–0.68），但显式因子化对原生高分辨率更好（~1.0）——组合泛化的可扩展承重点仍是 'factorization'。"**
- 图：`docs/assets`/`runs/pi_transfer_diag/fig_{pi_transfer,tiled_scale,tiling_x_factor,full_resolution_story}.png`。
- 数据/脚本：`scripts/{diag_pi_transfer,make_crops,diag_tiled_recon,tiled_tok,train_gen_tiled,eval_tiled}.py`；`runs/pi_transfer_diag/*`。
