# 89 现状 π 架构流程图（训练侧 / 生成侧）与两条新表征方向 + 训练/采样提速建议评估

> 日期：2026-12-01　｜　性质：**现状梳理 + 方向体检（不改代码、不授权训练）**
> 依据：代码逐文件核对（`pi/models/*`、`scripts/train_v2_fast.py`、`scripts/sample_v3.py`、`scripts/train_tokenizer_factorized.py`、`scripts/train_gen_ae.py`）+ 既有结论（docs/46、50、54、75、84、86）
> 目的：① 给出与代码严格对齐的"训练侧 / 生成侧"流程图；② 对"方向一 YCbCr 解耦""方向二 VAE 潜空间连续基元""训练侧 5 条提速""采样器 3 条重构"逐条做可行性、落点、风险、定位的体检。

---

## 0. 一句话结论

- **现状主干是"冻结 SD-VAE + 冻结 CLIP + latent patch 化 + π 速度场 + Euler/CFG + 冻结 VAE 解码"**；π 相对 DiT 的三处承重设计（几何注意力 / 文本算子 / g_c）都在 `PiV2Backbone` 里，但 **geometry_bias 的 μ 是固定网格坐标（可学的只有 σ）**——这正是方向二想解决的点。
- **A2-CB 因子化 tokenizer 属于"合成域可选模块"，并不在真实域生成主链路上**；`ae_registry` 也不是 `train_v2_fast`/`sample_v3` 的入口。所以"复用 latents.npy + 只注册 ae_kind"这句话，对真实域链路**并不成立**（详见 §3.3）。
- **方向二（Latent-Func）比方向一（YCbCr）更贴合现有资产、更值得做 PoC**；方向一的"用 Y 替 mask"会**重新引入颜色泄漏**（恰好破坏 E13 让 A2-CB 从 0.155→0.970 的 color-blind 性质），且 `I=S·C+(1−S)·B` 的固定背景合成本就不适用于真实照片。
- **训练侧 5 条里：#2 的"入口算一次复用"已经实现、#5 的"随机坐标采样"已经在 tokenizer 训练里实现**；#1/#3/#4 大多**只在基元/集合路线才成立**，当前 patch-token 路线不适用。**采样侧 3 条同理，多为基元路线专属，且少步蒸馏被"无可用 256² teacher"卡住（docs/75 §D4）**。

---

## 1. 现状全景：三个"入口"，别混用

项目实际有三条不同的训练/采样入口，本流程图必须区分——否则"复用哪条链路"会答错：

| 入口 | 用途域 | 表征来源 | 生成骨干 | AE 来源 | 典型脚本 |
|---|---|---|---|---|---|
| **A. 真实域 latent 主链路** | qwen 真实/合成图 256² | 预计算 `latents.npy` + `patchify` | `PiV2Backbone` / DiT / MMDiT | 冻结 SD-VAE（离线预计算） | `train_v2_fast.py`、`sample_v3.py` |
| **B. 受控域任意 AE 生成** | mo2 64²/128² 组合任务 | AE `encode(img)→tokens` | `MMDiTMicro` / `PiBackbone` | `ae_registry.load_ae`（patch/tvae/a2cb…） | `train_gen_ae.py`、`train_gen_pi.py`、`train_gen_improved.py` |
| **C. 因子化 tokenizer 训练** | mo2 合成、有固定背景 | 图像→(μ,σ,h)/(S,C) | 无（只训 AE） | 直接构建 `PiFactorizedTokenizer(CB)` | `train_tokenizer_factorized.py` |

> 用户口中的"PiV2Backbone / geometry_bias / OperatorHead / g_c / FuncDecoder / Shape Encoder / Color Encoder / A2-CB / latents.npy / train_v2_fast / sample_v3 / ae_registry"**分散在 A、B、C 三个入口**，方向落地时一定要先确认改的是哪一条。

---

## 2. 流程图（严格对齐代码）

### 2.1 训练侧（入口 A：`scripts/train_v2_fast.py`）

```mermaid
flowchart TD
  subgraph OFF["离线准备（一次性）"]
    X["真实图 x (3,256,256)"] -->|"冻结 SD-VAE encode /0.18215, 通道标准化"| LAT["latents.npy (N,4,32,32)"]
    CAP["caption"] -->|"冻结 CLIP ViT-L/14"| TXT["text_emb.npz: emb(N,77,768) / pooled / mask / null_*"]
  end
  LAT -->|"每 step 取 batch"| Z1["z1 = patchify(latents)  patch=2 → (B,256,16)"]
  TXT -->|"取 idx + text_dropout(整batch/逐样本→null)"| TXTIN["text_emb (B,77,768), mask"]
  NOISE["z0 ~ N(0,I)"] --> ZT
  T["t ~ sigmoid(N(0,1)) = logit-normal, clamp"] --> ZT["zt = (1-t)z0 + t z1"]
  Z1 --> ZT
  ZT --> BB
  TXTIN --> BB
  subgraph BB["PiV2Backbone.forward（arms_v2.py:564）"]
    H["h = in_proj(zt) [+ FourierPos 可选]"]
    C["c = t_embed(t)"]
    G["bias = geometry_bias()  ← 固定网格 μ + 可学习 σ（每次前向算 1 次，全 block 复用）"]
    CTX["ctx = text_proj(text_emb)  文本 cross-attn 的 K/V"]
    OP["film,U,V = OperatorHead(masked_mean(text))  每层 FiLM + 共享低秩 A(c)=UVᵀ"]
    BLK["×L: adaLN → self-attn(+geo bias) → cross-attn(text) → operator(FiLM+lowrank) → MLP"]
    V["v = out(modulate(norm_out(h)))  (B,256,16)"]
    GC["g = ConceptHead(h)（可选）"]
    H-->BLK; C-->BLK; G-->BLK; CTX-->BLK; OP-->BLK; BLK-->V; BLK-->GC
  end
  V --> LOSS
  subgraph LOSS["损失"]
    FL["flow_loss(v, target)   target = z1-z0(--pred v) 或 z1(--pred x)"]
    AUX["+ w_con·SigLIP(pool(h), text_pool)  + w_gc·BCE(g_c, attrs)   (--aux，默认关)"]
    RPA["+ repa·(1-cos(proj(pool(h)), DINOv2)）   (--repa>0)"]
  end
  LOSS --> OPT["AdamW(fused)+CosineLR+EMA(0.999,每ema_every)+grad_clip1.0+bf16 (+grad_accum/checkpoint)"]
  OPT --> OUT["产物: model.pt / ckpt.pt / loss.csv / val_loss.csv(每 val_every 用 val split 固定噪声算 val-flow)"]
```

**关键代码位**
- 取数/patchify：`train_v2_fast.py:331`（`patchify((Ld-cmean)/cstd, patch)`）
- 文本源：`train_v2_fast.py:39-93`（`--text_npz` 预计算 CLIP 或在线编码）
- 采样 t/z_t/target：`train_v2_fast.py:555-561`
- 骨干前向：`arms_v2.py:564-595`
- geometry_bias：`arms_v2.py:550-562`（**`mu = self.coords`，固定网格**；`log_sigma` 可学）
- 文本算子：`arms_v2.py:280-302`（每层 FiLM + 共享 U,V）
- 损失：`pi/train/losses_v2.py:16`（`flow_loss`）、`train_v2_fast.py:582-614`

### 2.2 生成/采样侧（入口 A：`scripts/sample_v3.py` + `pi/models/vae_io.py`）

```mermaid
flowchart TD
  CAP["caption"] -->|"FrozenCLIPText 或 caps_npz 的 null_emb"| EMB["emb(B,77,768), mask"]
  N["z_T ~ N(0,I)  (B,256,16), seed 控制"] --> LOOP
  subgraph LOOP["Euler ODE：for i in 0..steps-1, t=i/steps (0→1)"]
    direction TB
    CFG{"cfg > 1 ?"}
    CFG -->|"是"| CAT["cond/uncond 拼同 batch 前向，o = o_uncond + w(o_cond-o_uncond)"]
    CFG -->|"否"| PURE["o = PiV2Backbone(z,t,txt[,text_mask])"]
    CAT --> PRED
    PURE --> PRED["v = o(pred v) 或 v=(o-z)/(1-t)(pred x)"]
    PRED --> STEP["z = z + v/steps"]
  end
  STEP --> Z0["z0_tokens (B,256,16)"]
  Z0 --> UNP["unpatchify(patch=2) → ẑ (B,4,32,32)"]
  UNP --> DEN["反标准化 (ẑ*cstd+cmean)/sf"]
  DEN --> DEC["冻结 SD-VAE decode → [-1,1]→[0,1] → PNG"]
```

**关键代码位**：`sample_v3.py:85-131`（`gen()` 主循环）、`:129-131`（`unpatchify`）、`:219`（`vae.decode(((lat*cstd+cmean)/sf))`）、`vae_io.py:34`。

> ⚠️ 采样循环里**没有"μ/σ/h 分通道积分"、没有基元剪枝**——因为当前 token 是 patch 网格 token，`v` 是整块 (256×16) 的速度场，没有显式的几何/外观子空间。§5 的"分阶段采样/基元剪枝"只对方向二的基元路线成立。

### 2.3 因子化 tokenizer 侧（入口 C：`train_tokenizer_factorized.py`，合成域可选）

```
图像 x(3,H,W)
 ├─[A2-CB shape 分支] build_shape_input(x,"mask",bg) = 前景mask(+edge)，color-blind
 │                     └─> FuncEncoder(shape) ─> μ, σ, h_s, gate
 └─[A2-CB color 分支]  x(RGB) ─> FuncEncoder(color,窄) ─> h_c（自身 μσ/gate 丢弃）
 token = [μ2 | σ2 | h_s8 | h_c8]  = 32×20 = 640
        └─> PiFactorDecoder(Fourier 坐标 + 马氏局部性 attention)
              occupancy S ← h_s ; per-slot color C ← h_c
              I = S·C + (1−S)·B(固定背景)
 训练 loss = BCE(S, mask) + Dice(S, mask) + color L1(仅前景) + 全图 L1 + gradient
```

- 关键代码位：`factorized_tokenizer.py:647-799`（A2-CB）、`:94-119`（`build_shape_input`，**`raw`=亮度 luminance**）、`:77-84`（`foreground_mask` 依赖固定 bg）、`multiobject.py:89-97`（bg 固定）。
- `FuncEncoder` 竞争式双 softmax：`func_tokenizer.py:174-198`（`a_space`→`a_comp` 两步 softmax）。
- `FuncDecoder` 马氏局部性：`func_tokenizer.py:217-238`（`maha = Σ((x-μ)/σ)²`）。
- 随机坐标采样已存在：`func_tokenizer.py:317-339 sample_patch_coords` + `:302 gradient_loss`；A1 `StrongFuncDecoder` 支持 `Q≠H·W`（`factorized_tokenizer.py:193-217`）。

---

## 3. 方向一：亮度-色度解耦（YCbCr 无监督版 A2-CB）评估

### 3.1 它想解决的卡点（成立）
真实域**没有现成分割 mask**，而 A2-CB 的 shape 分支当前吃 `build_shape_input(x,"mask",bg)=|x−bg| 前景 mask`（`factorized_tokenizer.py:725-729`），依赖**已知固定背景**（`multiobject.py:75` `MO_BG`）。真实照片背景千变万化 → `foreground_mask` 失效 → A2-CB 在真实域确实"无法启用"。**这个诊断是对的。**

### 3.2 方案本身的三个硬伤（必须在做之前想清楚）
1. **"用 Y 替 mask"会重新引入颜色泄漏，恰好破坏 A2-CB 的立身之本。**
   - A2-CB 之所以 heldout 0.155→0.970（docs/70 / E13），核心是 shape 分支**只吃 mask+edge、完全看不到 RGB**（color-blind），所以 hue 变化不会把形状推回 canonical（hue probe 0.745→0.075）。
   - 亮度 `Y=0.299R+0.587G+0.114B` **依赖 RGB**——不同颜色的物体 Y 不同。用 Y 当形状输入，等于把"颜色→亮度"这条泄漏路径重新接回 shape encoder。对"真不同色、同形状"的反事实组合，很可能重现 0.155 的失败。
   - 代码里其实已有 `build_shape_input(...,"raw")` = luminance（`factorized_tokenizer.py:104-106`），所以**"Y 替 mask"技术上只是换个 mode**；但**科学上是把已修好的 color-blind 又改回去**，需要专门的"Y vs mask+edge vs edge-only"消融去量化损失。
2. **`I = S·C + (1−S)·B` 的合成假设在真实照片上失效。**
   - 该式用**单一固定背景 B**（一张中性灰渐变）合成；真实照片有复杂背景/纹理/光照，单张 S + per-slot C 无法重建背景。**即便 Y 形状编码完美，像素级重建 L1+LPIPS 也会被背景不匹配拖垮**（这正是 docs/75 §5 D1 把 A2-CB 限定为"合成域可选、真实域默认不用"的原因）。
   - 要上真实域，**必须再加一条背景/上下文分支**（如残差背景场、或低频背景 token），这已不是"A2-CB 换个输入"而是"重做合成式"。
3. **"非对称频率编码（亮度高频 / 色度低频）"需要拆分支。**
   - 当前 `PiFactorDecoder` 只有**一份** `FourierCoords`（`factorized_tokenizer.py:306`）供所有 query 用。要做"亮度保留高频、色度走低频"，得把 Y / CbCr 拆成两条 decoder 分支或两套频带，属**新增结构**，不是配置项。

### 3.3 结论与定位
- **真实域直接落地 = 中高成本 + 高风险**（背景合成要重做、Y 会毁 color-blind），比用户标注的"中等"要重。
- **建议定位：留在 Outlook，但先做"低成本的 color-blind 损失量化"**——在受控域把 shape 输入在 {mask+edge, edge-only, Y, norm-Y} 间做消融，量出"用 Y 到底丢多少 color-blind 收益"。若 Y 掉点严重，则方向一在真实域应改走"**结构信号用梯度/边缘/深度/分割**，而不是原始亮度"。
- **更聪明的折中**：把"亮度-色度解耦"放到**潜空间**做（即并入方向二）——在 4×32×32 latent 上分解出"结构通道 / 外观通道"，天然避开像素背景合成问题。这也是下面方向二更有价值的原因之一。

---

## 4. 方向二：VAE 潜空间连续函数基元（Latent-FuncTokenizer）评估

### 4.1 它想解决的卡点（成立且更关键）
- 当前 `PiV2Backbone.geometry_bias()` 的 `μ = self.coords`（**固定 16×16 网格中心**，patch=2），只有 `log_sigma` 可学（`arms_v2.py:536,550-562`）。也就是说 **π 的"几何感知"套在刚性网格上，几何归纳偏置没真正吃到"随物体自适应分布的 μ,σ"**。
- 方向二把 `32×32` latent 当 `[-1,1]²` 连续坐标场，用 `LatentFuncEncoder`（沿用竞争式双 softmax）抽出 **K 个动态基元 (μ,σ,h)**，让 `geometry_bias` 作用在内容自适应 μ,σ 上——**这正好补上 §4.1 的空缺，且是项目既定路线（docs/54 Step3：VAE 特征 + 可学 (μ,σ) + 集合注意力；`set_gen.py` 已是雏形）**。

### 4.2 可直接复用的资产（真不少）
| 需求 | 现有实现 | 复用方式 |
|---|---|---|
| 竞争式双 softmax 抽基元 | `FuncEncoder`（`func_tokenizer.py:174-198`） | 改 `in_ch=4`、stem 下采样深度适配 32×32 → 4×4 特征图 |
| 马氏局部性坐标解码 | `FuncDecoder` / `PiFactorDecoder`（`func_tokenizer.py:217-238`） | 输出改 4 通道线性（非 sigmoid），查询网格 32×32 |
| 生成骨干吃动态 μ,σ | `SetGenBackbone.forward(mu, sigma)` **已支持 μ/σ 覆盖** + `FourierMuEmbed`（`set_gen.py:66-76,136-205`） | 直接把基元 μ,σ 喂进去；`PiV2Backbone` 则需改成从 tokens 取 μ,σ |
| 基元按 gate 排序截断 | `FuncTokenizer.encode_sorted`（`func_tokenizer.py:290-299`） | 支撑 Progressive K / 采样剪枝 |

### 4.3 但"只需注册 ae_kind 就复用主链路"并不成立（重要纠偏）
- `train_v2_fast.py` 与 `sample_v3.py` **完全不经过 `ae_registry`**：它们读 `latents.npy`、`patchify`/`unpatchify`（`train_v2_fast.py:32,331`；`sample_v3.py:129-131`）。
- `ae_registry`（`build_ae/load_ae`）只被 **入口 B/C** 用（`train_gen_ae.py:19,65`、`train_gen_pi.py:36`、`train_gen_improved.py:58`、`eval_*`）。且入口 B 是 **`MMDiTMicro`/`PiBackbone` + 图像域 AE**，不是"latent 域连续基元 + PiV2Backbone"。
- 所以方向二要在**真实域（入口 A）**跑通，实际工作量是：
  1. 新增 `LatentFuncEncoder`（latent→ K×(μ,σ,h)）与 `LatentFuncDecoder`（(μ,σ,h)→4×32×32 latent）；
  2. `PiV2Backbone` 改成**从 tokens 取 μ,σ 构造 geometry_bias**（或在基元路线直接用 `SetGenBackbone` 的 μ/σ 覆盖口）；
  3. `sample_v3` 把 `unpatchify` 换成 `LatentFuncDecoder → 反标准化 → VAE decode`；
  4. `train_v2_fast` 把 `patchify` 换成 `AE.encode(latent)`。
  这远多于"注册一个 kind"。**更省的路是走入口 B（`train_gen_ae`/`train_gen_pi`）先做合成域 PoC**，把 AE 接口实现成"图像→基元→潜→VAE 解码"的一体化 AE，就能直接复用 `ae_registry`。

### 4.4 三个必须设门的科学风险
1. **重建地板是总闸门。** docs/50 C2：低 token 预算下 Gaussian tokenizer 重建 24.26 dB **低于** patch AE 25.15 dB；docs/84 E3：**重建保真与组合泛化反相关**。若 `LatentFuncDecoder` 在 4×32×32 latent 上打不过 `patch=4` 的 patch-AE，整条桥的上限就被压住。→ **第一道门必须是"latent 域重建 ≥ patch-AE 基线（L1 + 解码 PSNR / cosine）"**，过不了就不往下走生成。
2. **动态 μ,σ 训练不稳。** docs/75 §4.3 明确：动态 μσ 需 **stop-grad + 先 smoke**。让 μ/σ 经生成损失/解码器回传容易塌缩或漂移；正解是**由 tokenizer 产出 μ,σ，生成阶段冻结**（tok 先训、后接生成）。
3. **"保真 vs 组合"的取舍要在真实域显式报。** π 的已有优势是**组合泛化**（mo2 G2 0.615），不是真实域保真（Scale-1 5 人盲评 π 37.5% 未过、DiT 53.8% 勉强过；π↔DiT latent 0.794 高度同源，人像最分化）。方向二可能**强化组合、牺牲一点保真**——这不必然是坏事，但必须用人评 + 记忆化距离双读数，不能只看 val-flow（docs/54/84：val-loss 与感知分叉）。

### 4.5 结论与定位
- **方向二是"最值得做"的一条**，与现有资产契合度最高，且**直接修掉"固定网格 μ,σ"这个真问题**。
- **最佳论文定位 = Proposed Bridge / PoC**：用"基元重构门 → 冻结 tokenizer → 基元上训 SetGen/PiV2 → 真实域 smoke + 人评"四步走；即便最终只证明了"组合↑、保真≈"，也是一个干净的机制性 PoC。**不建议**一上来在真实域做端到端大训练。

---

## 5. 训练侧 5 条提速建议逐条体检

| # | 建议 | 现状核对（代码/文档） | 判定 |
|---|---|---|---|
| 1 | **Progressive K**（前 60% 步只取前 K/2 基元，Attention 1/4） | 当前 patch-token 路线**没有"按权重截断基元"**；`g_c`/`gate` 存在于 tokenizer 侧（`func_tokenizer.py:290-299`），未接入 `PiV2Backbone`。O(N²) 减半→1/4 的算术对，但**只对基元/集合路线成立**；且"前 K/2 是核心"取决于 gate 排序，未验证；先少后全有分布漂移。 | **条件成立（依赖方向二）**；patch 路线不适用 |
| 2 | **共享/门控 geometry_bias**（入口算一次复用；t 小关掉） | "每次前向只算一次供所有 block 复用"**已经实现**：`PiV2Backbone.forward:569` 算一次 `bias`，循环里传同一 `bias`（`arms_v2.py:579-585`）。**这半条是 no-op。** "t 小门控"是小改动，但 geometry_bias 本身**不含 t**（μ 是固定坐标，不是噪声量，"高噪声 μ_t 无意义"的措辞不精确）；且 docs/54 实测几何偏置 12 层连乘退化为最近邻、docs/46 模块效应随预算翻转 → 收益存疑。 | **半条已做；增益需 A/B，勿预设** |
| 3 | **OperatorHead/辅助损失减负**（低秩只在首/中/尾；PCGrad 隔 N 步） | `OperatorHead` 每层都上 FiLM+lowrank（`arms_v2.py:280-302`），"只留关键层"是小改；但会动"文本=算子"承重块，docs/54 说 bounded 算子是**唯一跨预算稳健**模块，砍它需消融。PCGrad 每次全 per-loss backward 确实贵（`losses_v2.py:55-82`），但**真实域默认 `--aux ""`、不开 PCGrad**，当前成本≈0 → 只在启用 aux 时才有意义。 | **低优先；aux 关闭时无收益** |
| 4 | **Minibatch OT**（插值前用低维 μ 做 Hungarian/Sinkhorn 配对） | 标准 minibatch-OT 对 flow matching **是正当且能拉直轨迹**（配对 z0↔z1 降低交叉，少步更友好）。但"**仅用 μ 配对 z0,z1**"概念上不通：z0 是无结构噪声、没有 μ；OT 成本通常用整 token / pooled 特征。且"基元无序导致轨迹交叉"**只在集合/基元路线成立**，patch token 是按网格有序的（无置换问题）。 | **方向对，但"μ 成本"需重推；仅集合路线** |
| 5 | **t 分布 + 解码端随机坐标采样** | 随机坐标采样**已经在 tokenizer 训练里实现**（`sample_patch_coords` + `gradient_loss`，`func_tokenizer.py:302,317`；A1 支持 `Q≠H·W`）。而**真实域生成训练根本不跑 decoder**（纯 latent 空间 flow），"训练验证过 FuncDecoder 渲染"不适用于入口 A。t 分布当前已是 **logit-normal**（`t~sigmoid(N(0,1))`，`train_v2_fast.py:558`），"优化 t 分布"应先确认现状，最多做"shifted logit-normal 更偏 t→1"的小 A/B。 | **多半已实现/不适用；只剩 t 分布微调** |

**训练侧小结**：真正的增量只有 **#4（minibatch OT，且需重定义成本）** 和 **#2 的 t 门控**；#1/#3 是**基元路线的附带优化**；#2 的"共享"、#5 的"随机坐标"**已存在**。建议统一挂到方向二 PoC 后作为"配套消融"，不单独立项。

---

## 6. 采样器 3 条重构逐条体检

| # | 建议 | 现状核对 | 判定 |
|---|---|---|---|
| 1 | **Geometry-First 分阶段积分**（前半积 μ,σ；后半冻结 μ,σ+geo 缓存，只积 h） | 当前 `sample_v3` 是**均匀 Euler 全 token 积分**（`sample_v3.py:111-128`），token 无 μ/σ/h 分解。分阶段只在**基元路线**成立。且 flow matching 学的是**耦合联合速度**，"冻结 μ,σ 只积 h"是**启发式**，会破坏 ODE 正确性、可能伤保真——除非训练就按该分解组织。 | **仅基元路线；须实测，勿默认无损** |
| 2 | **非对称步长 + 自适应基元剪枝**（valid mask 剪冗余基元；只对活跃基元做 CFG） | `FuncDecoder` **已支持 `valid` 掩码**（`func_tokenizer.py:233-234`，置 −1e4）；坐标查询式解码可以忽略剪掉的基元。但 **patch token 不能剪**（剪 patch 破坏 `unpatchify` 空间对应）。CFG 2× 开销的节省是真的。 | **仅基元路线；patch 路线不可行** |
| 3 | **基于拉直轨迹的少步蒸馏（4–8 步）** | docs/75 已测：**128² 合成上 8 步 Euler 无损（G2 1.000）、4 步 −1.5pt**；但 **256² 无可用 teacher**（Q-B 生成地板 FAIL），docs/75 §D4 明确"暂不做蒸馏"。且"Pi 单步更重→蒸馏加速比更大"定性成立，但**在还没画出可用图时蒸馏=蒸垃圾**。 | **逻辑成立但被"可用 teacher"卡住；后置** |

**采样侧小结**：#1/#2 是**基元路线专属**，#3 被生成地板前置卡住。当前 patch-token 主链路上**三条都不能直接上**。建议全部**排在方向二 PoC 之后**，作为"基元路线专属加速包"一起验。

---

## 7. 落地优先级建议（结合项目自身证据）

项目既有证据（docs/54/59/84）反复指向：**当前绑定约束是"真实域生成可用性 + 数据/带宽"，不是再加架构模块**；且 **val-flow / R / KID 与"人眼可用"不一致**、**π↔DiT 高度同源 0.794、人像最分化**。据此：

1. **先做方向二的"重构门"PoC（0 训练风险、可本机）**：实现 `LatentFuncEncoder/Decoder`（K=64），**只验 latent 域重建 ≥ patch-AE 基线**。过门再谈生成；不过门就如实记为"连续基元在 4×32×32 上重建不如 patch"。
2. **过门后**：冻结 tokenizer → 基元上训 `SetGen/PiV2`（动态 μ,σ）→ 与 patch-token 同预算对照 → 真实域 smoke + 5 人人评 + 记忆化距离。**这同时是训练侧 #1/#4 与采样侧 #1/#2 的唯一合法试验场。**
3. **方向一降级为"受控域消融"**：先量化"Y 替 mask 丢多少 color-blind"，再决定是否值得为真实域重做背景合成式；**不建议**现在按"Y+双频"直接上真实域像素重建。
4. **少步蒸馏**：等 256² 出现可用 teacher 再做（现无）。
5. **论文衔接**：若暂不动两条新表征，可把"**Pi 异构基元流匹配的轨迹拉直（OT）+ 几何先定/外观后调的分阶段采样器**"作为方法论亮点——但**前提是这些机制先在基元路线上被实测有效**，否则会重蹈"模块随预算翻转/val-loss 假好"的覆辙（docs/46/84）。

---

## 8. 附：建议的最小验证清单（若采纳）

- [ ] `LatentFuncEncoder`：4×32×32 latent → K=64×(μ2+σ2+h)；竞争式双 softmax 保留。
- [ ] `LatentFuncDecoder`：K 基元 → 4×32×32 latent（马氏 attention，32×32 查询网格，线性输出）。
- [ ] 重建门：latent L1 + 解码 PSNR / cosine，对比 `patch=4` patch-AE 同参数量基线（go：不劣于基线）。
- [ ] 动态 μ,σ 接入：优先用 `SetGenBackbone(mu,sigma)` 覆盖口；`PiV2Backbone` 需改 tokens→μ,σ。
- [ ] 采样改线：`unpatchify` → `LatentFuncDecoder → 反标准化 → VAE.decode`。
- [ ] 对照：patch-token vs 基元-token，同 token 预算、同数据/步数/种子；报 val-flow + KID-CLIP + CLIP-score + 多样性 + 人评 + NN 记忆化距离（**不得只报 val-flow**）。
