# C2 数据缓存校验与冻结 VAE 复验（vae_audit）

> 任务：`task-1`（C2 数据缓存 + 冻结 VAE 复验）｜依据：[docs/49](../docs/49_C2重建GoNoGo_预注册.md) §1/§6、[docs/45](../docs/45_数据集QwenImage15k.md)、[docs/31](../docs/31_真实图像首轮训练结果.md)
> 产物数据：`data_check.json`、`vae_audit_details.json`、`guofeng_recheck.json`

**结论先行：qwen15k VAE 预处理正常。** `images_256.npy` 缓存完整（15,000×256×256×3 uint8，约 2.95 GB），5 个随机抽样与 `manifest['paths'][i]` 重算图逐像素完全一致（max|diff| = 0）；`manifest.json` 的 `recon_psnr_mean = 27.71884 dB` 在冻结 VAE 上可精确复现（前 16 张均值差 **3.7×10⁻⁶ dB**）；val 前 64 张逐图 PSNR 均值 **27.7464 dB** / 中位数 **26.4724 dB**，与 27.72 dB 相差 **+0.028 dB**。旧 23.2 dB 是古风真实域 500 张的小样本值，用同一套代码/VAE 可精确复算回 23.1907 dB，差异来自**数据域**（及小样本），不是预处理 bug。

---

## 1. 数据缓存校验

生成命令（8 workers，全量 15k）：

```powershell
D:\Pi\.venv\Scripts\python.exe -u D:\Pi\scripts\_c2_prep_images.py --workers 8
# [prep] done 15000 in 1.3 min（约 194 img/s）
```

| 检查项 | 实测 | 判定 |
|---|---|---|
| 输出文件 | `runs/c2_go_no_go/images_256.npy` | — |
| 形状 | `(15000, 256, 256, 3)` | ✅ 符合预期 |
| dtype | `uint8` | ✅ |
| 文件大小 | `2,949,120,128` bytes = **2.7466 GiB ≈ 2.95 GB**（十进制） | ✅ 符合预期（15000×256×256×3 + 128 B 头） |
| manifest 行数 | 15,000 paths（与 npy 行长一致） | ✅ |
| 随机抽样逐像素校验 | 5/5 全部 `pixel_exact_equal=True`，**max\|diff\| = 0** | ✅ |
| `split_v2.json` 索引范围 | train/val/test 全部落在 `[0, 15000)` | ✅ |
| split 完整性 | train 12,000 / val 1,500 / test 1,500，三份互不重叠且并集恰为 0…14,999 | ✅ |

随机抽样的 5 个 index（`random.Random(0).sample(range(15000), 5)`，按 index 升序）及其与源图重算的差异：

| index | `manifest['paths'][i]` | max\|diff\| | 逐像素一致 |
|---:|---|---:|---|
| 6,311 | `D:\Pi\data\qwen_image\images\diffusion_db\006359.png` | **0** | ✅ |
| 6,890 | `D:\Pi\data\qwen_image\images\diffusion_db\006945.png` | **0** | ✅ |
| 12,418 | `D:\Pi\data\qwen_image\images\diffusion_db\012508.png` | **0** | ✅ |
| 13,835 | `D:\Pi\data\qwen_image\images\diffusion_db\013941.png` | **0** | ✅ |
| 14,585 | `D:\Pi\data\qwen_image\images\diffusion_db\014698.png` | **0** | ✅ |

> 重算口径与 `_c2_prep_images.py` 完全一致：PIL `convert('RGB')` → 中心裁方 → `Image.BICUBIC` resize 至 256 → `uint8`。文件名与 index 的偏移（如 index 6311 对应 006359.png）来自构建数据集时 117 张缺 caption 图被剔除，属正常。
>
> split 明细：train `[0, 14999]`（12,000）、val `[1, 14993]`（1,500）、test `[2, 14989]`（1,500）；`all_unique_across_splits=true`、`covers_0_14999_exactly=true`。

**数据缓存判定：通过。** 行序与 manifest 一致、5 个随机 index 均逐字节一致、split 全部可用。

---

## 2. 冻结 VAE 复验

### 2.1 环境与预处理口径

| 项 | 值 |
|---|---|
| Python | ComfyUI python 3.10.11（torch 2.3.1+cu121，diffusers 0.29.1，CUDA 可用） |
| VAE | `D:\ComfyUI-aki-v1.4\ComfyUI-aki-v1.4\models\vae\vae-ft-mse-840000-ema-pruned.safetensors`（本地文件存在，`AutoencoderKL.from_single_file(config=configs/vae_sd15.json)` 正确加载） |
| 参数量 / scaling_factor | 83.65 M / `0.18215` |
| 输入 | 从 `images_256.npy` 读 256² uint8 → `/255` → `[0,1]` → `×2−1` → `[-1,1]`（与 `prep_qwen_dataset.py`/`load_image_tensor` 完全一致） |
| 编解码 | `z = vae.encode(x).latent_dist.mode() * sf` → `rec = vae.decode(z / sf).sample.clamp(-1,1)` |
| PSNR | `pred, target ∈ [0,1]`，逐图 `10·log10(1/MSE)`（等价于旧脚本在 [-1,1] 上的 `10·log10(4/MSE)`） |

### 2.2 结果：val 前 64 张

取 `split_v2.json` 的 `val[:64]`（index 从 1、7、8 … 到 698），逐图 PSNR 统计：

| 指标 | 值 |
|---|---:|
| n | 64 |
| **逐图 PSNR 均值** | **27.7464 dB** |
| **逐图 PSNR 中位数** | **26.4724 dB** |
| 标准差 | 3.8230 dB |
| min / max | 21.687 / 37.159 dB |
| p5 / p95 | 23.197 / 34.465 dB |
| pooled MSE-PSNR | 26.4288 dB（被高 MSE 图拉低，属正常右偏分布） |

### 2.3 与 `manifest.json` 的对照

| 量 | 值 | 与 manifest 27.71884 dB 的差 |
|---|---:|---:|
| val 前 64 张均值 | 27.74637 dB | **+0.0275 dB** |
| 前 16 张均值（复现口径，见下） | 27.71884 dB | **+3.7×10⁻⁶ dB** |
| 前 8 张均值（字面口径） | 28.05447 dB | +0.3356 dB |

> **口径说明（重要）**：docs/45 写“前 8 组重建 PSNR 27.72 dB”，但 `prep_qwen_dataset.py::encode_all` 中 `psnr += [10*log10(4/mse).mean()]` 只在第一个 batch（batch=16）执行一次——它算的是**前 16 张的 batch 均值**，而 montage 只取前 8 张。因此：前 16 张复算 27.71884 dB 与 manifest 的 27.71884 dB 相差 3.7×10⁻⁶ dB，**精确复现**；若严格按“前 8 张”算是 28.05 dB（小样本偏差）。这是文档标签与代码的小出入，不是数据问题。

**VAE 复验判定：27.72 dB 可信，val64 与 manifest 差 +0.03 dB。**

---

## 3. 旧 23.2 dB 的溯源与差异解释

### 3.1 旧值来源与复算

- **docs/31 §1**：`冻结 VAE：vae-ft-mse-840000 … 256² 图重建 PSNR ≈ 23.2 dB`，数据为 `D:\图片\古风` 的 **500 张**（1024² → 256² 居中裁方）。
- 旧 manifest `runs/real/guofeng/manifest.json`：`n=500`、`size=256`、`seed=0`、`scaling_factor=0.18215`、`latent_shape=[4,32,32]`、`recon_psnr_mean=23.190723419189453`。
- 本次溯源复算（`guofeng_recheck.json`）：按旧 manifest 的 500 条路径按 basename 对回当前 `D:\图片\古风`（500/500 找到；旧路径以 mojibake 存盘，靠文件名匹配），用**与 qwen15k 完全相同的 `load_image_tensor` + `vae_io.load_sd_vae` 代码**重算：
  - 前 16 张均值 **23.190722 dB**，与旧值 23.190723 dB 相差 **−1.3×10⁻⁶ dB**（精确复现）；
  - 全 500 张：mean **23.4135 dB** / median 23.5777 / std 1.8033 / min 19.214 / max 29.312 dB。

### 3.2 旧 23.2 vs 新 27.72 的差异分解

| 维度 | 旧：古风 500 张 | 新：qwen15k | 对 4.5 dB 差距的贡献 |
|---|---|---|---|
| **预处理不同** | 中心裁方 → bicubic resize 256 → uint8 → [0,1] → [-1,1]；同一 VAE 文件、`from_single_file` 键名转换、`sf=0.18215`、同一 PSNR 公式 | 完全相同（`_c2_prep_images.py` 与 `load_image_tensor` 同一实现） | **排除**：旧值可精确复算回 23.1907（差 1.3×10⁻⁶ dB），说明预处理/归一化/VAE 加载链路与当前一致，无 bug |
| **数据域不同** | 真实古风插画/人像：JPEG 纹理、压缩噪声、高频细节多，内容多样 | Qwen-Image **生成**图：干净、平滑、饱和、电影感，高频熵低，天然更“VAE-friendly” | **主因**：同一 VAE/同一口径下，古风全 500 张 23.41 dB vs qwen15k 27.72 dB，域差约 **4.3 dB** |
| **样本不同** | 500 张随机子集；前 16 张（首 batch）均值 23.19，全 500 张均值 23.41（差 0.22 dB）；古风内部 std 1.80 dB | 15,000 张；val64 逐图 std 3.82 dB（min 21.69 / max 37.16），单图波动大 | **次要**：旧集内小样本偏差仅 ~0.2 dB；qwen15k 分布本身更宽，但 8/16 张均值仍可差 ±1 dB 量级，不能解释 4.3 dB 的域差 |

补充说明：

1. **docs/43 §13.4 的“VAE 预处理/归一化有误”怀疑被排除**：用旧 manifest 的同一批古风图复算得 23.1907 dB（原值 23.1907 dB），说明旧值与当前 `vae_io` 的 `from_single_file + 本地 config`、`[0,1]→[-1,1]`、`mode()*sf`、`decode(z/sf)`、PSNR 公式完全同口径。23.2 dB 是真实值，不是加载错误（加载错误会像历史上那样掉到 ~7 dB）。
2. **数据域是主因**：qwen15k 是 Qwen-Image 生成数据（docs/45 §5 明确“模型生成、非真实照片”），图像更平滑、细节更少，SD1.5 VAE 的 4×32×32=4096 维 latent 对其压缩损失更小，PSNR 自然更高；古风真实插画纹理/噪声多，同样 4096 维下损失更大。4.3 dB 的域差与这一解释一致。
3. **样本量提醒**：旧 23.2 dB 实际是 500 张里首 batch 16 张的均值（docs/31 的“500 张”指数据集规模），全 500 张为 23.41 dB；小样本点估计不宜当作数据集级常量。
4. **不要混淆**：docs/05 表格里的 23.27 是 toy shapes tokenizer（K=16）的 PSNR，与 VAE 重建无关。

### 3.3 结论

**qwen15k VAE 预处理正常（不是异常）。** 依据：

1. `images_256.npy` 形状/大小/dtype 正确，5 个随机 index 与源图重算 **max|diff| = 0**；
2. `manifest.json` 的 27.71884 dB 用冻结 VAE 精确复现（前 16 张差 **3.7×10⁻⁶ dB**）；
3. val 前 64 张逐图均值 **27.7464 dB**、中位数 **26.4724 dB**，与 27.72 dB 差 **+0.028 dB**（远小于 0.1 dB）；
4. 旧 23.2 dB 可精确复算回 **23.1907 dB**，其与 27.72 dB 的差距来自**数据域（古风真实图 vs Qwen-Image 生成图，主因）+ 小样本（次因）**，不是预处理差异。

因此 docs/49 §1 采用 `recon_psnr_mean=27.72 dB` 作为 qwen15k 的冻结 VAE 参考上限是**有效**的；G1 的 30.0 dB 门槛比该参考高约 **2.28 dB**。

---

## 4. 本次产物 / 复现脚本

| 路径 | 内容 |
|---|---|
| `runs/c2_go_no_go/images_256.npy` | 15,000×256×256×3 uint8 图像缓存（2.95 GB） |
| `runs/c2_go_no_go/data_check.json` | 缓存形状/大小/5 抽样 max\|diff\|/split 校验结果 |
| `runs/c2_go_no_go/vae_audit_details.json` | val64 逐图 PSNR、first8/first16 复现、与 manifest 差值 |
| `runs/c2_go_no_go/guofeng_recheck.json` | 旧古风 500 张 23.19 dB 的溯源复算结果 |
| `runs/c2_go_no_go/_check_data.py` | 数据缓存校验脚本 |
| `runs/c2_go_no_go/_vae_audit.py` | VAE 复验脚本（ComfyUI python） |
| `runs/c2_go_no_go/_guofeng_recheck.py` | 旧值溯源复算脚本（ComfyUI python） |
