# 45 数据集 Qwen-Image 15k：换成开源模型配套数据集

> 日期：2026-11-13　｜　性质：**按用户要求扩数据集**（从古风 1529 张换到开源模型配套数据集）
> 上游：[docs/44](44_Phase0执行结果.md)（档 0 结论：1223 张唯一图下 10k 步已是最佳，瓶颈是数据量）
> 产物：`runs/real/qwen15k/`　｜　脚本：`scripts/prep_qwen_dataset.py`、`scripts/_ms_download.py`

---

## 0. 一句话结论

**从 Qwen-Image 官方配套的 `Qwen-Image-Self-Generated-Dataset`（Apache-2.0，160k 张 1024²、中英 caption）中拉取 `diffusion_db` 子集，构建了 `qwen15k`：15,000 张唯一图，train/val/test = 12,000/1,500/1,500，跨 split 哈希重叠 0，VAE 重建 PSNR 27.72 dB，CLIP-L 文本嵌入 15,000×77×768。** 这是给架构 A/B 用的 10k 级“中等数据”主实验集；因为图像由 Qwen-Image 生成，**结论只能用于架构对照/蒸馏式实验，不能直接宣称真实照片域泛化**。

---

## 1. 数据源与许可

| 项 | 值 |
|---|---|
| 数据集 | `DiffSynth-Studio/Qwen-Image-Self-Generated-Dataset` |
| 地址 | [ModelScope 数据集页](https://www.modelscope.cn/datasets/DiffSynth-Studio/Qwen-Image-Self-Generated-Dataset) |
| 许可 | **Apache License 2.0**（可商用） |
| 生成模型 | **Qwen-Image**（开源文生图模型） |
| 规模 | 160,000 张 **1024×1024** 图；三个子集：`diffusion_db` 99,216 / `en_text_anywordlaion` 26,963 / `zhtext_anywordlaion` 33,717 |
| 标注 | Qwen2.5-VL-72B-Instruct 生成中英短/长描述 + 实体/控制图标注 |
| 本实验取用 | `diffusion_db` 子集前 15,450 个候选（一个 21.475 GB 分片 `tars/diffusion_db.tar.part_aa`） |

> 为什么选它：它是**开源模型官方生态附带的数据集**，不是网上随便找的图包；1024²、caption 完整、Apache-2.0、下载可分片，适合在本机 4060 上构建 10k 级训练集。古风 1529 保留为“真实域小数据对照”，不混进 qwen15k。

---

## 2. 构建流程（可复现）

1. **下载**：`scripts/_ms_download.py` 多线程 Range 拉取 `image_captions.jsonl`（210 MB）与 `diffusion_db.tar.part_aa`（21.475 GB，16 连接，约 15 min，23 MB/s）。
2. **解包**：`scripts/prep_qwen_dataset.py` 按 tar 顺序抽取前 15,450 张；逐张 `md5(bytes)` 精确去重（0 重复）、格式/尺寸校验（全部 1024×1024 PNG，0 坏图、0 小图）。
3. **caption 对齐**：按 `image_path` 连接 `image_captions.jsonl`，取 `english_short_description`；15,450 张里 117 张缺 caption（0.76%），保留 15,333 张后**截到 15,000**。
4. **split（prompt-disjoint）**：按 `caption` 完全相同分组（同一 prompt 的不同生成图整组进同一 split），`random.Random(0)` 打乱组后按容量 8:1:1 → **12,000 / 1,500 / 1,500**；跨 split caption 重叠 **0/0/0**。`split_v2.json` 只存索引，latents/caps/text_emb 三者按行对齐。
5. **latent**：冻结 SD1.5 VAE（`vae-ft-mse-840000-ema-pruned`），1024² → 256² 中心缩放 → `(4,32,32)` float16；`scaling_factor=0.18215`；前 8 组重建 PSNR **27.72 dB**（见 `_recon.png`）。
6. **文本嵌入**：冻结 CLIP ViT-L/14，`padding=max_length, truncation=77` → `(15000,77,768)` float16；同时缓存空串 null 条件供 CFG 使用。

---

## 3. 数据统计

| 指标 | 数值 |
|---|---|
| 最终唯一图 | **15,000** |
| train / val / test | **12,000 / 1,500 / 1,500**（seed 0，按 caption 分组、prompt-disjoint） |
| 源图分辨率 | 1024×1024 |
| 训练分辨率 | 256×256（latent 4×32×32） |
| 精确重复 | **0**（MD5 原始字节） |
| 跨 split 哈希重叠 | **0 / 0 / 0**（train-val / train-test / val-test） |
| 跨 split caption 重叠 | **0 / 0 / 0**（prompt-disjoint） |
| latent 哈希唯一数 | **15,000 / 15,000** |
| caption 覆盖率 | 15,333 / 15,450 = **99.24%**（117 张缺失被丢弃） |
| caption 词数 | mean **11.31** / median 11 / min 3 / max 28 |
| 唯一 caption | 14,891 / 15,000；88 组重复（109 条多余），多为同 prompt 生成多图，**不构成泄漏** |
| latent 通道均值 | `[0.1150, -0.5716, 0.2573, 0.2852]` |
| latent 通道标准差 | `[0.9036, 1.0807, 0.8282, 0.7041]` |
| VAE 重建 PSNR | **27.72 dB**（前 8 张均值） |
| val→train 最近邻 latent RMS | 中位数 **0.897**（新 split 的 200 张 val 抽样；真实古风参考约 0.907，属正常“不像训练图”区间） |

![qwen15k 前 16 张样例](assets/45_qwen15k_sample.png)

![qwen15k 随机 32 张审计网格](assets/45_qwen15k_audit.png)

![VAE 重建（左原图 / 右重建）](assets/45_qwen15k_recon.png)

---

## 4. 与旧数据的对比

| 项 | guofeng1529 | qwen15k |
|---|---|---|
| 唯一图 | 1,529 | **15,000（9.8×）** |
| train / val / test | 1,223 / 153 / 153 | **12,000 / 1,500 / 1,500** |
| 来源 | 本机古风图（含重复，已去重） | Qwen-Image 生成（diffusion_db prompts） |
| 域 | 中国古风插画/人像 | 通用（人物、动物、场景、海报、3D、科幻…） |
| caption | CLIP 生成英文短句 | Qwen2.5-VL 中英短/长描述（本实验用英文短） |
| 用途 | 真实域小数据对照 | **10k 级架构 A/B 主实验** |

> **不要混着比**：qwen15k 是合成分布，guofeng1529 是真实古风分布；跨数据集 loss 不可直接比较。

---

## 5. 诚实边界（必须写进任何结论）

1. **这是模型生成数据，不是真实照片**。Qwen-Image 生成 → 再训练小模型，本质上带“蒸馏”成分；在 qwen15k 上赢/输只能说明架构在**该合成分布**上的拟合/泛化，不能直接外推“真实照片上更好”。
2. **域偏移**：Qwen-Image 的风格偏“干净、饱和、电影感”，与古风/真实照片差异大；不能拿 qwen15k 的 CMMD 与 guofeng1529 的数值直接比。
3. **caption 是机器标注**，没有人工校验；短句平均 11 词，适合 CLIP-77，但细节/属性覆盖有限。
4. **未做 NSFW/肖像过滤**：源数据含少量奇幻/暴力/名人内容（扫描到 `blood` 59、`gun` 46、`demon` 74 条 caption）；仅作内部研究，不对外发布图片。
5. **只取了 diffusion_db 前 15k**（该子集共 99,216 张），不是完整 160k；后续要扩到 30k/50k 可继续拉 `part_ab`。
6. **256×256 训练分辨率**低于源图 1024²；VAE PSNR 27.72 dB 说明信息有损，这是本机算力下的取舍。

---

## 6. 直接使用

```powershell
$py = "D:\Pi\.venv\Scripts\python.exe"
cd D:\Pi
# 已跑通的 2k 步数据探针（7.37 it/s；val 1.9637@1k → 1.9148@2k，仍在下降；train loss 1.12）
& $py -u scripts\train_v2_fast.py --arm pi_v2a --v2_op_mode bounded `
  --data runs\real\qwen15k\latents.npy `
  --split_json runs\real\qwen15k\split_v2.json `
  --text_npz runs\real\qwen15k\text_emb.npz `
  --out runs\_qwen15k_probe\pi_op_2k `
  --steps 2000 --batch 32 --lr 1e-4 --depth 12 --heads 8 --width 560 `
  --text_dropout 0.1 --val_every 1000 --val_batch 32 --save_best --seed 0
```

> 探针结论：qwen15k 的 latents/caption/CLIP npz 三者对齐正常；2k 步 val 已从 1.96 降到 1.91（**绝对值不能与古风集比**，只证明通路和学习趋势正常）。

> `train_v2_fast.py` 已改为**文本嵌入常驻 CPU、每步只取 batch 切片上 GPU**：qwen15k 的 `text_emb.npz` 有 1.8 GB，整体搬显存会挤爆 8GB；当前写法在 4060 上已验证不 OOM。

### 产物清单

| 文件 | 说明 |
|---|---|
| `runs/real/qwen15k/latents.npy` | (15000,4,32,32) float16，117 MB |
| `runs/real/qwen15k/caps_v2.json` | 15,000 条英文短 caption（训练用） |
| `runs/real/qwen15k/caps_full.json` | 中英短/长四字段（换 caption 用） |
| `runs/real/qwen15k/text_emb.npz` | emb/pooled/mask + null_*，1.7 GB |
| `runs/real/qwen15k/manifest.json` | 路径、均值方差、VAE 参数、来源 |
| `runs/real/qwen15k/split_v2.json` | 12k/1.5k/1.5k 索引 |
| `runs/real/qwen15k/dedup_report.json` | 去重/覆盖/泄漏审计 |
| `runs/real/qwen15k/eval_caps_v2.json` | 32 条 val 固定提示词 |
| `runs/real/qwen15k/{sample_grid,audit_grid,_recon}.png` | 可视化 |

### 复现命令

```powershell
# 1) 下载（已下过会跳过/续传）
& D:\Pi\.venv\Scripts\python.exe -u scripts\_ms_download.py `
  --url "https://www.modelscope.cn/datasets/DiffSynth-Studio/Qwen-Image-Self-Generated-Dataset/resolve/master/tars/diffusion_db.tar.part_aa" `
  --out "D:\Pi\data\qwen_image\tars\diffusion_db.tar.part_aa" --connections 16 --chunk-mb 8

# 2) 构建（ComfyUI python 有 diffusers）
& D:\ComfyUI-aki-v1.4\ComfyUI-aki-v1.4\python\python.exe -u scripts\prep_qwen_dataset.py `
  --n 15000 --batch 16
```

---

## 7. 下一步（按 docs/44 §6 的顺序）

1. **10k → 20k 早停扫描**：在 qwen15k 的 12,000 张 train 上，`pi_op`（bounded）vs `dit_ref` 各跑 10k 步；若 val 仍降再延到 20k，找最佳步数。
2. **2×2×2 全消融**（pos × op × geo）在 **qwen15k / 10k 步**上做，替换原来 1223 张图上的小数据消融。
3. **低频谱 Fourier（k≤3）或可学习 per-token pos** 作为 B1 第二次机会。
4. qwen15k 只用于架构筛选；**最终真实域结论仍需另找真实图留出集**（古风 1529 的 test 或新的公开真实数据）。

> **执行回填（2026-11-14）**：§7 的 1–2 已完成，并追加 20k 稳定子集复核，见 [docs/46](46_qwen15k_早停扫描与2x2x2消融.md)。要点：20k 内无早停点（π_op 1.1117 / DiT 1.0842，均低于 Gaussian 1.2366）；10k 2×2×2 中 bounded 算子唯一稳健增益，**Fourier 在 10k 为 +0.031、20k 为 −0.036（符号翻转）**，geo 中性；20k 最佳 `fourier+bounded` 1.0762。
