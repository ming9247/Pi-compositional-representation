# 冻结 SD1.5 VAE 参考重建：val[256:768] 512 张 + val[:256] 监控集

> task-2（NO-GO 分支“VAE 特征 + 集合生成器”数据侧准备）｜生成时间：2026-11-15T12:30:47
> 产物：`runs/setgen_prep/data/vae_ref_512.json`、`runs/setgen_prep/data/vae_ref_512.md`

**结论先行：PASS。** 用 `latents.npy` 直接 decode 冻结 SD1.5 VAE，
正式集 `split_v2["val"][256:768]`（512 张）逐图 PSNR 均值 **27.4470 dB**
（中位数 26.8724 dB，pooled 25.7393 dB）；
监控集 `val[:256]`（256 张）均值 **27.5933 dB**
（中位数 26.9136 dB，pooled 26.1264 dB）。
与 docs/50 的 **27.746 dB（val64，encode→decode 口径）**对照：同口径 val64 复算均值 **27.7465 dB**、差 **+0.0001 dB**，**精确复现**（说明 float16 存盘/解码链路无系统偏差）；
val512 正式集均值比该 val64 参考低 **0.2994 dB**，属 `val[256:768]` 与 `val[:64]` 的样本差异（512 张 std 4.17 dB，标准误约 0.184 dB），不是链路差异。
总耗时 **74.3 s**（VAE 阶段 71.3 s = 加载 3.2 s + decode/PSNR 68.1 s）。

---

## 1. 环境与口径

| 项 | 值 |
|---|---|
| Python / 设备 | ComfyUI python 3.10.11 / `cuda`（NVIDIA GeForce RTX 4060 Laptop GPU） |
| torch / diffusers | 2.3.1+cu121 / 0.29.1（ComfyUI python；`pi.models.vae_io.load_sd_vae`） |
| VAE | `D:\ComfyUI-aki-v1.4\ComfyUI-aki-v1.4\models\vae\vae-ft-mse-840000-ema-pruned.safetensors` |
| 参数量 / scaling_factor | 83.65 M / `0.18215` |
| 解码 | `z = latents[idx].float() / scaling_factor` → `vae.decode(z).sample.clamp(-1, 1)` |
| 目标 | `images_256.npy[idx].float()/255*2-1`（[-1,1]，与 encode 输入同口径） |
| PSNR | 逐图 `10·log10(4/MSE)`（等价 [0,1] 口径 `10·log10(1/MSE)`）；pooled 用 MSE 均值 |
| 批次 | requested=32，effective=16，OOM 回退=1 |

## 2. 结果

| 指标 | 正式集 val[256:768]（n=512） | 监控集 val[:256]（n=256） |
|---|---:|---:|
| 逐图 PSNR 均值 (dB) | 27.4470 | 27.5933 |
| 均值标准误 (dB) | 0.1841 | 0.2439 |
| 逐图 PSNR 中位数 (dB) | 26.8724 | 26.9136 |
| 标准差 (dB, ddof=1) | 4.1668 | 3.9022 |
| p5 / p95 (dB) | 21.4714 / 35.0338 | 22.2169 / 34.4380 |
| min / max (dB) | 15.6656 / 43.8494 | 19.6907 / 42.9903 |
| pooled MSE-PSNR (dB) | 25.7393 | 26.1264 |
| 平均 MSE ([-1,1] 口径) | 1.067e-02 | 9.759e-03 |
| 耗时 (s) | 47.1 | 21.0 |

> 分布右偏（均值 > 中位数、pooled < mean）：少数高 MSE 图拉低 pooled，与 `runs/c2_go_no_go/vae_audit.md` 的 val64 分布结论一致。

## 3. 与 docs/50 / manifest 的一致性

| 对照量 | 值 | 差 |
|---|---:|---:|
| docs/50 VAE 参考（val64，encode→decode） | 27.7464 dB | — |
| 本脚本 val64（存储 latent 直接 decode） | 27.7465 dB | **+0.0001 dB** |
| 本脚本 val512 均值 | 27.4470 dB | -0.2994 dB（vs docs/50） |
| manifest `recon_psnr_mean` | 27.71884 dB | -0.2719 dB（vs val512） |

**判定：PASS** — docs/50 的 27.746 dB 参考被同口径 val64 精确复现（差 **+0.0001 dB**，
`consistent_with_docs50 = True`）；latents 缓存与冻结 VAE encode→decode 链路一致，无系统偏差。
512 张正式集的冻结 VAE 参考为 **27.4470 ± 0.1841 dB**（mean±SE），
可用于集合生成器的 27.4 dB 级上限对照（docs/50 的 27.75 dB 是 val64 小样本值，正式集实测略低 0.3 dB，属样本差异）。

## 4. 验收检查

| 检查项 | 结果 | 实测 |
|---|---|---|
| 正式集 n == 512 | PASS | 512 |
| 监控集 n == 256 | PASS | 256 |
| 全部 PSNR 有限 | PASS | 768 |
| val512 mean 接近 docs/50 27.746 dB (|Δ|<=0.5 dB) | PASS | -0.29939997754991055 |
| val64 复算与 docs/50 27.746 dB 一致 (|Δ|<=0.3 dB) | PASS | 9.721517562866211e-05 |
| PSNR 范围合理 (10~60 dB) | PASS | [15.665605545043945, 43.84937286376953] |

## 5. 产物

| 路径 | 内容 |
|---|---|
| `runs/setgen_prep/data/vae_ref_512.json` | val512 / val256 逐图 PSNR、统计、val64 对照、环境与耗时 |
| `runs/setgen_prep/data/vae_ref_512.md` | 本报告 |
| `runs/setgen_prep/data/latent_audit.json` | latents/数据审计（同脚本 stage 1） |
| `scripts/audit_vae_fallback.py` | 本脚本（ComfyUI python 运行） |

复现命令：
```powershell
& "D:\ComfyUI-aki-v1.4\ComfyUI-aki-v1.4\python\python.exe" -u D:\Pi\scripts\audit_vae_fallback.py
```
