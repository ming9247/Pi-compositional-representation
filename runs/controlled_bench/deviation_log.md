# 受控合成图像基准 deviation log

> 对应预注册：`docs/63_受控合成图像基准_预注册_v1.md`
> 执行日期：2026-11-21

## D1：T-VAE `beta=1e-3` 在 128² 下 posterior collapse

- **现象**：`train_ae_generic.py --kind tvae --res 128 --steps 10000 --batch 16 --beta 1e-3` 训练日志中 KL 长时间为 0，final `VAL recon PSNR=17.26 dB`，latent 逐维 std≈0（仅一维 0.001），说明输出退化为均值。
- **判定**：该 tokenizer 未通过预注册的 `T-Patch / T-VAE val PSNR ≥30 dB` 门槛，不能用于 generator 训练。
- **修正**：T-VAE 的 KL 权重改为 `beta=1e-6`；1k-step smoke 给出 `VAL recon PSNR=33.61 dB`、latent std≈0.5–1.4，恢复健康。正式 128² T-VAE 用 `beta=1e-6`、batch 32。
- **性质**：训练稳定性修正，不改变主指标、判据、臂定义或比较口径；不因 G1/G2 结果调整。

## D2：tokenizer batch 按 8GB 显存预设

- 128²：π-T batch 16、patch batch 32、T-VAE batch 32；
- 256²：π-T batch 8、patch batch 16、T-VAE batch 16。
- 原因：RTX 4060 Laptop 8GB；batch 在正式训练前登记，不随结果调整。若仍 OOM，按预注册 §8 降一档重试一次并记录。

## D3：π tokenizer 在 128² 的 Fourier 频带修正

- **现象**：128² / 32 slots / `coord_bands=8,max_freq=8` 的 π tokenizer 重建 PSNR 22.81 dB，`SceneJudge` roundtrip G1 仅 0.35；视觉可见明显 ghosting。不是可接受的高分辨率 tokenizer。
- **修正**：高分辨率 π tokenizer 改用 `coord_bands=12,max_freq=16`（仅 decoder 的坐标 Fourier 频带，不改变 32×20 表征与 token 数）；6000-step 重训后 PSNR 27.23 dB、`SceneJudge` roundtrip G1=0.95，gate PASS。
- **性质**：高分辨率 decoder 容量适配；不改变主指标、判据、臂定义；正式 128²/256² π tokenizer 使用该配置。

## D4：128² `TRANSFER-FAIL` 后追加 256² 边界补测

- **128² 正式结果（5 seeds）**：π-T G2=0.168（0.130–0.200）、T-Patch=0.022（0.000–0.110）、T-VAE=0.441（0.295–0.635）；`TRANSFER-FAIL`。
- 预注册 §5.3 的停止规则原本为「128² FAIL → 不跑 256²」。由于用户明确要求覆盖 128²/256²，执行时追加 **256² 边界补测**，只回答「优势是否随分辨率继续下降」，不改变 128² 裁决、不用于重新判定。
- 256² 采用与 128² 相同的配置/5 seeds/同 G1/G2 判据；结果如实标注为 **exploratory boundary**。

## D5：256² π-T tokenizer representation fail

- **现象**：256² / 32 slots / `coord_bands=12,max_freq=16` 的 π tokenizer 重建 PSNR 19.48 dB，`SceneJudge` roundtrip G1=0.05；64 slots ×20 / `coord_bands=16,max_freq=32` 的 capacity probe 仍只有 19.49 dB / roundtrip G1=0.05。
- **判定**：按预注册 §8，π-T tokenizer `TOKENIZER-FAIL`，不训练 256² π-T generator；不做 256² G1/G2 生成比较。T-Patch/TVAE tokenizer PASS（PSNR 41.74/44.21 dB，roundtrip G1 1.00），但无 π 对照，不单独跑 generator。
- **性质**：这是当前 T-Func decoder/表征在 256² 的容量边界，不是对 π 架构整体的判决；后续若要做 256²，需要另立容量缩放/架构实验（更高 slot 数、更宽 decoder 或不同高分辨率 tokenizer）。



