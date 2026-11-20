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
