# P1 形状/颜色因子化 tokenizer · deviation log

> 对应预注册：`docs/66_形状颜色因子化tokenizer_预注册_v1.md`
> 执行日期：2026-11-21
> 规则：任何与预注册不一致的实现/训练/评估选择都记录在这里；不删失败 run。

## D1：token-heldout 初版构造退化（审计 MF-1/MF-2），已修复后重生成

- **现象（独立审计）**：初版 `make_token_heldout.py` 的 counter/partner 映射均以 20 为周期，n=200 时实际只有 20 个唯一 4-tuple 场景，每个重复 10 次；且与 `mo2_128_test_heldout` 有 2 个 label 场景重叠。初版仍满足逐图 SHA256 不重复（噪声不同），但违反 docs/66 §2.2「200 个 counterfactual 场景」的意图。
- **修复**：改为 200 个唯一场景（counter pair 每对 10 次、左右各 5 次；partner 确定性轮转），并硬断言 `len(set(4-tuple))==200`、与 train/val/test_seen/test_heldout 的 label 4-tuple 交集为 0、图像哈希交集为 0。重新生成 `data/prepared/mo2_128_tokenheldout_*` 与 manifest（2026-11-21 20:05）。
- **性质**：数据构造 bug 修复，不改变任何门槛/指标/arm；初版数据上的评估只作为 smoke，不进入正式 T2 判读。**正式 T2 判读一律使用修复后的 200 场景集。**
- **注**：初版 A3 S-raw 的 heldout G1=0.845 在修复后仍为 0.845（200 场景），差异很小。

## D2：A0-10k 步数匹配控制为预注册外的辅助臂

- docs/66 §3.2 原表 A0 为 docs/63 的 6k ckpt；为排除「步数不足」混淆，预注册同时定义 A0-10k 辅助臂（同 A0 架构/损失/数据，10,000 步）。A0-10k 不替代 A0 的官方 baseline 身份。
- 结果：A0-10k seen=1.000、heldout=0.105、val PSNR=43.58 dB；说明 **更多步数不能修复 heldout 形状泛化**（A0 6k heldout=0.15）。这是对预注册判读的补充，不改变门槛。

## D3：训练健康检查 gate 与正式 T2 门分离

- `train_tokenizer_factorized.py` 的 `gate.pass` 只作训练健康检查（latent=640、loss finite、recon_std、mask IoU），不包含 roundtrip/heldout/swap；正式 T2 门只由 `eval_tokenizer_heldout.py` 的 `tokenizer_pass` 判定。审计 SF-3 指出训练侧 gate 漏了 `val_psnr≥20`，但 eval 的 `collapse.train_fail` 已覆盖；不影响正式判读。

## D4：A3 S-mask 的 shape 分支输入为 mask+edge（2 通道）

- 按 docs/66 D1 / docs/65 §5.1「mask+edge」，S-mask 正式 run 使用 `--mask_edge`（shape_in_ch=2）；S-raw/S-norm 为 1 通道。这是预注册设计，不是偏离。

## D5：A1 强 decoder 实现失败（不作为 decoder 容量证据）

- **现象**：A1（decoder width 384 / MLP 5 层 / query-side conv refiner）训练 10,000 步后 val PSNR=21.84 dB（A0-10k 为 43.58 dB），`SceneJudge` roundtrip seen=0.350、heldout=0.030；`recon_grid.png` 有明显 ghosting。训练 loss 降至 0.0385，属于过拟合/强 decoder 优化失败，不是「decoder 容量足够」的证据。
- **处理**：A1 按 `TRAIN-FAIL` 归因（非正式 collapse 定义：val PSNR 22.3>20、std 0.15>0.02，所以脚本 gate 未标 fail；但 roundtrip 明显不成立），不进入 T3/P2；不影响 A2/A3 结论。
- **后续**：若要严格回答「decoder 容量是否是主因」，应用更稳定的 A1 变体（如 w256/4 层、无 refiner）另立预注册重试；本轮不改判据。

（其余暂无偏离）
