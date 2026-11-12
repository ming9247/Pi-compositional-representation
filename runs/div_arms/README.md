# 验证2 · 训练侧多样性 / 正则 / EMA / 早停 —— 给 Lead 的 GPU 执行清单

> 目的：回答「**不改主干架构**，只用训练侧手段能不能把 `gen_3000_full` 的多样性坍塌
> （pix_div≈1.5%、Vendi≈1.0、Recall=0）和 3.6× 过拟合 gap 救回来」。
> 本目录的池子/脚本由 `v2-div-lab` 准备；**训练一律由 Lead 串行在 RTX4060 上跑**，
> 本 teammate 未跑任何 GPU 训练。

---

## 0. 前置（CPU，已由 v2-div-lab 跑过，产物已存在）

```powershell
$py = "D:\Pi\.venv\Scripts\python.exe"
cd D:\Pi

# 一次性构造嵌套数据池 3000 ⊂ 8000 ⊂ 12000（纯 CPU，只读 h5）
& $py scripts\prep_div_pool.py --outdir D:\Pi\runs\div_arms
```

已有产物（可直接用，无需重跑）：

- `runs/div_arms/pool_idx_3000.npy` / `pool_idx_8000.npy` / `pool_idx_12000.npy`
- `runs/div_arms/pool_manifest.json`（因子覆盖率 / cache_key / 峰值内存留证）
- `data/prepared/img_preset_{3000,8000,12000}_*.npy` + `lab_*`（`--preset` 训练时**直接命中缓存**，不再读 h5）

**池子说明（重要）**：h5 行号按因子字典序排列（floor_hue 是主序），若直接取"行号升序前缀"，
3000 池只覆盖 **3/10** 种 floor_hue（0/1/2）——会把"数据多样性"污染成"某些因子只见过几档"。
因此默认用 `--nest-mode random`（第二路固定 rng 打乱后取前 N）得到**无偏随机嵌套子集**，
实测三池各因子全覆盖：3000 池 floor_hue 287–316（10/10）、8000/12000 同样 10/10，scale 8/8、
shape 4/4、orientation 15/15。12000 池 `load_subset_rows` 峰值工作集 **≈707 MB**（max_span=8192，可控）。
（如需字面"行号前缀"版本：`--nest-mode prefix`，不推荐。）

**tokenizer 一律用现有** `D:\Pi\runs\tokenizer_3000\tokenizer.pt`（隔离"生成器数据多样性"这一变量，**别重训 tokenizer**）。

---

## ⚠️ 一个必须知道的疑点：基线超参 vs 脚本默认

`docs/15` 的 `gen_3000_full` 是用 **`--batch 64 --text_drop 0.1`**（omit=0）训的；
而 `scripts/train_gen.py` 现在的**脚本默认**是 `--batch 128 --text_drop 0.0`。

- 若"默认超参"按脚本默认跑，`base3k` 就和 docs/15 的基线**不可比**（batch/text_drop 都变了）。
- 因此下面**所有臂显式**传 `--batch 64 --text_drop 0.1 --omit_prob 0.0 --lr 2e-4`
  （= `gen_3000_full` 的实际配置），让 `base3k` 能直接对照 docs/15 的"3.6× gap / pix_div≈1.5% / Vendi≈1"。
- 若你确实想用脚本默认：把 `--batch 64 --text_drop 0.1` 删掉即可，但请把 `base3k` 只当**本目录内部对照**，
  不要和 docs/15 数字直接比。

其余超参（width=256 depth=8 k_max=32）本就走默认值，无需显式传。

> 备注：所有臂**步数固定 22000**，`--save_every 11000` → 每臂额外产出 `gen_step11000.pt`
> （用于"早停"诊断：对 11000 步的中间 ckpt 也跑一次 diag，看 gap/多样性随训练步数的走向）。

---

## 1. 臂 A —— 基线（干净对照）：nested 3000 池

```powershell
# 训练（~与 gen_3000_full 同配置）
& $py scripts\train_gen.py `
    --preset D:\Pi\runs\div_arms\pool_idx_3000.npy --n 3000 --seed 0 `
    --steps 22000 --batch 64 --lr 2e-4 --text_drop 0.1 --omit_prob 0.0 `
    --save_every 11000 `
    --out D:\Pi\runs\div_arms\base3k `
    --tokenizer D:\Pi\runs\tokenizer_3000\tokenizer.pt

# 诊断（过拟合 gap + 多样性小扫；--preset/--n/--seed 必须与训练一致）
& $py scripts\diag_div_arm.py `
    --ckpt D:\Pi\runs\div_arms\base3k\gen.pt `
    --tokenizer D:\Pi\runs\tokenizer_3000\tokenizer.pt `
    --preset D:\Pi\runs\div_arms\pool_idx_3000.npy --n 3000 --seed 0 `
    --outdir D:\Pi\runs\div_arms\base3k

# 可选：早停诊断（11000 步中间 ckpt）
& $py scripts\diag_div_arm.py --ckpt D:\Pi\runs\div_arms\base3k\gen_step11000.pt `
    --tokenizer D:\Pi\runs\tokenizer_3000\tokenizer.pt `
    --preset D:\Pi\runs\div_arms\pool_idx_3000.npy --n 3000 --seed 0 `
    --outdir D:\Pi\runs\div_arms\base3k\diag_step11000
```

## 2. 臂 B —— 数据多样性：nested 12000 池（同超参，仅换更大池）

```powershell
& $py scripts\train_gen.py `
    --preset D:\Pi\runs\div_arms\pool_idx_12000.npy --n 12000 --seed 0 `
    --steps 22000 --batch 64 --lr 2e-4 --text_drop 0.1 --omit_prob 0.0 `
    --save_every 11000 `
    --out D:\Pi\runs\div_arms\data12k `
    --tokenizer D:\Pi\runs\tokenizer_3000\tokenizer.pt

& $py scripts\diag_div_arm.py `
    --ckpt D:\Pi\runs\div_arms\data12k\gen.pt `
    --tokenizer D:\Pi\runs\tokenizer_3000\tokenizer.pt `
    --preset D:\Pi\runs\div_arms\pool_idx_12000.npy --n 12000 --seed 0 `
    --outdir D:\Pi\runs\div_arms\data12k
```

> 注：data12k 的 val 池 = 2%×12000 = **240 张**（base3k/reg3k 的 val = 60 张）。
> 每臂的过拟合 gap 都是"对**该臂自己训练池**的 val"算的（与训练同口径，符合要求）；
> 但 60 张 val 的绝对数噪声大，**跨臂比 gap 时优先看 val/train 倍数与 gap_rel 的方向**，别抠绝对值。

## 3. 臂 C —— 正则：nested 3000 池 + weight_decay 0.1 + dropout 0.1

```powershell
& $py scripts\train_gen.py `
    --preset D:\Pi\runs\div_arms\pool_idx_3000.npy --n 3000 --seed 0 `
    --steps 22000 --batch 64 --lr 2e-4 --text_drop 0.1 --omit_prob 0.0 `
    --weight_decay 0.1 --dropout 0.1 `
    --save_every 11000 `
    --out D:\Pi\runs\div_arms\reg3k `
    --tokenizer D:\Pi\runs\tokenizer_3000\tokenizer.pt

& $py scripts\diag_div_arm.py `
    --ckpt D:\Pi\runs\div_arms\reg3k\gen.pt `
    --tokenizer D:\Pi\runs\tokenizer_3000\tokenizer.pt `
    --preset D:\Pi\runs\div_arms\pool_idx_3000.npy --n 3000 --seed 0 `
    --outdir D:\Pi\runs\div_arms\reg3k
```

## 4. 臂 D（可选，时间允许）—— EMA 对比：3000 池默认，但 EMA 衰减不同

```powershell
# D1: ema_decay 0.999（更短记忆）
& $py scripts\train_gen.py `
    --preset D:\Pi\runs\div_arms\pool_idx_3000.npy --n 3000 --seed 0 `
    --steps 22000 --batch 64 --lr 2e-4 --text_drop 0.1 --omit_prob 0.0 `
    --ema_decay 0.999 --save_every 11000 `
    --out D:\Pi\runs\div_arms\ema999 `
    --tokenizer D:\Pi\runs\tokenizer_3000\tokenizer.pt
& $py scripts\diag_div_arm.py --ckpt D:\Pi\runs\div_arms\ema999\gen.pt `
    --tokenizer D:\Pi\runs\tokenizer_3000\tokenizer.pt `
    --preset D:\Pi\runs\div_arms\pool_idx_3000.npy --n 3000 --seed 0 `
    --outdir D:\Pi\runs\div_arms\ema999

# D2: ema_decay 0.9999（更长记忆）—— 同上，把 0.999 换成 0.9999、out 换 ema9999
```

---

## 5. 跑完怎么看（每臂 `diag.json`）

| 目标 | 字段（`runs/div_arms/<arm>/diag.json`） | 期望 |
|---|---|---|
| 过拟合是否缓解 | `overfit.val_over_train_ratio`、`overfit.gap_rel`、`overfit.gap_mean` | 从 ~3.6× 下降为佳 |
| 多样性是否救回 | `diversity.row.pixel_diversity_mean`、`vendi_intra_mean` | 向真 val 靠（真 val：pix≈83.9、Vendi≈5.0） |
| 坍塌签名是否解除 | `diversity.row.recall`、`precision` | Recall 由 0 上升（P 高 R=0 是坍塌签名） |
| 清晰度 | `diversity.row.sharpness_mean` | 向真 val 5.48 靠 |
| 条件是否还准 | `diversity.row.cond_shape` / `cond_floor_hue` / `cond_object_hue` | 别掉太多 |
| 早停 | 对比 `gen_step11000` 的 diag 与最终 `gen.pt` | gap/多样性随步数走向 |

`diag.json` 里同时存了 `diversity.real_val_reference`（真 val 的 pixdiv/vendi/sharpness，按**该臂自己的 val 池**算），
可直接同口径对照。

---

## 6. 自检状态（v2-div-lab 已做，CPU）

- `pi/models/dit.py`：`DiTConfig.dropout` 默认 0.0，`Block.forward` 的 attn/mlp 输出加 `F.dropout(p=cfg.dropout, training=self.training)`；`p=0` 严格等价旧行为，旧 ckpt（`dcfg` 无 dropout 字段）仍可加载（`DiTConfig(**dcfg)` 走默认；已验证 `gen_3000_full` 载入 `dropout=0.0`）。
- `scripts/train_gen.py`：`--help` 确认新增 `--weight_decay(0.01)/--dropout(0.0)/--ema_decay(0.9995)/--save_every(0)`，默认值 = 旧硬编码值；旧命令行为走查不变。
- `scripts/prep_div_pool.py`：`--smoke`（n=200）路径验证通过；正式 3000/8000/12000 已构建，嵌套断言 + 因子覆盖 + 峰值内存均已打印（见 `pool_manifest.json`）。
- `scripts/diag_div_arm.py`：`--help` / `--dry-run`（CPU）通过；并用 `gen_3000_full + tokenizer_3000` 在 CPU 做了 `--skip-overfit --seeds 0 1` 的端到端冒烟，数值与 docs/15 对齐（真 val pix=83.86 / Vendi=5.03 / sharp=5.48；生成 pix=0.55 / Vendi=1.00 / sharp=4.24），`diag.json` 结构正常。
- **未执行任何 GPU 训练**。

## 7. 产物清单

```
runs/div_arms/
├─ README.md                 本文件
├─ pool_idx_3000.npy         嵌套池行号（随机无偏，⊂ 8000 ⊂ 12000）
├─ pool_idx_8000.npy
├─ pool_idx_12000.npy
├─ pool_manifest.json        覆盖率 / cache_key / 峰值内存
├─ base3k/                   gen.pt, gen_step11000.pt, diag.json   ← Lead 跑
├─ data12k/                  ...
├─ reg3k/                    ...
└─ ema999/ (可选)            ...
```
