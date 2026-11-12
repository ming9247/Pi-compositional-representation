# 关系/比较任务 V3b（rel2，软化难度）—— 说明与 GPU 执行清单

> 背景：V3（`rel`，big_color 模式）首轮 G1=1.000 / **G2=0.000**——机制是训练里颜色 {7,8,9}
> **100% 是 SMALL**，故 `p(big|color)=0`，测试要求"bigger 是 purple/magenta/pink"时模型结构上
> 不可能服从。**任务不是不够可测，是设计上 impossible。**
>
> V3b（`rel2`）把 systematicity 从"BIG 颜色整体留出"改成 **mo2 式 BIG 槽 (hue,shape) 共现**：
> **所有 10 色都能当 BIG**（消除 `p(big|color)=0`），但每个颜色当 BIG 时只与 2 个形状共现
> （canonical = [(h,h%4),(h,(h+1)%4)] 共 **20 对**；counter = 20 对）。**G2 = BIG 槽用 counter
> (hue,shape) 配对**（该配对从没以 BIG 身份出现过），SMALL 槽不受限。保留"大小关系"绑定 +
> 真正的组合挑战。**尺寸档 7/4、渲染、judge 全不变 → tokenizer 直接复用 `runs/tokenizer_rel`，无需重训。**

---

## 1. 生成的两套数据（两种前缀）

| 前缀 | 模式 | 目录 | 用途 |
|---|---|---|---|
| `rel` | `big_color`（V3 原行为，未改） | `data/prepared/rel_*.npy`、`runs/relational/` | 已完成，G2=0（保留存档） |
| **`rel2`** | **`big_hue_shape`（V3b 软化）** | `data/prepared/rel2_*.npy`、`runs/relational2/` | **本轮要跑的** |

零泄漏硬断言（rel2，已 CPU 全过）：
- train/val/test_seen 的 **BIG (hue,shape) 全部 ∈ canonical（20 对）**；test_heldout 的 BIG (hue,shape) ∈ counter（20 对）。
- **BIG 槽 10 色 × 4 形在 canonical 下全可达**（big_hue_covered=10、big_shape_covered=4）；SMALL 槽 10 色/4 形全覆盖。
- train 覆盖全部 20 个 canonical BIG 配对、counter 在 train 出现 0 次；big_side 左右均衡（train 505/519，test_heldout 20/20）。
- 尺寸档 BIG=7/SMALL=4；label 7 维布局不变。

judge 校准（真值图当查询，CPU）：**both=1.0000，size L/R=1.0/1.0，hue/shape 全 1.0** → 判级口径干净。
预览：`runs/relational2/preview.png`（行4 展示 counter (hue,shape) 作为 BIG 的 G2 样例）。

---

## 2. GPU 命令清单（tokenizer 复用，不重训）

```powershell
$py = "D:\Pi\.venv\Scripts\python.exe"; cd D:\Pi

# 0) 数据已生成（如需重建，CPU）：
# & $py scripts\make_relational_split.py --mode big_hue_shape --prefix rel2 --out D:\Pi\runs\relational2
# （可选）CPU 预览 + judge 校准：both 必须≈1.0
# & $py scripts\preview_relational.py --mode big_hue_shape --out D:\Pi\runs\relational2\preview.png

# 1) tokenizer：**直接复用** runs\tokenizer_rel\tokenizer.pt（尺寸档/渲染一致，无需重训）

# 2) gen B0（GPU ~13min；omit=0、text_drop=0.1；--prefix rel2 读 rel2_*.npy）
& $py scripts\train_gen_rel.py --steps 22000 --batch 64 --lr 2e-4 --text_drop 0.1 --omit_prob 0.0 `
      --prefix rel2 --seed 0 `
      --tokenizer D:\Pi\runs\tokenizer_rel\tokenizer.pt --out D:\Pi\runs\gen_rel2_b0

# 3) G1/G2（GPU ~20s；cfg3.0/steps60；G1 5 种子、G2 10 种子）
& $py scripts\eval_relational.py --ckpt D:\Pi\runs\gen_rel2_b0\gen.pt `
      --tokenizer D:\Pi\runs\tokenizer_rel\tokenizer.pt --prefix rel2 `
      --manifest D:\Pi\runs\relational2\manifest.json `
      --seeds_g1 0 1 2 3 4 --seeds_g2 0 1 2 3 4 5 6 7 8 9 `
      --steps 60 --cfg 3.0 --outdir D:\Pi\runs\relational2\eval
```

`eval_relational.py` 已按 manifest 的 `systematic` 自动切换分解口径：rel2 打印 **BIG 槽 shape 分解**
（`shape_acc`、`shape_wrong_snap_to_canonical_rate`＝形不对时被掰回该色 canonical 形状的比例、
`size_wrong_to_small_rate`＝大物体判成 SMALL 的比例），并保留 hue/size 准确率与 `all_acc`。阈值仍是
**G1>90% 且 G2∈10–50%**。

> ⚠️ 别用 rel2 的 eval 配 rel 的 manifest（或反之）——`--manifest` 决定分解口径。默认前缀 `rel2`、
> 默认 manifest `runs/relational2/manifest.json`（已在脚本默认里，仅换 outdir 时要显式传）。

---

## 3. 预期与风险

**预期**：所有颜色都能当 BIG（`p(big|color)>0` 不再为 0）⇒ 不会再出现"必 0"；G2 由"BIG 槽反规范的
(hue,shape) 形状"决定，机制与 mo2 同族（历史 mo2 ~0.47）⇒ **大概率落进 10–50%**。G1 应仍 >90%。

**风险/看点**：
1. **SMALL 槽不约束的副作用**：rel2 里 counter 的 (hue,shape) 会以 **SMALL 身份**在训练中出现。
   若模型把"该 (hue,shape) 只能当 SMALL"学死，G2 会掉（正是要测的槽位专属组合失败）。
   若模型完全按文本独立拼装（hue→色、shape→形、bigger→尺寸），G2 可能偏高 >50%（太易）。
2. **size 仍需 tokenizer 重建**：沿用 `tokenizer_rel`（V3 已过门槛）；若 V3 的 recon_grid 里 size 4/7 清晰，
   这里无需担心。若 size_acc 偏低，先看 tokenizer。
3. **cfg 敏感性**：mo2 经验高 cfg 把 G2 抬过 0.5；正式对照固定 cfg≈3。
4. 单训练种子冒烟即可判"任务是否可测"。

**难度旋钮（若 G2 不在 10–50%）**：
- `--big-shapes-per-hue`：默认 **2**（20 canonical / 20 counter）。调 **3** → 30 canonical / 10 counter（更易，G2↑）；
  调 **1** → 10 canonical / 30 counter（更难，G2↓）。
- `--n-train`（唯一场景池 2×20×10×4 = **1600**；默认 1024，可加到 ~1600 更充分）。
- `train_gen_rel.py --steps`（默认 22000）。
- `eval_relational.py --cfg/--steps`（默认 3.0/60；建议 ≤3 保持可测）。
- 尺寸档 `--big-size/--small-size`（默认 7/4；改动需重训 tokenizer）。

---

## 4. 本次新增/改动（未破坏 rel 原行为）

- `pi/data/relational.py`：`build_relational_split(..., systematic="big_color"|"big_hue_shape", big_shapes_per_hue=2, check_coverage=True)`
  新增 `big_hue_shape` 分支 + `big_slot_canonical_pairs/_counter_pairs/_scene_space_bigpair/_big_pair_of` 等；**默认 `big_color` 逻辑与随机序列完全不变**（已核对：2240 唯一场景、7 色 BIG 覆盖一致）。
- `scripts/make_relational_split.py`：新增 `--mode/--prefix/--big-shapes-per-hue`（`--out` 已有）；默认仍是 rel/big_color。
- `scripts/preview_relational.py`：新增 `--mode/--out`，行4 随模式切换；默认 rel/big_color。
- `scripts/eval_relational.py`：新增 `--manifest` 感知 `systematic`，rel2 输出 BIG 槽 shape 分解。
- `scripts/train_gen_rel.py`：无需改（`--prefix rel2` 即可）。
