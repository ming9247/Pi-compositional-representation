# 关系 / 比较（relative size）任务 —— 交付说明与 GPU 执行清单

> 任务代号：验证3（换一个"强交互/关系/比较"任务复验，防"只凭 mo2 一个任务下死结论"）
> 交付人：teammate `v3-rel-lab`　｜　状态：**代码 + CPU 自检完成；GPU 训练/评估待 Lead 串行执行**
> 目标（预登记门槛）：B0 的 **G1 > 90%** 且 **G2 ∈ 10%–50%**。

---

## 0. 一句话

从零搭了一个 **2 物体、一大一小、big_side 随机** 的"关系/比较"任务；文本用关系式唯一确定场景；
systematicity 约束是 **"训练里 BIG 槽颜色只取 canonical {0..6}，G2 用 heldout {7,8,9}（从没当过 bigger）"**。
渲染、零泄漏划分、大小可辨 judge（80 类）、训练/评估脚本全部就绪；**CPU 自检全过**（judge 校准 both=1.000）。

---

## 1. 任务定义

- **场景**：恰好 2 个物体，左右固定（沿用 multiobject：`MO_CY=0.60`、左 `cx=0.28`、右 `cx=0.72`、
  中性灰垂直渐变背景、`MO_HUE_RGB` 调色板；hue∈10、shape∈4）。
- **大小不同**：一个 BIG、一个 SMALL，用 `_object_mask_at(shape,size,...)` 的 `size` 参数。
  起点 **BIG=7、SMALL=4**（半宽约 12px vs 8px；预览肉眼清晰可辨）。
- **哪一侧是 BIG 随机**（`big_side∈{left,right}`）—— 这就是"关系/比较"核心。

### 文本（关系式，唯一确定场景）
```
the bigger object on the {left|right} is a {color_big} {shape_big}
and the smaller object on the {other side} is a {color_small} {shape_small}
```
例：`the bigger object on the left is a red cube and the smaller object on the right is a blue sphere`

### label 布局（7 维 int64，`rel_*.npy`）
```
[left_hue, left_shape, right_hue, right_shape, left_size, right_size, big_side]
big_side: 0=左是BIG, 1=右是BIG；left_size/right_size ∈ {7,4}，与 big_side 强制自洽（硬断言）
```

### 组合泛化（systematicity）
- 训练/验证/G1：**BIG 物体的颜色 ∈ canonical {0,1,2,3,4,5,6}**（7 色）；SMALL 物体可取全部 10 色。
- G2（`test_heldout`）：**BIG 物体的颜色 ∈ heldout {7,8,9}（紫/品红/粉）** —— "这些颜色从没当过 bigger"。
- 测的是：要求把"从没当过大物体的颜色"放到大物体槽位时，模型是否仍服从关系描述，
  还是把颜色/尺寸按训练偏置"掰回去"（掰回 canonical big 色 / 把大物体判成 SMALL）。

---

## 2. 文件清单（全部为**新增**；未改任何共享/他人文件）

| 文件 | 作用 |
|---|---|
| `pi/data/relational.py` | 自包含：`build_rel_vocab` / `render_text_rel` / `render_scene_rel(可复用 multiobject 的 _object_mask_at，大小按 size)` / `SizeAwareJudge` / `build_relational_split`（零泄漏硬断言）/ `RelationalDataset` / 常量 |
| `scripts/make_relational_split.py` | 生成 `data/prepared/rel_*.npy` + `runs/relational/manifest.json`（CPU，带零泄漏硬断言） |
| `scripts/preview_relational.py` | CPU 预览拼图 + `SizeAwareJudge` 校准 → `runs/relational/preview.png` |
| `scripts/train_gen_rel.py` | 训练 B0（照抄 `train_gen_mo.py`，换 rel vocab/render_text/数据前缀）；MMDiT-Micro 同超参 |
| `scripts/eval_relational.py` | G1/G2 评估 + G2 BIG 槽分解 + 配对 bootstrap → `eval.json` + `eval_grid.png` |
| `runs/relational/README.md` | 本文件 |

**tokenizer**：直接复用 `scripts/train_tokenizer_mo.py --prefix rel`（该脚本**已有** `--prefix` 支持，无需改动；
tokenizer 训练只读图像、忽略文本，已实测 `MultiObjectDataset` 能吃 rel 的 7 维 label 不报错）。

**已生成的数据**：`data/prepared/rel_{train,val,test_seen,test_heldout}_{imgs,labels}.npy`、`runs/relational/manifest.json`、`runs/relational/preview.png`。

---

## 3. CPU 自检结果（已完成，全过）

- **划分（零泄漏硬断言全过）**：train 1024 / val 256 / test_seen 40 / test_heldout 40（big_side 左右各 20）。
  - train/val/test_seen 的 **BIG 颜色全部 ∈ canonical {0..6}**；test_heldout 的 **BIG 颜色全部 ∈ heldout {7,8,9}**。
  - 覆盖：train BIG 槽 7/7 canonical 色、SMALL 槽 10/10 色；BIG/SMALL 形状各 4/4 全覆盖。
  - size 与 big_side 所有 split 自洽。
- **预览**：`runs/relational/preview.png`（行1 big 在左/在右关系翻转；行2 改 BIG 颜色；行3 同 (hue,shape) 的 size4 vs size7 对照；行4 G2 用 heldout 色）。**肉眼确认 big/small 清晰可辨。**
- **judge 校准（真值图当查询）**：`both=1.0000 left=1.0000 right=1.0000`，
  `size L/R = 1.0000/1.0000`，`hue L/R=1.0/1.0`，`shape L/R=1.0/1.0`。**both≈1.0（含 size 都判对）。**
- **尺寸专项**：随机 30 个真值场景，judge 判 size 准确率 L/R = 1.000/1.000（size 可辨）。
- **文本**：3200 个场景 → 3200 种唯一文本、无 `<unk>`；omit=0.4 抽查无 `<unk>`。
- **脚本**：全部 `ast.parse` 通过、`--help` 通过；`eval_relational.py` 用**随机权重假 ckpt** 在 CPU 上端到端跑通
  （产出 eval.json + eval_grid.png + 分解 + bootstrap；已删除假 ckpt）。

---

## 4. GPU 命令清单（按顺序；请 Lead 串行执行）

```powershell
$py = "D:\Pi\.venv\Scripts\python.exe"; cd D:\Pi

# 0)（可选）训练前自检
& $py scripts\smoke.py

# 1) 数据划分（CPU，几秒；零泄漏硬断言；已生成过可跳过）
& $py scripts\make_relational_split.py

# 2) 预览 + judge 校准（CPU，几秒；要求 both≈1.0）
& $py scripts\preview_relational.py
#    产出 D:\Pi\runs\relational\preview.png
#    【硬门槛】judge both 必须≈1.000；尺寸专项 L/R size≈1.0，否则 judge/尺寸档有问题，停

# 3) tokenizer（GPU，约 3.5–4 min；物体加权 L1 防坍塌）
& $py scripts\train_tokenizer_mo.py --prefix rel --steps 6000 --batch 32 --lr 8e-4 `
      --obj_weight 15 --out D:\Pi\runs\tokenizer_rel
#    【硬门槛 PASS】PSNR K32−K4 > 3 dB 且 per-image std > 0.05，否则停（tokenizer 坍塌）
#    看 runs\tokenizer_rel\recon_grid.png：左右物体的大小/颜色/形状要清晰还原；
#    尤其要能看出 BIG vs SMALL 两种尺寸（size 若被抹平，G1 的 size_acc 会先崩）

# 4) gen B0（GPU，约 13 min；omit_prob=0.0 全条件、text_drop=0.1）
& $py scripts\train_gen_rel.py --steps 22000 --batch 64 --lr 2e-4 --text_drop 0.1 --omit_prob 0.0 `
      --prefix rel --seed 0 `
      --tokenizer D:\Pi\runs\tokenizer_rel\tokenizer.pt --out D:\Pi\runs\gen_rel_b0

# 5) G1/G2（GPU，约 20 s；cfg3.0/steps60；G1 5 种子、G2 10 种子）
& $py scripts\eval_relational.py --ckpt D:\Pi\runs\gen_rel_b0\gen.pt `
      --tokenizer D:\Pi\runs\tokenizer_rel\tokenizer.pt --prefix rel `
      --seeds_g1 0 1 2 3 4 --seeds_g2 0 1 2 3 4 5 6 7 8 9 `
      --steps 60 --cfg 3.0 --outdir D:\Pi\runs\relational\eval
#    产出 runs\relational\eval\eval.json + eval_grid.png + 控制台双门槛 + G2 BIG 槽分解
```

### 判读（eval 输出）
- **G1 both > 90%**：已见关系（BIG 用 canonical 色）两物体 (hue,shape,size) 全对率。
- **G2 both ∈ 10%–50%**：BIG 用 heldout 色时两物体全对率。
- **G2 BIG 槽分解**：`hue_acc / shape_acc / size_acc / all_acc`；`color_wrong_snap_to_canonical_rate`
  （色不对时被掰回 canonical big 色的比例）；`size_wrong_to_small_rate`（大物体被判成 SMALL 的比例）。
- **净差 G1−G2 + 95%CI**（配对 bootstrap）。

---

## 5. 难度旋钮（若第一次没落进 10–50%，据此再调）

> 改旋钮后需**重跑 `make_relational_split.py` →（重训 tokenizer，若尺寸档变）→ 重训 gen → 重跑 eval**。

| 旋钮 | 参数 | 默认 | 调法 / 影响 |
|---|---|---|---|
| **canonical 颜色集合大小** | `make_relational_split.py --big-canonical ... --big-heldout ...` | canonical {0..6}（7）/ heldout {7,8,9}（3） | 减少 canonical（如 {0..5}、heldout {6..9}）→ 更多"没当过 bigger"的颜色 → 通常 G2 更难（下移）；增大 canonical → G2 更易（上移）。也可换具体颜色。 |
| **BIG/SMALL 尺寸档差** | `--big-size 7 --small-size 4` | 7 / 4 | 拉大差距（如 small=3 或 2）→ 尺寸更易辨，但可能让"关系"更易学（G1↑、G2 可能↑）；缩小差距（small=5）→ size 更难判（G1 先降）。**最先看 tokenizer 能否重建 size**。 |
| **训练集大小** | `--n-train`（默认 1024） | 1024 | 唯一场景池 2240，够放。调小 → 更易过拟合、泛化更差（G2 常下移）；调大 → 更充分。 |
| **训练步数** | `train_gen_rel.py --steps`（默认 22000） | 22000 | 步数太少 G1 上不去；太多可能记更死。 |
| **推理 cfg / steps** | `eval_relational.py --cfg / --steps` | 3.0 / 60 | 高 cfg 常让条件更强、G2 上移（mo2 经验：cfg5 会越界 >0.5）。**正式对照固定 cfg≈3**。 |

**经验判断方向**：
- 若 **G2 > 50%（太易）**：先缩小 canonical（更多 heldout 色）、或缩小尺寸差让"尺寸关系"更难；
  也可加大 `--n-train`/`--steps` 观察是否只是没学僵。
- 若 **G2 < 10%（太难的坍塌）**：先确认 G1 是否 >90%（G1 崩说明是 tokenizer/size 没学会，不是"太难怪"）；
  若 G1 正常而 G2 极低，多半是"颜色→尺寸/位置"被学成联合映射（正是想测的失败），可适当增大 canonical 或减小尺寸差。
- 若 **G1 < 90%**：优先查 tokenizer recon_grid 的 **size 重建**（size 4 vs 7 是否清晰）；必要时拉大尺寸差或调 `--obj_weight`。

---

## 6. 风险与疑点（如实标注）

1. **tokenizer 能否重建两种尺寸**：本任务"关系"的核心是 size 可辨。CPU 只能验证**渲染层**清晰可辨
   （已过）；**K32 tokenizer 是否能区分并还原 size 4 vs 7** 需 GPU 训练后看 `recon_grid.png` 与硬门槛。
   若 size 被抹平，会先表现为 **G1 的 size_acc 掉**（而非 G2）。缓解：拉大尺寸差 / 调 obj_weight。
2. **G2 是否真会落进 10–50% 未知**：这是"颜色只能当 SMALL、从没当 BIG"的 systematicity，机制上更像 mo2，
   但强度取决于模型是否学出"BIG→颜色分布"的偏置。**首次训练前无法预判**；已给足旋钮。
3. **判级口径含 size**：both 要求左右 (hue,shape,size) 全对，比 mo2 更严。judge 在真值图上 both=1.0，
   口径干净；但对生成图的**尺寸模糊**会记为 size 错（这是任务要测的，不是 bug）。
4. **单训练种子冒烟**：首次 B0 单种子即可判"任务是否可测"；正式对照再多种子。
5. **eval 的 canonical 集合**：默认从 `runs/relational/manifest.json` 读；若换目录跑 eval，请用 `--manifest`
   指向对应 manifest，否则回退为"从 G1 BIG 颜色推断 canonical"。
6. 未改任何 `pi/models/*`、未动 multiobject/mo2/train_gen_mo/eval_multiobject_v2/train_gen；train_tokenizer_mo 的
   `--prefix` 是既有功能（默认仍 `mo`，mo2 行为不变）。

---

## 7. 快速复跑（数据+预览，CPU）

```powershell
$py = "D:\Pi\.venv\Scripts\python.exe"; cd D:\Pi
& $py scripts\make_relational_split.py       # 数据划分（零泄漏硬断言）
& $py scripts\preview_relational.py          # 预览 runs\relational\preview.png + judge 校准 both≈1.0
```
