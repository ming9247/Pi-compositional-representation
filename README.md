# π-架构：以函数空间几何为核心的文生图框架

> 把每张图像视作一个连续图像函数 π（坐标 → 颜色场），
> 用"函数基元集合"作为原生表征，用文本在函数空间里选取 / 求交 / 变换子流形。

这是一个**验证性研究项目**，目标是用尽可能小的规模回答：这套架构到底行不行。

---

## 当前状态

| 项 | 状态 |
|---|---|
| 第一轮验证（100 张图，从零训练） | ✅ **已完成**，端到端能出图 |
| 数据量对照（800 张） | ✅ **已完成**，4 个因子全部可控 |
| **v0.5 数据扩容（3000 张）** | ✅ **已完成**，**6 个因子（含朝向/尺寸）全部稳定可控** |
| **v0.5 部分条件训练（omit 30%）** | ✅ **已完成**，为"求交/组合泛化"打好前提 |
| 下一步 | 干净的数据量归因（800+修复对照）→ 留出组合实验 → 再谈架构 |

**关键结论**：架构可行；瓶颈是数据量，不是模型。v0.5 修掉了 4 个会让结论反过来的
数据/文本 bug（朝向从未进文本、尺寸词含多词、shape 名对调、val 泄漏），朝向和尺寸第一次有了
客观可控性数字。详见 [docs/09_v0.5_数据扩容与部分条件.md](docs/09_v0.5_数据扩容与部分条件.md)

---

## 一图看懂

![v0.5 数据扩容 3000 张](runs/report_v05_step1.png)

![第一轮验证](runs/report_round1.png)

![数据量对照 100→800](runs/report_round1_800.png)

---

## 快速开始

```powershell
$py = "D:\Pi\.venv\Scripts\python.exe"
cd D:\Pi

# 0) 自检（必须全部 OK；改了模型代码后先跑这个）
& $py scripts\smoke.py

# 1) 准备数据（首次会从 h5 抽子集）
& $py scripts\prepare_data.py --n 100 --seed 0

# 2) 训练 tokenizer（约 5 分钟）
& $py scripts\train_tokenizer.py --n 100 --steps 4000 --mode full --k_lo 20 --lr 8e-4 --out D:\Pi\runs\tokenizer

# 3) 训练生成器（约 13 分钟）
& $py scripts\train_gen.py --n 100 --steps 8000 --batch 32 --lr 2e-4 --out D:\Pi\runs\gen

# 4) 采样 + 条件测试
& $py scripts\sample.py --ckpt D:\Pi\runs\gen\gen.pt --tokenizer D:\Pi\runs\tokenizer\tokenizer.pt --out D:\Pi\runs\gen\samples.png
& $py scripts\test_conditioning.py --ckpt D:\Pi\runs\gen\gen.pt --tokenizer D:\Pi\runs\tokenizer\tokenizer.pt --outdir D:\Pi\runs\gen
```

环境：Python 3.11 + PyTorch 2.8.0+cu128（见 [docs/00_环境检查报告.md](docs/00_环境检查报告.md)）

---

## 文档导航

| 文档 | 内容 |
|---|---|
| **[docs/09_v0.5_数据扩容与部分条件.md](docs/09_v0.5_数据扩容与部分条件.md)** | **v0.5：3000 张 + 部分条件训练（当前版本）** |
| **[docs/08_因子可解性度量.md](docs/08_因子可解性度量.md)** | **朝向/尺寸的客观可解性度量（无训练、可复现）** |
| **[docs/06_版本进度.md](docs/06_版本进度.md)** | **这个版本做了什么（进度 / 变更记录）** |
| **[docs/07_目录结构.md](docs/07_目录结构.md)** | **完整目录结构与每个文件的作用** |
| [docs/05_第一轮验证结果.md](docs/05_第一轮验证结果.md) | 第一轮所有结果、三个 bug 的排查记录、复现命令 |
| [docs/01_计划书.md](docs/01_计划书.md) | 研究假设、比较思路、进度规划 |
| [docs/02_方案策划.md](docs/02_方案策划.md) | 模块设计与超参、对照组、指标、显著标准 |
| [docs/03_云端算力方案.md](docs/03_云端算力方案.md) | 算力核算、租卡方案、资源利用设计 |
| [docs/04_MVP缩小版方案.md](docs/04_MVP缩小版方案.md) | 规模决策的依据 |
| [docs/00_环境检查报告.md](docs/00_环境检查报告.md) | 本机 C/D 盘环境盘点 |
| [docs/10_延伸方向备忘_分片控制与局部编辑.md](docs/10_延伸方向备忘_分片控制与局部编辑.md) | **延伸方向备忘（暂缓 / 未实现）：行列式分片控制与局部编辑** |

> ⚠️ 注意：`01`–`04` 是**实验设计阶段**的文档，其中部分数值（模型规模、数据量、算力）
> 已被 `05`（实际执行）取代。`05` 记录的是**真实跑出来的东西**。

---

## 核心代码

| 文件 | 作用 |
|---|---|
| `pi/models/func_tokenizer.py` | T-Func：图像 → 函数基元集合；坐标解码器（含竞争式注意力、马氏距离局部性先验） |
| `pi/models/dit.py` | MMDiT-Micro：在基元 token 上做流匹配（Rectified Flow） |
| `pi/models/text_encoder.py` | 从零训练的文本编码器 |
| `pi/data/shapes3d.py` | 3D Shapes 载入、连续标签解码、文本渲染、颜色 oracle |
| `pi/data/synthetic.py` | 程序化合成数据（无需下载，可离线验证） |

---

## 目录速览

```
D:\Pi
├─ README.md               本文件
├─ .gitignore
├─ docs\                   文档（00–07）
├─ pi\                     库代码（models / data / utils）
├─ scripts\                可执行脚本（训练 / 评估 / 诊断 / 出图）
├─ data\                   数据（raw 与 prepared 不入 git）
├─ runs\                   所有实验产物（权重不入 git，图片入库）
└─ .venv\                  Python 虚拟环境（不入 git）
```

完整说明见 [docs/07_目录结构.md](docs/07_目录结构.md)
