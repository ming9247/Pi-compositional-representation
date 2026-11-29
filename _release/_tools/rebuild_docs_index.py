# -*- coding: utf-8 -*-
"""Collapse docs/README.md index rows that now point to merged docs; add missing rows.
Idempotent-ish: run once after merge."""
import io, re

P = r"D:\Pi\docs\README.md"
lines = io.open(P, encoding="utf-8").read().split("\n")

# base filename -> consolidated table row (no trailing newline)
CONSOL = {
 "86_衍生方向_训练加速与同caption多图_计划.md":
  "| [86 衍生方向 B：训练加速 + 同 caption 多图（计划+先导+预注册 合并稿）](86_衍生方向_训练加速与同caption多图_计划.md) | **计划 A 训练提速 / B 同 caption 多图 multiplicity；0-GPU 先导：qwen 全量 1.025 图/cap、仅 456 个 ≥3 图 caption → 现有数据造不出 M3/M6，同 caption 不同图 cos 0.45，古风\"多图好\"=37% 精确重复→记忆化；条件性预注册（M1/M3/M6、G-cost 成本门）降级为限制/未来工作** | 0 |",
 "82_放大训练_Scale1_预注册_v1.md":
  "| [82 放大训练 Scale-1（预注册+结果 合并稿）](82_放大训练_Scale1_预注册_v1.md) | **单卡4090串行 π327M→DiT314M 各80k、qwen30k(30k)；两臂生成由\"不可辨认\"跃升到\"逐张清晰可辨\"；π-327M lr1e-4 发散→lr5e-5 跑满80k(val0.908)、DiT best 0.923@62k；KID(代理)π0.309/DiT0.202；预算¥49；π↔DiT latent 0.794、人像最分化 0.708** | 0 |",
 "80_M3b_同规模DiT对照_预注册_v1.md":
  "| [80 M3b 同规模 DiT 对照（预注册+结果 合并稿）](80_M3b_同规模DiT对照_预注册_v1.md) | **M3b（4090）：D1 w512d24 140M / D2 w576d20 148M 各60k；val 0.9289 略优于 π-M3 0.934；采样 R 1.27–1.29 seed不塌；π↔DiT 配对 latent 余弦 0.714→高重合，旁证 π 无相对优势；A 档人工盲评待定** | 1 |",
 "78_M3_云端放大_预注册_v1.md":
  "| [78 M3 云端放大（预注册+结果 合并稿）](78_M3_云端放大_预注册_v1.md) | **5090 上 π_v2a L(148M)+qwen15k 60k 步 RESULT OK；bounded 稳定配方；5 人人工盲评 per-caption 合并 37.5%（中位 31.2%、1/5≥50%、κ=0.04）→ M3-FAIL（生成地板未过）；相对 M2 的 0/16 有改善但不够；ckpt 已拉回、已 close** | 0 |",
 "76_M2_本地过门_预注册_v1.md":
  "| [76 M2 本地过门（预注册+结果 合并稿）](76_M2_本地过门_预注册_v1.md) | **A-1 PASS：冻结 SD-VAE 256² val[256:768] 往返 27.447 dB；Q-B 生成地板 FAIL：π_v2a 20k 步后 16 caption 全为抽象纹理、AI 预筛 0/16 可辨认（R=0.29、seed 守卫 0.913）→ M2-GENFLOOR-FAIL，M3 不启动** | 0 |",
 "72_Pi生成器适配_预注册_v1.md":
  "| [72 π Generator 适配（预注册+结果 合并稿）](72_Pi生成器适配_预注册_v1.md) | **P3 负结果：A2-CB+MMDiT 5-seed G2=0.985（0.975–1.000）vs T-VAE+GEN-2 0.970 → Δ=+0.015<+0.05 且范围重叠 → C 门 FAIL，按停止规则不进 P4、不跑 256²** | 1 |",
 "70_形状颜色因子化A2修复_预注册_v1.md":
  "| [70 A2 修复（预注册+结果 合并稿）](70_形状颜色因子化A2修复_预注册_v1.md) | **P1b：双 encoder color-blind 修复成功，heldout 0.155→0.970、hue probe 0.745→0.075、swap 0.975/0.975，过全部硬门 → 进入 P3** | 1 |",
 "68_Generator条件分离与对象绑定_预注册_v1.md":
  "| [68 Generator 条件分离与对象绑定（预注册+结果 合并稿）](68_Generator条件分离与对象绑定_预注册_v1.md) | **P2：GEN-2 左右文本路由 5-seed G2=0.970（0.950–1.000，全高于 baseline 0.635）→ 主门 PASS；GEN-1 0.900 / GEN-3 0.795（1 seed）；canonical text-swap 因天花板不可测** | 1 |",
 "66_形状颜色因子化tokenizer_预注册_v1.md":
  "| [66 形状/颜色因子化 tokenizer（预注册+结果 合并稿）](66_形状颜色因子化tokenizer_预注册_v1.md) | **P1：A3 hybrid S-mask 过 heldout gate（0.915 vs π-T 0.165 / A2 0.155 / A1 0.030），swap 0.90/1.00；T3 1-seed G2=0.900；A2 π-native 失败，A1 实现失败** | 1 |",
 "63_受控合成图像基准_预注册_v1.md":
  "| [63 受控合成图像基准（预注册+结果 合并稿）](63_受控合成图像基准_预注册_v1.md) | **128² 5-seed：π-T G2=0.168 vs T-Patch 0.022 / T-VAE 0.441 → TRANSFER-FAIL；256² π-T tokenizer TOKENIZER-FAIL（roundtrip G1=0.05），不做生成比较** | 1 |",
}

def is_row(l):
    return l.strip().startswith("| [")

# process each base
insert_after = {"80_M3b_同规模DiT对照_预注册_v1.md": "82_放大训练_Scale1_预注册_v1.md"}
for base, row in CONSOL.items():
    idxs = [i for i,l in enumerate(lines) if is_row(l) and ("](%s)" % base) in l]
    if idxs:
        first = idxs[0]
        # remove all, then insert consolidated at first
        for i in sorted(idxs, reverse=True):
            del lines[i]
        lines.insert(first, row)
        print("collapsed", base, "rows at", idxs, "-> single row at", first)
    else:
        # insert after ancestor row if provided
        anc = insert_after.get(base)
        if anc:
            ai = [i for i,l in enumerate(lines) if is_row(l) and ("](%s)" % anc) in l]
            if ai:
                lines.insert(ai[0]+1, row)
                print("inserted", base, "after", anc, "at", ai[0]+1)
                continue
        print("NO row and no anchor for", base, "- skipped")

io.open(P, "w", encoding="utf-8", newline="\n").write("\n".join(lines))
print("done. total lines:", len(lines))
