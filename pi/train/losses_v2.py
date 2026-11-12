"""v2 训练损失：流匹配 + 文本对比（SigLIP 式）+ 概念 g_c + 跨 π 成对算子 + PCGrad。

设计的"承重"点：
- 对比 L_con：把生成骨干的池化特征与文本池化特征对齐（困难负样本由文本侧构造）。
- g_c：概念隶属头的多标签订正（标签来自自动打标/属性）。
- L_op：成对编辑流（z_a→z_b 目标速度），把"文本=变换算子"落到训练目标里。
- PCGrad：当生成损失与辅助损失梯度冲突时做投影（可选）。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def flow_loss(v_pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(v_pred.float(), target)


def siglip_pairwise(img_feat: torch.Tensor, txt_feat: torch.Tensor,
                    scale: float = 2.0, bias: float = -2.0) -> torch.Tensor:
    """(B,D) 图像/文本特征 → sigmoid 对比（对角线为正样本）。"""
    img = F.normalize(img_feat.float(), dim=-1)
    txt = F.normalize(txt_feat.float(), dim=-1)
    logits = img @ txt.t() * scale + bias
    b = img.shape[0]
    target = torch.eye(b, device=img.device)
    return F.binary_cross_entropy_with_logits(logits, target)


def concept_bce(g: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy(g.float().clamp(1e-6, 1 - 1e-6), targets.float())


def operator_flow_loss(v_pred: torch.Tensor, z_a: torch.Tensor, z_b: torch.Tensor) -> torch.Tensor:
    """成对编辑：网络在 z_t 处预测 z_b - z_a。"""
    return F.mse_loss(v_pred.float(), (z_b - z_a))


def total_loss(v_pred, target, *, img_pool=None, txt_pool=None, g=None, concept_tgt=None,
               w_con=0.1, w_gc=0.2):
    loss = flow_loss(v_pred, target)
    parts = {"flow": float(loss.detach())}
    if img_pool is not None and txt_pool is not None:
        l = siglip_pairwise(img_pool, txt_pool)
        loss = loss + w_con * l
        parts["con"] = float(l.detach())
    if g is not None and concept_tgt is not None:
        l = concept_bce(g, concept_tgt)
        loss = loss + w_gc * l
        parts["gc"] = float(l.detach())
    return loss, parts


def pcgrad_backward(losses: list[torch.Tensor], params: list[torch.nn.Parameter]) -> None:
    """PCGrad：逐损失求梯度，若与已累积梯度冲突则投影掉冲突分量后相加。

    调用后梯度已写入 params.grad，调用方直接 optimizer.step()。
    """
    grads = []
    for loss in losses:
        g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        g = [torch.zeros_like(p) if gi is None else gi for gi, p in zip(g, params)]
        grads.append(g)
    n = len(grads)
    order = list(range(n))
    for i in range(n):
        gi = grads[i]
        for j in order:
            if j == i:
                continue
            gj = grads[j]
            dot = sum((a * b).sum() for a, b in zip(gi, gj))
            if dot < 0:
                norm = sum((b * b).sum() for b in gj).clamp_min(1e-12)
                gi = [a - (dot / norm) * b for a, b in zip(gi, gj)]
        grads[i] = gi
    for p in params:
        p.grad = None
    for gi in grads:
        for p, g in zip(params, gi):
            p.grad = g if p.grad is None else p.grad + g
