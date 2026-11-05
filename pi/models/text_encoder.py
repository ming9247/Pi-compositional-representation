"""从零训练的文本编码器（不使用任何预训练权重，保证对照干净）。"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TextEncoder(nn.Module):
    def __init__(self, vocab_size: int, max_len: int = 24, width: int = 192, depth: int = 3, heads: int = 4):
        super().__init__()
        self.max_len = max_len
        self.tok = nn.Embedding(vocab_size, width)
        self.pos = nn.Parameter(torch.randn(1, max_len, width) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=width * 4,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(width)
        self.width = width

    def forward(self, ids: torch.Tensor, mask: torch.Tensor | None = None):
        """ids: (B, L) -> (B, L, width), mask: (B, L) True 表示有效 token"""
        b, l = ids.shape
        x = self.tok(ids) + self.pos[:, :l]
        pad = None if mask is None else ~mask
        x = self.enc(x, src_key_padding_mask=pad)
        x = self.norm(x)
        if mask is not None:
            x = x * mask[..., None]
        return x
