"""冻结 CLIP 文本编码器（HuggingFace transformers）。云端有 transformers 时使用；
本地若无 transformers，导入本模块不报错（构造时才 import）。

返回：token 级嵌入 (B,L,W) + 池化嵌入 (B,W) + mask (B,L)。
"""

from __future__ import annotations

import torch


class FrozenCLIPText:
    def __init__(self, model_name: str = "openai/clip-vit-large-patch14",
                 local_path: str | None = None, device: str = "cuda"):
        from transformers import CLIPTextModel, CLIPTokenizer  # 延迟导入
        src = local_path or model_name
        self.device = device
        self.tok = CLIPTokenizer.from_pretrained(src)
        self.model = CLIPTextModel.from_pretrained(src).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.width = int(self.model.config.hidden_size)

    @torch.no_grad()
    def encode(self, captions: list[str]):
        enc = self.tok(captions, padding="max_length", truncation=True,
                       max_length=77, return_tensors="pt").to(self.device)
        out = self.model(**enc).last_hidden_state            # (B,77,W)
        mask = enc["attention_mask"].bool()
        pooled = (out * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        return out, pooled, mask
