"""通用小工具：随机种子、检查点、EMA、设备。"""

from __future__ import annotations

import json
import os
import random

import numpy as np
import torch


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class EMA:
    """指数滑动平均。扩散/流匹配模型几乎都要用。"""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items()
                       if v.dtype.is_floating_point}
        self.backup = None

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach().float(), alpha=1 - self.decay)

    def store(self, model: torch.nn.Module):
        self.backup = {k: v.detach().clone() for k, v in model.state_dict().items()
                       if k in self.shadow}

    def copy_to(self, model: torch.nn.Module):
        sd = model.state_dict()
        for k, v in self.shadow.items():
            sd[k].copy_(v)

    def restore(self, model: torch.nn.Module):
        if self.backup is None:
            return
        sd = model.state_dict()
        for k, v in self.backup.items():
            sd[k].copy_(v)


def save_ckpt(path, model, ema=None, step=0, extra=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sd = model.state_dict()
    if ema is not None:
        ema.store(model)
        ema.copy_to(model)
        sd = model.state_dict()
        ema.restore(model)
    payload = {"model": sd, "step": step}
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_ckpt(path, model, use_ema=True):
    p = torch.load(path, map_location="cpu", weights_only=False)
    sd = p["model"]
    model.load_state_dict(sd)
    return p.get("step", 0)


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
