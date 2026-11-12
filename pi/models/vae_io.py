"""加载冻结的 SD1.5 VAE（vae-ft-mse）用于把真实图编码成 latent / 解码出图。

本机离线权重（ComfyUI 自带）：
    D:\\ComfyUI-aki-v1.4\\...\\models\\vae\\vae-ft-mse-840000-ema-pruned.safetensors
该文件是原始 LDM 命名，必须用 `AutoencoderKL.from_single_file(..., config=<本地配置>)`
做键名转换；直接 load_state_dict 会键名不匹配（曾实测 PSNR 掉到 7dB）。

注意：本模块依赖 diffusers/safetensors，只有 **ComfyUI 的 python** 装了：
    D:\\ComfyUI-aki-v1.4\\ComfyUI-aki-v1.4\\python\\python.exe
"""

from __future__ import annotations

import json
import os

import torch

VAE_PATH = os.environ.get(
    "PI_VAE_PATH",
    r"D:\ComfyUI-aki-v1.4\ComfyUI-aki-v1.4\models\vae\vae-ft-mse-840000-ema-pruned.safetensors")
CFG_PATH = os.environ.get("PI_VAE_CFG", r"D:\Pi\configs\vae_sd15.json")

VAE_CONFIG = dict(
    _class_name="AutoencoderKL", in_channels=3, out_channels=3,
    down_block_types=["DownEncoderBlock2D"] * 4,
    up_block_types=["UpDecoderBlock2D"] * 4,
    block_out_channels=[128, 256, 512, 512], layers_per_block=2,
    latent_channels=4, norm_num_groups=32, sample_size=512,
    scaling_factor=0.18215,
)


def load_sd_vae(device: str = "cuda"):
    """返回冻结的 AutoencoderKL（eval、requires_grad=False）及其 scaling_factor。

    优先用本地单文件 safetensors（from_single_file + 本地 config 做键名转换）；
    若本地文件不存在，则用环境变量 PI_VAE_HF（默认 HF 仓库）在线加载。
    """
    from diffusers import AutoencoderKL
    if os.path.exists(VAE_PATH):
        os.makedirs(os.path.dirname(CFG_PATH), exist_ok=True)
        if not os.path.exists(CFG_PATH):
            with open(CFG_PATH, "w", encoding="utf-8") as f:
                json.dump(VAE_CONFIG, f, ensure_ascii=False, indent=2)
        vae = AutoencoderKL.from_single_file(VAE_PATH, config=CFG_PATH)
    else:
        hf = os.environ.get("PI_VAE_HF", "stabilityai/sd-vae-ft-mse")
        vae = AutoencoderKL.from_pretrained(hf)
    vae = vae.to(device).eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    return vae, float(vae.config.scaling_factor)
