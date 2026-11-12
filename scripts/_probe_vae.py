import inspect
import safetensors.torch as st
from diffusers import AutoencoderKL

p = r"D:\ComfyUI-aki-v1.4\ComfyUI-aki-v1.4\models\vae\vae-ft-mse-840000-ema-pruned.safetensors"
sd = st.load_file(p)
keys = list(sd.keys())
print("n_keys", len(keys))
print("first keys:", keys[:6])
print("has first_stage_model prefix:", any(k.startswith("first_stage_model.") for k in keys))
print("from_single_file signature:", inspect.signature(AutoencoderKL.from_single_file))
