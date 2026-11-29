from huggingface_hub import snapshot_download

p = snapshot_download("openai/clip-vit-large-patch14")
print("CLIP_OK", p, flush=True)
