"""本地图像打标：用 BLIP-large 对古风图片逐图生成 caption。
按 manifest['paths'] 原始顺序输出，保证与 latents.npy / caps.json 对齐。
用法： python caption_blip.py --limit 3   冒烟； python caption_blip.py  全量
"""
import argparse, json, os, time
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=r"D:\Pi\runs\real\guofeng2430\manifest.json")
    ap.add_argument("--out", default=r"D:\Pi\runs\real\guofeng2430\caps_v2.json")
    ap.add_argument("--model", default="Salesforce/blip-image-captioning-large")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_new_tokens", type=int, default=48)
    ap.add_argument("--suffix", default=", traditional Chinese guofeng style, intricate hanfu, highly detailed")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    proc = BlipProcessor.from_pretrained(args.model)
    model = BlipForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.float16 if dev == "cuda" else torch.float32
    ).to(dev).eval()
    print(f"[load] {args.model} on {dev} in {time.time()-t0:.1f}s", flush=True)

    man = json.load(open(args.manifest, encoding="utf-8"))
    paths = man["paths"]
    if args.limit > 0:
        paths = paths[: args.limit]

    caps, miss = [], 0
    t0 = time.time()
    for i, p in enumerate(paths):
        if not os.path.exists(p):
            caps.append("a traditional Chinese guofeng illustration")
            miss += 1
            continue
        img = Image.open(p).convert("RGB")
        inputs = proc(images=img, return_tensors="pt").to(dev)
        if dev == "cuda":
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, num_beams=5, do_sample=False)
        cap = proc.decode(out[0], skip_special_tokens=True).strip()
        caps.append(cap + args.suffix)
        if (i + 1) % 25 == 0 or i < 3:
            el = time.time() - t0
            print(f"[{i+1}/{len(paths)}] {el:.0f}s {(i+1)/max(el,1e-9):.2f} img/s | {cap[:90]}", flush=True)

    if args.limit == 0:
        json.dump(caps, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"[done] {len(caps)} captions -> {args.out} (missing={miss}) {time.time()-t0:.0f}s", flush=True)
    else:
        print(f"[smoke] {len(caps)} caps (not saved):", flush=True)
        for c in caps:
            print("  -", c, flush=True)


if __name__ == "__main__":
    main()
