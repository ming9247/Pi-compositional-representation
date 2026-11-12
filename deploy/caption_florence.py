"""本地图像打标：用 Florence-2 对古风图片逐图生成真实 caption。
按 manifest['paths'] 的原始顺序输出，保证与 latents.npy / caps.json 对齐。
用法：
  python caption_florence.py --limit 3          # 冒烟
  python caption_florence.py                     # 全量 2430
"""
import argparse, json, os, sys, time
import torch
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer, AutoImageProcessor, Florence2ForConditionalGeneration


def build_processor(model_id):
    """Florence2Config 未被 AutoTokenizer/AutoImageProcessor 映射，直接指定 Bart 分词器 + Florence2 图像处理器。"""
    from transformers import BartTokenizerFast
    from transformers.models.florence2.image_processing_florence2 import Florence2ImageProcessor
    from transformers.models.florence2.processing_florence2 import Florence2Processor
    tok = BartTokenizerFast.from_pretrained(model_id)
    if "<image>" not in tok.get_vocab():
        tok.add_special_tokens({"additional_special_tokens": ["<image>"]})
    tok.image_token = "<image>"
    tok.image_token_id = tok.convert_tokens_to_ids("<image>")
    imgp = Florence2ImageProcessor.from_pretrained(model_id)
    return Florence2Processor(image_processor=imgp, tokenizer=tok)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=r"D:\Pi\runs\real\guofeng2430\manifest.json")
    ap.add_argument("--out", default=r"D:\Pi\runs\real\guofeng2430\caps_v2.json")
    ap.add_argument("--model", default="microsoft/Florence-2-base-ft")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--task", default="<MORE_DETAILED_CAPTION>")
    ap.add_argument("--max_new_tokens", type=int, default=96)
    ap.add_argument("--suffix", default=", traditional Chinese guofeng style, highly detailed")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    proc = build_processor(args.model)
    model = Florence2ForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.float16 if dev == "cuda" else torch.float32
    ).to(dev).eval()
    print(f"[load] {args.model} on {dev} in {time.time()-t0:.1f}s", flush=True)

    man = json.load(open(args.manifest, encoding="utf-8"))
    paths = man["paths"]
    if args.limit > 0:
        paths = paths[: args.limit]

    caps = []
    miss = 0
    t0 = time.time()
    for i, p in enumerate(paths):
        if not os.path.exists(p):
            caps.append("a traditional Chinese guofeng illustration")
            miss += 1
            continue
        img = Image.open(p).convert("RGB")
        inputs = proc(text=args.task, images=img, return_tensors="pt").to(dev)
        if dev == "cuda":
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)
        with torch.no_grad():
            gen = model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=args.max_new_tokens,
                num_beams=3,
                do_sample=False,
            )
        txt = proc.batch_decode(gen, skip_special_tokens=False)[0]
        try:
            parsed = proc.post_process_generation(txt, task=args.task,
                                                   image_size=(img.width, img.height))
            cap = parsed[args.task].strip()
        except Exception:
            cap = txt.replace("<s>", "").replace("</s>", "").replace("<pad>", "").strip()
        caps.append(cap + args.suffix)
        if (i + 1) % 25 == 0 or i < 3:
            el = time.time() - t0
            print(f"[{i+1}/{len(paths)}] {el:.0f}s {(i+1)/max(el,1e-9):.2f} img/s | {cap[:90]}", flush=True)

    if args.limit == 0:
        json.dump(caps, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"[done] {len(caps)} captions -> {args.out}  (missing={miss})  {time.time()-t0:.0f}s", flush=True)
    else:
        print(f"[smoke] {len(caps)} caps (not saved):", flush=True)
        for c in caps:
            print("  -", c, flush=True)

if __name__ == "__main__":
    main()
