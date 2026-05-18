"""Phase 0c: verify LLaVA-1.5-7B loads (offline cache) and can ground a class
description in a real PASCAL image. Critical question for the paper plan:
does LLaVA fit on a T4 in fp16, and can we get a usable bbox / yes-no signal
from a single forward pass?
"""
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import openvgfss._torch_compat  # noqa: F401

import torch
import numpy as np
from PIL import Image


MODEL_ID = "llava-hf/llava-1.5-7b-hf"


def vram_gb():
    return torch.cuda.memory_allocated() / 1024 ** 3 if torch.cuda.is_available() else -1.0


def vram_peak_gb():
    return torch.cuda.max_memory_allocated() / 1024 ** 3 if torch.cuda.is_available() else -1.0


def find_sample_image() -> Path:
    candidates = [
        ROOT / "data" / "pascal" / "JPEGImages",
        ROOT / "data" / "VOCdevkit" / "VOC2012" / "JPEGImages",
        ROOT / "data" / "JPEGImages",
        ROOT / "data" / "pascal" / "VOCdevkit" / "VOC2012" / "JPEGImages",
    ]
    for d in candidates:
        if d.is_dir():
            jpgs = sorted(d.glob("*.jpg"))
            if jpgs:
                return jpgs[0]
    raise FileNotFoundError(f"No PASCAL JPEGs under any of {candidates}")


def main():
    print(f"[phase0c] torch={torch.__version__}  cuda={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print(f"[phase0c] loading {MODEL_ID} (fp16)...")
    t0 = time.time()
    try:
        from transformers import (
            LlamaTokenizer, CLIPImageProcessor, LlavaProcessor,
            LlavaForConditionalGeneration,
        )
        # Cached processor_config.json was written by a newer transformers and
        # uses an `image_token` kwarg that LlavaProcessor in 4.37.0 doesn't
        # accept. Build the processor by hand from its two components so we
        # don't touch the cached file.
        tokenizer = LlamaTokenizer.from_pretrained(MODEL_ID)
        image_processor = CLIPImageProcessor.from_pretrained(MODEL_ID)
        processor = LlavaProcessor(
            image_processor=image_processor, tokenizer=tokenizer
        )
        model = LlavaForConditionalGeneration.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            device_map="auto",
        )
        model.eval()
    except Exception:
        traceback.print_exc()
        print("[phase0c] FAIL: model load errored")
        sys.exit(1)
    print(f"[phase0c] load OK  load_time={time.time()-t0:.1f}s  "
          f"vram_alloc={vram_gb():.2f}GB  vram_peak={vram_peak_gb():.2f}GB")

    # Find a sample.
    try:
        img_path = find_sample_image()
    except FileNotFoundError as e:
        print(f"[phase0c] WARN: {e}; load itself succeeded")
        return
    print(f"[phase0c] sample image: {img_path}")

    img = Image.open(img_path).convert("RGB")
    print(f"[phase0c] image size={img.size}")

    # Two grounding probes per image:
    #  1) presence question — "Is there a <class>? answer yes/no"
    #  2) localization     — "If a <class> is present, give a bounding box [x1,y1,x2,y2] normalized to [0,1]"
    candidate_classes = ["aeroplane", "bicycle", "bird", "boat", "bottle",
                         "person", "dog", "cat"]

    for cls in candidate_classes[:3]:  # keep this Phase-0 fast
        prompt = (
            f"USER: <image>\nIs there a {cls} in this image? "
            f"Answer with only 'yes' or 'no'.\nASSISTANT:"
        )
        t0 = time.time()
        with torch.inference_mode():
            inputs = processor(images=img, text=prompt, return_tensors="pt").to(
                model.device, dtype=torch.float16 if model.dtype == torch.float16 else None
            )
            # Cast pixel_values to fp16 explicitly (input_ids must stay long).
            if "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].half()
            out_ids = model.generate(**inputs, max_new_tokens=8, do_sample=False)
        text = processor.batch_decode(out_ids, skip_special_tokens=True)[0]
        # Trim the prompt echo.
        if "ASSISTANT:" in text:
            text = text.split("ASSISTANT:", 1)[1].strip()
        print(f"[phase0c] q='is {cls}?'  -> {text!r}   ({time.time()-t0:.2f}s)")

    print(f"[phase0c] FINAL  vram_peak={vram_peak_gb():.2f}GB")
    print("[phase0c] DONE")


if __name__ == "__main__":
    main()
