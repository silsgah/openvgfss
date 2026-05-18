"""Phase 0d: confirm SAM1 ViT-B loads with the existing weights and produces a
mask from a box prompt. Co-loaded with CLIP-ViT-B/16 (Tier-2 backbone) so we
verify both fit alongside each other (~1 GB total)."""
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import openvgfss._torch_compat  # noqa: F401

import numpy as np
import torch
from PIL import Image


SAM_CKPT_CANDIDATES = [
    ROOT / "exp" / "sam" / "sam_vit_b.pth",
    ROOT.parent / "dinov2-m2former" / "sam_vit_b_01ec64.pth",
]


def vram_gb():
    return torch.cuda.memory_allocated() / 1024 ** 3 if torch.cuda.is_available() else -1.0


def main():
    print(f"[phase0d] torch={torch.__version__}  cuda={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    sam_ckpt = next((p for p in SAM_CKPT_CANDIDATES if p.exists()), None)
    if sam_ckpt is None:
        print(f"[phase0d] FAIL: no SAM1 checkpoint at {SAM_CKPT_CANDIDATES}")
        sys.exit(1)
    print(f"[phase0d] SAM1 ckpt: {sam_ckpt} ({sam_ckpt.stat().st_size/1e6:.1f}MB)")

    print("[phase0d] loading SAM1...")
    t0 = time.time()
    try:
        from segment_anything import sam_model_registry, SamPredictor
        sam = sam_model_registry["vit_b"](checkpoint=str(sam_ckpt))
        sam.to("cuda")
        predictor = SamPredictor(sam)
    except Exception:
        traceback.print_exc()
        sys.exit(1)
    print(f"[phase0d] SAM1 loaded in {time.time()-t0:.1f}s  vram={vram_gb():.2f}GB")

    print("[phase0d] loading CLIP-ViT-B/16...")
    t0 = time.time()
    try:
        from transformers import CLIPModel, CLIPProcessor
        clip_id = "openai/clip-vit-base-patch16"
        clip_model = CLIPModel.from_pretrained(clip_id, torch_dtype=torch.float16).to("cuda").eval()
        clip_proc = CLIPProcessor.from_pretrained(clip_id)
    except Exception:
        traceback.print_exc()
        sys.exit(1)
    print(f"[phase0d] CLIP loaded in {time.time()-t0:.1f}s  vram={vram_gb():.2f}GB")

    # Run one bbox-prompted SAM mask on a real PASCAL image.
    img_path = next(iter(sorted((ROOT / "data" / "pascal" / "JPEGImages").glob("*.jpg"))))
    img = np.asarray(Image.open(img_path).convert("RGB"))
    print(f"[phase0d] image: {img_path.name}  shape={img.shape}")

    predictor.set_image(img)
    H, W = img.shape[:2]
    box = np.array([W * 0.2, H * 0.2, W * 0.8, H * 0.8])  # central 60% box
    masks, scores, _ = predictor.predict(box=box, multimask_output=True)
    print(f"[phase0d] SAM masks={masks.shape} scores={scores.tolist()}")

    # Run one CLIP image+text similarity (tier 2 sanity).
    with torch.inference_mode():
        inputs = clip_proc(
            text=["a photo of a person", "a photo of a dog", "a photo of a car"],
            images=Image.fromarray(img),
            return_tensors="pt", padding=True
        ).to("cuda")
        # text/image tower fp16-safe via autocast
        with torch.autocast("cuda", dtype=torch.float16):
            out = clip_model(**inputs)
        sims = out.logits_per_image.softmax(-1).cpu().numpy().tolist()
    print(f"[phase0d] CLIP softmax(image vs [person, dog, car]) = {sims}")

    print(f"[phase0d] FINAL vram={vram_gb():.2f}GB peak={torch.cuda.max_memory_allocated()/1e9:.2f}GB")
    print("[phase0d] SUCCESS")


if __name__ == "__main__":
    main()
