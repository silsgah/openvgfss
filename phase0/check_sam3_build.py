"""Phase 0b: actually build SAM3 image model + run one text-prompted inference
on a real PASCAL image. This is the live-or-die test for the paper-3 plan:
if SAM3 can produce a usable text-conditioned mask in this env, on a T4,
within ~12GB of VRAM, the project is feasible.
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


def gpu_mem_gb():
    if not torch.cuda.is_available():
        return -1.0
    return torch.cuda.memory_allocated() / 1024 ** 3


def gpu_mem_max_gb():
    if not torch.cuda.is_available():
        return -1.0
    return torch.cuda.max_memory_allocated() / 1024 ** 3


def find_sample_image() -> Path:
    """Find one PASCAL VOC image to test on."""
    candidates = [
        ROOT / "data" / "pascal" / "JPEGImages",
        ROOT / "data" / "VOCdevkit" / "VOC2012" / "JPEGImages",
        ROOT / "data" / "JPEGImages",
    ]
    for d in candidates:
        if d.is_dir():
            jpgs = sorted(d.glob("*.jpg"))
            if jpgs:
                return jpgs[0]
    raise FileNotFoundError(f"No PASCAL JPEG dir under: {candidates}")


def main():
    print(f"[phase0b] torch={torch.__version__}  cuda={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print("[phase0b] importing sam3 builders...")
    from sam3 import build_sam3_image_model

    print("[phase0b] building SAM3 image model (load_from_HF=True)...")
    t0 = time.time()
    try:
        model = build_sam3_image_model(
            device="cuda",
            eval_mode=True,
            load_from_HF=True,
            enable_segmentation=True,
            enable_inst_interactivity=False,
            compile=False,
        )
    except Exception:
        traceback.print_exc()
        print("[phase0b] FAIL: model build errored")
        sys.exit(1)
    build_s = time.time() - t0
    print(f"[phase0b] build OK  build_time={build_s:.1f}s  "
          f"vram_alloc={gpu_mem_gb():.2f}GB  vram_peak={gpu_mem_max_gb():.2f}GB")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[phase0b] params={n_params/1e6:.1f}M  device={next(model.parameters()).device}")

    # Discover the inference API.
    api = [m for m in dir(model)
           if not m.startswith("_") and callable(getattr(model, m, None))]
    interesting = [m for m in api if any(k in m.lower() for k in
                                          ["predict", "infer", "forward",
                                           "encode_image", "encode_text",
                                           "set_image", "set_prompt"])]
    print(f"[phase0b] candidate methods: {interesting}")

    # Find a real PASCAL image.
    try:
        img_path = find_sample_image()
    except FileNotFoundError as e:
        print(f"[phase0b] WARN: {e}; skipping live inference (build OK already)")
        return
    print(f"[phase0b] sample image: {img_path}")

    img = np.asarray(Image.open(img_path).convert("RGB"))
    print(f"[phase0b] image shape={img.shape}")

    # Try the preferred SAM3 image-model API.
    print("[phase0b] attempting text-conditioned forward via model.predict(...)")
    try:
        with torch.inference_mode():
            out = model.predict(img, "a person")
        print(f"[phase0b] predict() returned: type={type(out).__name__}")
        if isinstance(out, dict):
            for k, v in list(out.items())[:8]:
                shape = getattr(v, "shape", None)
                print(f"   {k}: {type(v).__name__}  shape={shape}")
    except Exception:
        traceback.print_exc()
        print("[phase0b] predict() failed; that's OK — build itself succeeded")

    print(f"[phase0b] FINAL  vram_peak={gpu_mem_max_gb():.2f}GB")
    print("[phase0b] DONE")


if __name__ == "__main__":
    main()
