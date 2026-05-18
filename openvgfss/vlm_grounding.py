"""LLaVA-1.5-7B wrapper used for Tier-1 (semantic) grounding.

Memory note: the LLaVA model is too large to co-load with SAM/CLIP on a T4.
This module is therefore designed to be used in a *separate* offline stage
(see `scripts/build_llava_cache.py`); inference time only reads the cached
JSON it produces.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from . import _torch_compat  # noqa: F401  (must run before sam3 anywhere)

import torch
from PIL import Image


LLAVA_MODEL_ID = "llava-hf/llava-1.5-7b-hf"


@dataclass
class GroundingResult:
    cls: str
    present: bool
    raw_text: str
    location_hint: Optional[str] = None  # free-form, e.g. "upper-left, near the building"


class LlavaVLMGrounder:
    """Encapsulates a single LLaVA-1.5-7B instance and the per-(image, class)
    grounding queries we need. Use as a context manager so the model is
    released cleanly after the offline pass."""

    def __init__(self, model_id: str = LLAVA_MODEL_ID, device: str = "cuda",
                 dtype: torch.dtype = torch.float16):
        from transformers import (
            LlamaTokenizer, CLIPImageProcessor, LlavaProcessor,
            LlavaForConditionalGeneration,
        )
        tokenizer = LlamaTokenizer.from_pretrained(model_id)
        image_processor = CLIPImageProcessor.from_pretrained(model_id)
        self.processor = LlavaProcessor(
            image_processor=image_processor, tokenizer=tokenizer
        )
        self.model = LlavaForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=dtype, low_cpu_mem_usage=True,
            device_map="auto",
        )
        self.model.eval()
        self.dtype = dtype

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        del self.model
        torch.cuda.empty_cache()

    def _generate(self, image: Image.Image, prompt: str, max_new_tokens: int = 24) -> str:
        inputs = self.processor(images=image, text=prompt, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens,
                                      do_sample=False)
        text = self.processor.batch_decode(out, skip_special_tokens=True)[0]
        if "ASSISTANT:" in text:
            text = text.split("ASSISTANT:", 1)[1].strip()
        return text

    def is_present(self, image: Image.Image, class_name: str) -> GroundingResult:
        prompt = (
            f"USER: <image>\nIs there a {class_name} clearly visible in this "
            f"image? Answer with only 'yes' or 'no'.\nASSISTANT:"
        )
        text = self._generate(image, prompt, max_new_tokens=4)
        present = text.strip().lower().startswith("y")
        return GroundingResult(cls=class_name, present=present, raw_text=text)

    def localize(self, image: Image.Image, class_name: str) -> GroundingResult:
        """Two-step grounding: presence first, then a short location hint
        only if present (saves LLaVA forwards on negatives)."""
        pres = self.is_present(image, class_name)
        if not pres.present:
            return pres
        prompt = (
            f"USER: <image>\nIn one short phrase, where is the {class_name} "
            f"in the image? Use directions like 'upper-left', 'center', "
            f"'lower-right'.\nASSISTANT:"
        )
        hint = self._generate(image, prompt, max_new_tokens=12)
        pres.location_hint = hint.strip()
        return pres

    def ground_many(self, image: Image.Image, class_names: Sequence[str],
                    *, with_location: bool = False) -> Dict[str, GroundingResult]:
        """Ground multiple classes for one image. Returns ordered dict-like."""
        out: Dict[str, GroundingResult] = {}
        for c in class_names:
            r = self.localize(image, c) if with_location else self.is_present(image, c)
            out[c] = r
        return out


# ---------------------------------------------------------------------------
# Cache I/O — JSON-on-disk, one file per image. Read at inference time.
# ---------------------------------------------------------------------------

def cache_path_for(cache_root: Path, split: str, image_id: str) -> Path:
    return Path(cache_root) / split / f"{image_id}.json"


def save_grounding(cache_root: Path, split: str, image_id: str,
                   results: Dict[str, GroundingResult]) -> Path:
    p = cache_path_for(cache_root, split, image_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "image_id": image_id,
        "split": split,
        "ts": time.time(),
        "grounding": {
            c: {
                "present": r.present,
                "raw_text": r.raw_text,
                "location_hint": r.location_hint,
            }
            for c, r in results.items()
        },
    }
    p.write_text(json.dumps(payload, indent=2))
    return p


def load_grounding(cache_root: Path, split: str,
                   image_id: str) -> Optional[Dict[str, GroundingResult]]:
    p = cache_path_for(cache_root, split, image_id)
    if not p.exists():
        return None
    payload = json.loads(p.read_text())
    return {
        c: GroundingResult(
            cls=c,
            present=v["present"],
            raw_text=v["raw_text"],
            location_hint=v.get("location_hint"),
        )
        for c, v in payload["grounding"].items()
    }
