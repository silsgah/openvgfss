"""CLIP-based scoring for both Tier-1 region ranking and Tier-2 patch-level
boundary refinement. Single CLIP-ViT-B/16 instance is shared.

Two primary functions used by the pipeline:
  - `score_regions(image, regions, texts)`: per-region cosine sims, used to
    rank SAM auto-masks against candidate class descriptions.
  - `dense_patch_heatmap(image, text)`: a coarse (H/16, W/16) similarity map
    obtained by sliding the CLIP image tower over patches; used to derive
    bounding boxes when LLaVA only provides a yes/no presence signal.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from . import _torch_compat  # noqa: F401

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


CLIP_ID_DEFAULT = "openai/clip-vit-base-patch16"


class CLIPScorer:
    def __init__(self, model_id: str = CLIP_ID_DEFAULT, device: str = "cuda",
                 dtype: torch.dtype = torch.float16):
        from transformers import CLIPModel, CLIPProcessor
        self.proc = CLIPProcessor.from_pretrained(model_id)
        self.model = CLIPModel.from_pretrained(
            model_id, torch_dtype=dtype
        ).to(device).eval()
        self.dtype = dtype
        self.device = device
        self._text_cache: Dict[str, torch.Tensor] = {}

    # ---- text embedding -----------------------------------------------------
    @torch.inference_mode()
    def encode_text(self, texts: Sequence[str]) -> torch.Tensor:
        """L2-normalized text embeddings (N, D). Cached by prompt string."""
        missing = [t for t in texts if t not in self._text_cache]
        if missing:
            inp = self.proc(text=missing, return_tensors="pt", padding=True).to(self.device)
            with torch.autocast("cuda", dtype=self.dtype):
                feats = self.model.get_text_features(**inp)
            feats = F.normalize(feats, dim=-1)
            for t, f in zip(missing, feats):
                self._text_cache[t] = f
        return torch.stack([self._text_cache[t] for t in texts])

    # ---- region embedding ---------------------------------------------------
    @torch.inference_mode()
    def encode_regions(self, image: np.ndarray, regions: List[np.ndarray],
                       *, mask_background: bool = True) -> torch.Tensor:
        """L2-normalized CLIP image embeddings for each region (boolean mask
        over `image`). Crops a tight bbox per region; if mask_background is
        True, pixels outside the mask are zeroed within that bbox so CLIP
        sees the object on a black background. Returns shape (N_regions, D).
        """
        if not regions:
            return torch.zeros((0, self.model.config.projection_dim),
                               device=self.device, dtype=torch.float32)
        crops: List[Image.Image] = []
        for r in regions:
            ys, xs = np.where(r)
            if len(xs) == 0:
                crops.append(Image.new("RGB", (16, 16)))
                continue
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())
            patch = image[y0:y1 + 1, x0:x1 + 1].copy()
            if mask_background:
                sub = r[y0:y1 + 1, x0:x1 + 1]
                patch[~sub] = 0
            crops.append(Image.fromarray(patch))
        inp = self.proc(images=crops, return_tensors="pt").to(self.device)
        with torch.autocast("cuda", dtype=self.dtype):
            feats = self.model.get_image_features(**inp)
        return F.normalize(feats.float(), dim=-1)

    # ---- region scoring (Tier-1 / Tier-2 ranking) ---------------------------
    @torch.inference_mode()
    def score_regions(self, image: np.ndarray, regions: List[np.ndarray],
                      texts: Sequence[str]) -> np.ndarray:
        """Per-region × per-text cosine sims. (N_regions, N_texts)."""
        if not regions:
            return np.zeros((0, len(texts)), dtype=np.float32)
        img_feats = self.encode_regions(image, regions)        # (N, D) float
        text_feats = self.encode_text(list(texts))              # (C, D) half
        text_feats = text_feats.to(img_feats.dtype)
        return (img_feats @ text_feats.T).float().cpu().numpy()

    # ---- dense heatmap (used to derive bbox from yes/no LLaVA presence) -----
    @torch.inference_mode()
    def dense_patch_heatmap(self, image: np.ndarray, text: str,
                            tile: int = 224, stride: int = 112) -> np.ndarray:
        """Sliding-window CLIP scoring at `tile` resolution with `stride` step.
        Returns a normalized similarity map at the original (H, W). Slow but
        agnostic — fine for offline preproc; a token-level cosine map would be
        faster (TODO when we wire CLIP-DINOiser-style attention)."""
        H, W = image.shape[:2]
        text_feat = self.encode_text([text])  # (1, D)
        scores = np.zeros((H, W), dtype=np.float32)
        counts = np.zeros((H, W), dtype=np.float32)
        coords = []
        crops: List[Image.Image] = []
        for y in range(0, max(1, H - tile + 1), stride):
            for x in range(0, max(1, W - tile + 1), stride):
                y2, x2 = min(y + tile, H), min(x + tile, W)
                crops.append(Image.fromarray(image[y:y2, x:x2]))
                coords.append((y, y2, x, x2))
        if not crops:
            crops = [Image.fromarray(image)]
            coords = [(0, H, 0, W)]
        inp = self.proc(images=crops, return_tensors="pt").to(self.device)
        with torch.autocast("cuda", dtype=self.dtype):
            img_feats = self.model.get_image_features(**inp)
        img_feats = F.normalize(img_feats, dim=-1)
        sims = (img_feats @ text_feat.T).squeeze(-1).float().cpu().numpy()
        for s, (y, y2, x, x2) in zip(sims, coords):
            scores[y:y2, x:x2] += s
            counts[y:y2, x:x2] += 1.0
        scores /= np.maximum(counts, 1.0)
        return scores

    @staticmethod
    def heatmap_to_box(heatmap: np.ndarray, *,
                       quantile: float = 0.92) -> Optional[Tuple[int, int, int, int]]:
        """Threshold a CLIP similarity heatmap and return a single bbox of the
        largest connected high-score region. None if nothing above threshold."""
        thr = float(np.quantile(heatmap, quantile))
        m = heatmap >= thr
        if m.sum() == 0:
            return None
        ys, xs = np.where(m)
        return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
