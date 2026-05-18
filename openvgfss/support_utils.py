"""K-shot support → CLIP visual centroid per novel class.

The strict GFSS protocol provides K support images + masks per novel class.
These let us anchor Tier-1 with a *visual* prior on top of the open-vocab
text prompt. For each novel class we crop the support images to the
foreground bbox, mask out the background, and average the CLIP image
embeddings across K shots to get one L2-normalized centroid per class.

Tier-1 then fuses cosine(region, text) and cosine(region, support_centroid)
when ranking SAM proposals.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .clip_scoring import CLIPScorer


def _denormalize_to_uint8(spprt_imgs: torch.Tensor,
                          mean: Sequence[float],
                          std: Sequence[float]) -> np.ndarray:
    """Reverse the loader's mean/std normalization, returning [N, H, W, 3] uint8."""
    device = spprt_imgs.device
    mean_t = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device).view(1, 3, 1, 1)
    rgb = (spprt_imgs * std_t + mean_t).clamp(0.0, 1.0) * 255.0
    return rgb.byte().permute(0, 2, 3, 1).cpu().numpy()


def build_support_centroids(spprt_imgs: torch.Tensor,
                            s_label_original: torch.Tensor,
                            novel_class_ids: Sequence[int],
                            base_class_ids: Sequence[int],
                            class_id_to_name: Dict[int, str],
                            mean: Sequence[float],
                            std: Sequence[float],
                            clip: CLIPScorer,
                            *,
                            min_pixels: int = 50,
                            ) -> Dict[str, np.ndarray]:
    """Compute one L2-normalized CLIP centroid per novel class.

    Args:
        spprt_imgs: [num_novel * shot, 3, H, W] preprocessed support tensors.
        s_label_original: [num_novel * shot, H, W] in the loader's REMAPPED
            scheme (`{0=bg, 1..len(base)=base, 1+len(base)..len(base)+len(novel)=novel,
            255=ignore}`). Despite the "_original" name, this is *not* raw
            PASCAL ids — see `dataset.py:adjust_label` (it just keeps base
            class labels visible vs zeroed-out in `s_label`).
        novel_class_ids: e.g. [1, 2, 3, 4, 5] for split 0 (raw PASCAL ids;
            used only to map back to canonical class names).
        base_class_ids: required to compute the remapped novel offset
            `1 + len(base_class_ids) + ni`.
        class_id_to_name: PASCAL id → canonical class name (e.g. "airplane").
        mean, std: image normalization stats from `args.mean / args.std`.
        clip: a `CLIPScorer` instance.
        min_pixels: skip a support shot if fewer foreground pixels.

    Returns:
        dict[class_name → np.ndarray (D,) float32 L2-normalized].
        Classes with no usable support are omitted.
    """
    if spprt_imgs.numel() == 0:
        return {}
    n_imgs = spprt_imgs.shape[0]
    n_novel = len(novel_class_ids)
    n_base = len(base_class_ids)
    shot = n_imgs // n_novel
    if shot * n_novel != n_imgs:
        raise ValueError(
            f"support tensor size {n_imgs} not divisible by num_novel {n_novel}"
        )

    rgb_uint8 = _denormalize_to_uint8(spprt_imgs, mean, std)  # [N, H, W, 3]
    s_label_np = s_label_original.cpu().numpy()              # [N, H, W]

    centroids: Dict[str, np.ndarray] = {}
    for ni, cls_id in enumerate(novel_class_ids):
        # The novel class's pixels in the *remapped* support label.
        remapped_idx = 1 + n_base + ni
        embeds: List[torch.Tensor] = []
        for k in range(shot):
            idx = ni * shot + k
            mask = s_label_np[idx] == remapped_idx
            if mask.sum() < min_pixels:
                continue
            emb = clip.encode_regions(rgb_uint8[idx], [mask])  # (1, D)
            if emb.numel() == 0:
                continue
            embeds.append(emb[0])
        if not embeds:
            continue
        centroid = torch.stack(embeds, dim=0).mean(dim=0)
        centroid = F.normalize(centroid, dim=0)
        cls_name = class_id_to_name.get(int(cls_id))
        if cls_name is None:
            continue
        centroids[cls_name] = centroid.detach().cpu().numpy().astype(np.float32)
    return centroids
