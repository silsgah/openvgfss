"""Tier-2 geometric refinement — boundary-band-only SAM polish.

Direct port of `refine_probas_with_sam` from
`dinov2-m2former-npgfss/src/test_dinov2_ipmt_sam.py` (Stage 2 of theirs;
their Stage 1 prototype-consistency filter is skipped here because we don't
yet consume K-shot support to build prototypes — once that lands, the
filter slots in cleanly above the band update).

The refinement principle: for each class's coarse mask, compute a narrow
boundary band (±δ px around the contour). Run SAM with a centroid point +
tight box prompt, then *only* trust SAM's prediction inside that band.
High-confidence interiors are never overwritten — preventing SAM from
hallucinating away well-localized predictions. Outside the band, SAM may
ADD pixels but only adjacent to the existing mask.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from .sam_backend import SAMBackend


def boundary_band(mask: np.ndarray, delta: int = 5) -> np.ndarray:
    """Boolean ring of width ±δ around the mask contour.
    band = dilate(mask) XOR erode(mask). Interior pixels are excluded."""
    if mask.sum() == 0:
        return np.zeros_like(mask, dtype=bool)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * delta + 1, 2 * delta + 1)
    )
    m_u8 = mask.astype(np.uint8)
    dilated = cv2.dilate(m_u8, kernel, iterations=1).astype(bool)
    eroded = cv2.erode(m_u8, kernel, iterations=1).astype(bool)
    return dilated ^ eroded


def select_point(coarse_mask: np.ndarray,
                 mode: str = "interior_centroid") -> Tuple[int, int]:
    """Return (cy, cx) for a SAM point prompt anchored inside the mask.
    Modes:
      - 'centroid'           : raw arithmetic mean (may fall outside concave shapes)
      - 'random_interior'    : a uniformly random in-mask pixel
      - 'interior_centroid'  : nearest in-mask pixel to the centroid
    """
    ys, xs = np.where(coarse_mask)
    if len(ys) == 0:
        return (0, 0)
    if mode == "centroid":
        return int(ys.mean()), int(xs.mean())
    if mode == "random_interior":
        idx = np.random.randint(len(ys))
        return int(ys[idx]), int(xs[idx])
    if mode == "interior_centroid":
        cy_raw, cx_raw = ys.mean(), xs.mean()
        d = (ys - cy_raw) ** 2 + (xs - cx_raw) ** 2
        i = int(d.argmin())
        return int(ys[i]), int(xs[i])
    raise ValueError(f"unknown point mode: {mode!r}")


def refine_class_mask(image: np.ndarray,
                      coarse_mask: np.ndarray,
                      sam: SAMBackend,
                      *,
                      second_best_mask: Optional[np.ndarray] = None,
                      min_pixels: int = 50,
                      box_margin: int = 8,
                      boundary_delta: int = 5,
                      overlap_thresh: float = 0.3,
                      point_mode: str = "interior_centroid",
                      ) -> np.ndarray:
    """Refine one class's coarse mask by boundary-band SAM update.

    Args:
        image:           (H, W, 3) RGB uint8 — pre-set on `sam` via set_image
        coarse_mask:     (H, W) bool — Tier-1 prediction for this class
        sam:             a SAMBackend whose .set_image() was already called
        second_best_mask: optional (H, W) bool of the runner-up class for
                          this image, used to fill band pixels SAM rejects.
                          If None, rejected band pixels go to background.
        min_pixels:      skip refinement if coarse mask is smaller than this
        box_margin:      pixels of slack around the bbox sent to SAM
        boundary_delta:  half-width of the band SAM is allowed to modify
        overlap_thresh:  reject SAM's mask if it covers < this fraction of the coarse
        point_mode:      see `select_point`

    Returns:
        refined_mask: (H, W) bool — coarse_mask with band-only SAM update.
    """
    H, W = coarse_mask.shape
    n_pix = int(coarse_mask.sum())
    if n_pix < min_pixels:
        return coarse_mask

    # 1. Build prompts.
    cy, cx = select_point(coarse_mask, mode=point_mode)
    ys, xs = np.where(coarse_mask)
    y1 = max(0, int(ys.min()) - box_margin)
    y2 = min(H - 1, int(ys.max()) + box_margin)
    x1 = max(0, int(xs.min()) - box_margin)
    x2 = min(W - 1, int(xs.max()) + box_margin)

    # 2. Ask SAM for candidate masks under this combined prompt.
    try:
        cands = sam.predict_points(
            point_coords=np.array([[cx, cy]], dtype=np.float32),
            point_labels=np.array([1], dtype=np.int32),
            multimask_output=True,
        )
    except Exception:
        return coarse_mask
    if not cands:
        return coarse_mask
    # Also try with box prompt if available; pick whichever has best score.
    try:
        box_cands = sam.predict_box(
            np.array([x1, y1, x2, y2], dtype=np.float32),
            multimask_output=True,
        )
        cands = cands + box_cands
    except Exception:
        pass

    cands.sort(key=lambda c: -c.score)
    sam_mask = cands[0].mask

    # 3. Validate: SAM must substantially overlap the coarse prediction.
    overlap = (sam_mask & coarse_mask).sum() / max(n_pix, 1)
    if overlap < overlap_thresh:
        return coarse_mask

    # 4. Boundary-band update.
    band = boundary_band(coarse_mask, delta=boundary_delta)
    refined = coarse_mask.copy()

    # Inside the band: trust SAM. Pixels SAM keeps stay foreground; pixels
    # SAM rejects fall to second_best (if known) or background.
    band_keep = band & sam_mask
    band_drop = band & (~sam_mask) & coarse_mask
    refined[band_keep] = True
    if second_best_mask is not None:
        # Where SAM drops a pixel and the runner-up class wants it, leave the
        # runner-up to claim it later. Here we just unset.
        refined[band_drop] = False
    else:
        refined[band_drop] = False

    # Outside the band: SAM may ADD pixels, but only those adjacent to the
    # existing coarse mask (prevents SAM from injecting disconnected blobs).
    outside = ~band
    expansion = outside & sam_mask & (~coarse_mask)
    if expansion.any():
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        dilated = cv2.dilate(coarse_mask.astype(np.uint8), kernel,
                             iterations=1).astype(bool)
        adj = expansion & dilated
        refined[adj] = True

    return refined


def refine_per_class_masks(image: np.ndarray,
                           per_class_masks: Dict[str, np.ndarray],
                           per_class_scores: Dict[str, float],
                           sam: SAMBackend,
                           **kwargs) -> Dict[str, np.ndarray]:
    """Apply `refine_class_mask` to each class. Larger predicted areas are
    refined first (consistent with Syn4Seg-style ordering)."""
    if not per_class_masks:
        return per_class_masks
    sam.set_image(image)
    try:
        ordered = sorted(per_class_masks.keys(),
                         key=lambda c: -int(per_class_masks[c].sum()))
        # Build a per-class "second best" mask for band-rejection fallback:
        # the union of every other class's mask (so a pixel rejected by SAM
        # for class A but claimed by another class can fall to that class
        # later via score-based arbitration).
        all_others = {
            c: np.zeros_like(next(iter(per_class_masks.values())))
            for c in ordered
        }
        for c in ordered:
            for c2 in ordered:
                if c2 == c:
                    continue
                all_others[c] |= per_class_masks[c2]
        refined: Dict[str, np.ndarray] = {}
        for c in ordered:
            refined[c] = refine_class_mask(
                image, per_class_masks[c], sam,
                second_best_mask=all_others[c], **kwargs
            )
    finally:
        sam.reset()
    return refined
