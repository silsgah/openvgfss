"""Spatial-concat exemplar prompting for SAM3.

For a novel class with K support images + masks, paste the query image and
the K supports side-by-side in one canvas, then run SAM3 PCS (text concept)
with the bare class name on the canvas. SAM3 returns instances on both
the query and support halves; we keep only the instances whose centroid
falls in the query region and resize their masks back to the query frame.

Why this can beat raw text-prompt on the query alone: the support side
visually anchors the concept (especially helpful for PASCAL classes SAM3
mis-grounds from text alone — e.g. cat, bird, bicycle, chair). SAM3 has no
native exemplar-mask prompt so canvas + text is the closest reliable
signal we can build with the official processor API.

Layout
------
    +-----------------+--------+
    |                 | sup 0  |
    |     query       +--------+
    |   (Q_h × Q_w)   | sup 1  |
    |                 +--------+
    |                 |  ...   |
    +-----------------+--------+

`Q_w / canvas_W = query_frac` (default 0.5). Supports are stacked along the
right column, each at `canvas_H / K` tall. Both halves are resized to fit
their slot (no letterboxing — SAM3 handles aspect ratio internally).

Output masks are extracted from the query slot and bilinear-resized back
to the original query resolution.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class CanvasLayout:
    canvas_h: int
    canvas_w: int
    q_h: int
    q_w: int          # query slot occupies (0:q_h, 0:q_w)
    sup_h: int        # each support slot height
    sup_w: int        # each support slot width (column on the right)
    n_supports: int


def build_canvas(query_rgb: np.ndarray,
                 support_rgbs: Sequence[np.ndarray],
                 support_masks: Optional[Sequence[np.ndarray]] = None,
                 *,
                 canvas_h: int = 1024,
                 canvas_w: int = 2048,
                 query_frac: float = 0.5,
                 mask_support_bg: bool = True,
                 ) -> Tuple[np.ndarray, CanvasLayout]:
    """Tile query (left) with K supports (right column).

    Args:
        query_rgb: [Hq, Wq, 3] uint8.
        support_rgbs: K supports, each [Hs, Ws, 3] uint8 (already resized to
            the loader's working resolution; we'll resize again to the slot).
        support_masks: optional K bool masks aligned with `support_rgbs`. If
            given and `mask_support_bg` is True, support backgrounds are
            zeroed so SAM3 only sees the foreground concept.
        canvas_h, canvas_w: output canvas size. SAM3 internally resamples to
            its working resolution (1008²) so this is mostly about preserving
            relative spatial layout.
        query_frac: fraction of canvas width assigned to the query.
        mask_support_bg: whether to zero pixels outside the support mask.

    Returns:
        canvas: [canvas_h, canvas_w, 3] uint8.
        layout: CanvasLayout with slot coordinates.
    """
    assert query_rgb.dtype == np.uint8 and query_rgb.ndim == 3
    K = len(support_rgbs)
    assert K >= 1, "need at least one support image"
    if support_masks is not None:
        assert len(support_masks) == K

    q_w = int(round(canvas_w * query_frac))
    q_h = canvas_h
    sup_w = canvas_w - q_w
    sup_h = canvas_h // K

    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

    # Query slot.
    q_resized = cv2.resize(query_rgb, (q_w, q_h), interpolation=cv2.INTER_LINEAR)
    canvas[:q_h, :q_w] = q_resized

    # Support slots (stacked vertically on the right).
    for i, sup in enumerate(support_rgbs):
        if mask_support_bg and support_masks is not None:
            m = support_masks[i].astype(bool)
            sup = sup.copy()
            sup[~m] = 0
        s_resized = cv2.resize(sup, (sup_w, sup_h), interpolation=cv2.INTER_LINEAR)
        y0 = i * sup_h
        y1 = y0 + sup_h
        canvas[y0:y1, q_w:] = s_resized

    layout = CanvasLayout(
        canvas_h=canvas_h, canvas_w=canvas_w,
        q_h=q_h, q_w=q_w, sup_h=sup_h, sup_w=sup_w, n_supports=K,
    )
    return canvas, layout


def _instance_in_query(mask: np.ndarray, layout: CanvasLayout,
                       min_query_overlap: float = 0.5) -> bool:
    """True if the mask has more pixels in the query slot than outside it."""
    in_q = int(mask[:layout.q_h, :layout.q_w].sum())
    total = int(mask.sum())
    if total <= 0:
        return False
    return (in_q / total) >= min_query_overlap


def extract_query_mask(canvas_mask: np.ndarray,
                       layout: CanvasLayout,
                       query_size: Tuple[int, int]) -> np.ndarray:
    """Crop canvas mask to the query slot and resize back to query frame."""
    q_slot = canvas_mask[:layout.q_h, :layout.q_w].astype(np.uint8) * 255
    Hq, Wq = query_size
    out = cv2.resize(q_slot, (Wq, Hq), interpolation=cv2.INTER_NEAREST)
    return out > 127


def segment_via_canvas(sam_backend,
                       query_rgb: np.ndarray,
                       support_rgbs: Sequence[np.ndarray],
                       support_masks: Sequence[np.ndarray],
                       class_name: str,
                       *,
                       score_floor: float = 0.20,
                       canvas_h: int = 1024,
                       canvas_w: int = 2048,
                       query_frac: float = 0.5,
                       mask_support_bg: bool = True,
                       min_query_overlap: float = 0.5,
                       ) -> Tuple[np.ndarray, float]:
    """Run SAM3 PCS (text=class_name) on a query+support canvas.

    Returns:
        query_mask: [Hq, Wq] bool — union of all instances on the query
            side, empty if SAM3 returns nothing above the floor.
        best_score: float — the maximum SAM3 sigmoid-presence score among
            kept instances (0.0 if none).
    """
    if sam_backend.version != "sam3":
        raise RuntimeError(
            "exemplar canvas prompting requires sam_version='sam3'"
        )
    Hq, Wq = query_rgb.shape[:2]

    canvas, layout = build_canvas(
        query_rgb, support_rgbs, support_masks,
        canvas_h=canvas_h, canvas_w=canvas_w, query_frac=query_frac,
        mask_support_bg=mask_support_bg,
    )

    # SAM3 PCS on the canvas. The image must be (re)set fresh for each
    # canvas — the canvas is per-class so we can't cache it.
    sam_backend.set_image(canvas)
    try:
        cands = sam_backend.predict_text_concept(
            class_name, confidence_threshold=score_floor,
        )
    finally:
        sam_backend.reset()

    if not cands:
        return np.zeros((Hq, Wq), dtype=bool), 0.0

    # Keep instances that lie in the query slot — drop the support-side
    # detections (those are just SAM3 re-detecting the support exemplar).
    query_union = np.zeros((Hq, Wq), dtype=bool)
    best_score = 0.0
    for c in cands:
        if c.score < score_floor:
            continue
        if not _instance_in_query(c.mask, layout, min_query_overlap):
            continue
        qm = extract_query_mask(c.mask, layout, (Hq, Wq))
        if not qm.any():
            continue
        query_union |= qm
        if c.score > best_score:
            best_score = float(c.score)

    return query_union, best_score
