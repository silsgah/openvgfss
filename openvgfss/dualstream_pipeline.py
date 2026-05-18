"""Dual-stream GFSS prediction.

  - Base classes  : SAM3 native PCS (text concept) — same as
                    `OpenVGFSSPipeline._tier1_via_sam3_pcs` restricted to
                    `base_classes`. Tier-2 boundary refinement still applies.
  - Novel classes : spatial-concat exemplar prompting on a [query | supports]
                    canvas (`exemplar_concat.segment_via_canvas`). No CLIP
                    centroid rerank.

Conflict resolution: per pixel, take the class with the highest
SAM3-presence score. Base and novel scores are on the same scale (sigmoid
presence over [0,1]) so direct comparison is meaningful.

Output shape mirrors `OpenVGFSSPipeline.predict` so the strict GFSS test
script can consume `pred.label_map` unchanged.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from .exemplar_concat import segment_via_canvas
from .pipeline import OpenVGFSSPipeline, OvgfssPrediction


# Type alias: per-class K-shot supports as (rgb_uint8, fg_mask_bool) pairs.
SupportShots = List[Tuple[np.ndarray, np.ndarray]]


class DualStreamSAM3GFSS:
    """Wraps an `OpenVGFSSPipeline` (configured for SAM3 PCS) for the base
    stream and adds a canvas-based novel stream.

    The wrapped pipeline is reused as-is for base classes — to do that we
    temporarily swap `pipeline.all_classes` to `base_classes` before
    calling its tier-1 path, then restore.

    Usage
    -----
        ds = DualStreamSAM3GFSS(pipeline, novel_classes=novel_names)
        ds.set_novel_supports({cls_name: [(rgb_uint8, mask), ...]})
        pred = ds.predict(query_rgb, image_id)
    """

    def __init__(self, pipeline: OpenVGFSSPipeline,
                 novel_classes: Sequence[str],
                 *,
                 novel_score_floor: float = 0.20,
                 canvas_h: int = 1024,
                 canvas_w: int = 2048,
                 query_frac: float = 0.5,
                 mask_support_bg: bool = True,
                 min_query_overlap: float = 0.5,
                 verbose: bool = False):
        self.pipeline = pipeline
        self.sam = pipeline.sam
        self.base_classes = list(pipeline.base_classes)
        self.novel_classes = list(novel_classes)
        self.all_classes = self.base_classes + self.novel_classes
        self.novel_score_floor = float(novel_score_floor)
        self.canvas_h = int(canvas_h)
        self.canvas_w = int(canvas_w)
        self.query_frac = float(query_frac)
        self.mask_support_bg = bool(mask_support_bg)
        self.min_query_overlap = float(min_query_overlap)
        self.verbose = verbose
        self._novel_supports: Dict[str, SupportShots] = {}

        if self.sam.version != "sam3":
            raise RuntimeError(
                "DualStreamSAM3GFSS requires the wrapped pipeline to use "
                f"SAM3 (got sam_version={self.sam.version!r})."
            )

    # ---- support cache ------------------------------------------------------
    def set_novel_supports(self, supports: Dict[str, SupportShots]) -> None:
        """Cache K-shot novel supports for the current run.

        Keys must be class names matching `self.novel_classes`. Each value
        is a list of (rgb_uint8 [H,W,3], mask_bool [H,W]) pairs.
        """
        self._novel_supports = {}
        for cls, shots in supports.items():
            if cls not in self.novel_classes:
                continue
            kept: SupportShots = []
            for rgb, mask in shots:
                rgb = np.asarray(rgb)
                mask = np.asarray(mask).astype(bool)
                if rgb.dtype != np.uint8:
                    rgb = rgb.astype(np.uint8)
                if mask.shape != rgb.shape[:2]:
                    continue
                if int(mask.sum()) < 50:  # near-empty support is useless
                    continue
                kept.append((rgb, mask))
            if kept:
                self._novel_supports[cls] = kept

    # ---- novel stream -------------------------------------------------------
    def _predict_novel(self, query_rgb: np.ndarray
                       ) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
        per_class_masks: Dict[str, np.ndarray] = {}
        per_class_scores: Dict[str, float] = {}
        for cls in self.novel_classes:
            shots = self._novel_supports.get(cls)
            if not shots:
                continue
            rgbs = [rgb for rgb, _ in shots]
            masks = [m for _, m in shots]
            qmask, score = segment_via_canvas(
                self.sam, query_rgb, rgbs, masks, class_name=cls,
                score_floor=self.novel_score_floor,
                canvas_h=self.canvas_h, canvas_w=self.canvas_w,
                query_frac=self.query_frac,
                mask_support_bg=self.mask_support_bg,
                min_query_overlap=self.min_query_overlap,
            )
            if qmask.any():
                per_class_masks[cls] = qmask
                per_class_scores[cls] = score
            elif self.verbose:
                print(f"  [novel] {cls}: no instance kept (score<{self.novel_score_floor})")
        return per_class_masks, per_class_scores

    # ---- base stream --------------------------------------------------------
    def _predict_base(self, query_rgb: np.ndarray
                      ) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
        """Reuse pipeline._tier1_via_sam3_pcs over base classes only.

        The pipeline expects its `set_image` to have been called by the
        caller — we manage that here, then call tier-2 refinement, then
        reset. We do NOT touch the pipeline's `support_centroids`; the
        user-visible request is "no CLIP centroid rerank" so we override
        `sam3_support_alpha` to 0.0 for the duration of this call by
        passing through the base path directly.
        """
        p = self.pipeline
        self.sam.set_image(query_rgb)
        try:
            # Temporarily disable centroid rerank for this call; the request
            # is explicit: no CLIP rerank in dual-stream mode.
            saved_alpha = p.sam3_support_alpha
            p.sam3_support_alpha = 0.0
            try:
                per_class_masks, per_class_scores = p._tier1_via_sam3_pcs(
                    query_rgb, self.base_classes,
                )
            finally:
                p.sam3_support_alpha = saved_alpha

            if p.tier2_enabled and per_class_masks:
                per_class_masks = p._tier2_refine_masks(query_rgb, per_class_masks)
        finally:
            self.sam.reset()
        return per_class_masks, per_class_scores

    # ---- main ---------------------------------------------------------------
    def predict(self, query_rgb: np.ndarray, image_id: str) -> OvgfssPrediction:
        H, W = query_rgb.shape[:2]

        # 1. Base stream (sets/resets sam image internally).
        base_masks, base_scores = self._predict_base(query_rgb)

        # 2. Novel stream (each class sets/resets sam image on its own canvas).
        novel_masks, novel_scores = self._predict_novel(query_rgb)

        # 3. Merge by score: per pixel, pick the class with the highest score.
        # Class index follows OpenVGFSSPipeline's convention:
        #   bg=0; base=1..len(base); novel=len(base)+1..len(base)+len(novel)
        label_map = np.zeros((H, W), dtype=np.int32)
        score_map = np.zeros((H, W), dtype=np.float32)

        per_class_masks: Dict[str, np.ndarray] = {}
        per_class_scores: Dict[str, float] = {}

        def _stamp(cls: str, mask: np.ndarray, score: float) -> None:
            if mask.shape != (H, W):
                return
            cls_idx = self.all_classes.index(cls) + 1
            update = mask & (score > score_map)
            label_map[update] = cls_idx
            score_map[update] = score
            per_class_masks[cls] = mask
            per_class_scores[cls] = float(score)

        # Base first — their tier-2 refinement gives them better boundaries,
        # but novel scores can still over-write where they're more confident.
        for cls, mask in base_masks.items():
            _stamp(cls, mask, base_scores.get(cls, 0.0))
        for cls, mask in novel_masks.items():
            _stamp(cls, mask, novel_scores.get(cls, 0.0))

        return OvgfssPrediction(
            label_map=label_map,
            score_map=score_map,
            per_class_masks=per_class_masks,
            debug={
                "per_class_scores": per_class_scores,
                "n_base_present": len(base_masks),
                "n_novel_present": len(novel_masks),
                "novel_classes_with_supports": list(self._novel_supports.keys()),
            },
        )
