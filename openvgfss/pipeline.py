"""Two-tier OpenV-GFSS pipeline.

Tier-1 (semantic): for each candidate class c reported PRESENT by the cached
LLaVA pass, derive a coarse bbox from a CLIP similarity heatmap, then call
SAM with that bbox to get a candidate mask.

Tier-2 (geometric): re-score each candidate mask against its class
description using CLIP; resolve overlaps by taking the per-pixel arg-max of
(score × tier1_mask).

Outputs a single label map of shape (H, W) with values in
{0=bg, 1..N_base, N_base+1..N_base+N_novel}.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .clip_scoring import CLIPScorer
from .sam_backend import MaskCandidate, SAMBackend
from .tier2_refine import refine_class_mask
from .vlm_grounding import GroundingResult, load_grounding


@dataclass
class OvgfssPrediction:
    label_map: np.ndarray             # (H, W) int labels
    score_map: np.ndarray             # (H, W) float per-pixel confidence
    per_class_masks: Dict[str, np.ndarray]   # class → bool mask
    debug: Dict[str, object] = field(default_factory=dict)


class OpenVGFSSPipeline:
    def __init__(self, sam: SAMBackend, clip: CLIPScorer, *,
                 cache_root: Path,
                 base_classes: Sequence[str],
                 novel_classes: Sequence[str],
                 split: str,
                 prompt_template: str = "a photo of a {}",
                 clip_box_quantile: float = 0.92,
                 score_floor: float = 0.20,
                 tier1_mode: str = "proposals",     # "proposals" (V2) | "heatmap" (V1) | "sam3_pcs"
                 tier1_points_per_side: int = 32,
                 tier1_min_region_area: int = 1000,  # drop tiny noise blobs CLIP scores high spuriously
                 tier1_support_alpha: float = 0.5,  # support centroid weight in fused score
                 tier1_topk: int = 1,               # union top-K proposals per class (1 = no union)
                 tier1_topk_score_drop: float = 0.02,  # only union proposals within this margin of the top score
                 tier1_max_area_ratio: float = 0.40,    # drop proposals whose area > this * image_area
                 sam3_score_floor: float = 0.30,    # min SAM3 presence-score for an instance to count
                 sam3_use_llava_gate: bool = False, # also require LLaVA cache to flag class present
                 sam3_support_alpha: float = 0.0,   # K-shot support rerank weight in [0,1]
                 sam3_use_template_prompt: bool = False,  # if True, prompt SAM3 PCS with self.prompt_template.format(cls) instead of bare cls
                 tier2_enabled: bool = True,
                 tier2_min_pixels: int = 50,
                 tier2_box_margin: int = 8,
                 tier2_boundary_delta: int = 5,
                 tier2_overlap_thresh: float = 0.3,
                 tier2_point_mode: str = "interior_centroid"):
        self.sam = sam
        self.clip = clip
        self.cache_root = Path(cache_root)
        self.base_classes = list(base_classes)
        self.novel_classes = list(novel_classes)
        self.all_classes = self.base_classes + self.novel_classes
        self.split = split
        self.prompt_template = prompt_template
        self.clip_box_quantile = clip_box_quantile
        self.score_floor = score_floor
        self.tier1_mode = tier1_mode
        self.tier1_points_per_side = tier1_points_per_side
        self.tier1_min_region_area = tier1_min_region_area
        self.tier1_support_alpha = tier1_support_alpha
        self.tier1_topk = tier1_topk
        self.tier1_topk_score_drop = tier1_topk_score_drop
        self.tier1_max_area_ratio = tier1_max_area_ratio
        self.sam3_score_floor = sam3_score_floor
        self.sam3_use_llava_gate = sam3_use_llava_gate
        self.sam3_support_alpha = sam3_support_alpha
        self.sam3_use_template_prompt = sam3_use_template_prompt
        self.tier2_enabled = tier2_enabled
        self.tier2_kwargs = dict(
            min_pixels=tier2_min_pixels,
            box_margin=tier2_box_margin,
            boundary_delta=tier2_boundary_delta,
            overlap_thresh=tier2_overlap_thresh,
            point_mode=tier2_point_mode,
        )
        # Per-class CLIP visual centroid built from K-shot support; set
        # externally via `set_support_centroids` once per run. dict[class_name
        # -> (D,) numpy float32 L2-normalized].
        self.support_centroids: Dict[str, np.ndarray] = {}

    def set_support_centroids(self, centroids: Dict[str, np.ndarray]) -> None:
        self.support_centroids = dict(centroids) if centroids else {}

    @property
    def n_classes(self) -> int:
        return len(self.all_classes)  # excluding bg

    # ------------------------------------------------------------------ Tier-1 V1
    def _tier1_class_mask(self, image: np.ndarray, cls: str
                          ) -> Optional[Tuple[MaskCandidate, float]]:
        """V1 (legacy, broken at low resolution): CLIP heatmap → bbox → SAM
        per class. Kept for ablation; not used unless tier1_mode == 'heatmap'."""
        text = self.prompt_template.format(cls)
        heatmap = self.clip.dense_patch_heatmap(image, text)
        box = CLIPScorer.heatmap_to_box(heatmap, quantile=self.clip_box_quantile)
        if box is None:
            return None
        cands = self.sam.predict_box(np.array(box, dtype=np.float32))
        if not cands:
            return None
        sims = self.clip.score_regions(image, [c.mask for c in cands], [text])
        sims = sims[:, 0]
        scored = [(c, float(c.score) * 0.4 + 0.6 * float(s))
                  for c, s in zip(cands, sims)]
        scored.sort(key=lambda kv: -kv[1])
        best, fused = scored[0]
        if fused < self.score_floor:
            return None
        return best, fused

    # ------------------------------------------------------------------ Tier-1 V2
    def _tier1_via_proposals(self, image: np.ndarray,
                             present_classes: List[str]
                             ) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
        """V2 — auto-mask + CLIP rerank.

        1. SAM AutomaticMaskGenerator → ~50–200 class-agnostic regions.
        2. CLIP-encode each region (cropped, masked-bg, fed as a whole image).
        3. For each (region, class), score = (1-α) · cos(region, text)
                                           +     α · cos(region, support_centroid)
           (α = 0 if no support centroid for that class).
        4. Per class, keep the best-scoring region above `score_floor` and
           larger than `tier1_min_region_area`.

        This matches the OV-Seg / OpenWorldSAM / SAM-CLIP pattern: SAM
        does class-agnostic localization, CLIP does whole-region semantic
        labelling — the regime each model was actually trained for.
        """
        if not present_classes:
            return {}, {}
        proposals = self.sam.auto_mask_generator(
            image, points_per_side=self.tier1_points_per_side,
            min_mask_region_area=self.tier1_min_region_area,
        )
        if not proposals:
            return {}, {}

        # Bound proposal area on both ends.
        # - Too small (<1000 px default): noise blobs CLIP randomly scores
        #   high. NB: SAM's `min_mask_region_area` only cleans disconnected
        #   sub-components within a mask, not whole small masks — we need to
        #   filter explicitly.
        # - Too large (>40 % image default): sky / "stuff" proposals that
        #   CLIP scores high for any class present anywhere in the scene.
        H, W = image.shape[:2]
        max_area = int(self.tier1_max_area_ratio * H * W)
        proposals = [p for p in proposals
                     if self.tier1_min_region_area <= p.area <= max_area]
        if not proposals:
            return {}, {}

        region_masks = [p.mask for p in proposals]
        region_embeds = self.clip.encode_regions(image, region_masks)  # (N, D) float
        if region_embeds.numel() == 0:
            return {}, {}

        texts = [self.prompt_template.format(c) for c in present_classes]
        text_feats = self.clip.encode_text(texts).to(region_embeds.dtype)  # (C, D)
        text_sims = (region_embeds @ text_feats.T).float().cpu().numpy()  # (N, C)

        # Optional fusion with K-shot support centroid.
        alpha = float(self.tier1_support_alpha)
        if alpha > 0 and self.support_centroids:
            import torch
            for ci, cls in enumerate(present_classes):
                centroid = self.support_centroids.get(cls)
                if centroid is None:
                    continue
                centroid_t = torch.from_numpy(centroid).to(region_embeds.device,
                                                           dtype=region_embeds.dtype)
                cent_sims = (region_embeds @ centroid_t).float().cpu().numpy()
                text_sims[:, ci] = (1 - alpha) * text_sims[:, ci] + alpha * cent_sims

        per_class_masks: Dict[str, np.ndarray] = {}
        per_class_scores: Dict[str, float] = {}
        for ci, cls in enumerate(present_classes):
            scores_ci = text_sims[:, ci]
            order = np.argsort(-scores_ci)
            top1 = scores_ci[order[0]]
            if float(top1) < self.score_floor:
                continue
            # Union the top-K proposals whose score is within
            # `tier1_topk_score_drop` of the top — recovers cases where SAM
            # over-segments the object into multiple parts.
            kept = []
            for j in order[: self.tier1_topk]:
                if scores_ci[j] < top1 - self.tier1_topk_score_drop:
                    break
                if proposals[j].area < self.tier1_min_region_area:
                    continue
                kept.append(j)
            if not kept:
                continue
            union = np.zeros_like(proposals[kept[0]].mask, dtype=bool)
            for j in kept:
                union |= proposals[j].mask
            per_class_masks[cls] = union
            per_class_scores[cls] = float(top1)
        return per_class_masks, per_class_scores

    # ------------------------------------------------------------------ Tier-1 V3 (SAM3 PCS)
    def _tier1_via_sam3_pcs(self, image: np.ndarray,
                            candidate_classes: List[str]
                            ) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
        """V3 — SAM3 native Promptable Concept Segmentation.

        Per class, query SAM3 with the bare class name (NOT 'a photo of a
        {cls}' — empirically SAM3 prefers raw concepts). SAM3 returns N
        instance candidates with sigmoid-presence scores. Drop instances
        below `sam3_score_floor`, union the survivors per class, take the
        max instance score as the class score.

        Optional K-shot rerank: if `sam3_support_alpha > 0` and a CLIP
        support centroid exists for this class, blend
            score = (1 - alpha) * sam3_score + alpha * cos(region, centroid)
        per instance, before the floor and union. This lets the K-shot
        signal correct SAM3 hallucinations for novel classes.

        SAM image is assumed to be already set by the caller.
        """
        if not candidate_classes:
            return {}, {}

        per_class_masks: Dict[str, np.ndarray] = {}
        per_class_scores: Dict[str, float] = {}

        # Optional K-shot rerank — encode all candidate regions once per class.
        alpha = float(self.sam3_support_alpha)

        for cls in candidate_classes:
            text = (self.prompt_template.format(cls)
                    if self.sam3_use_template_prompt else cls)
            cands = self.sam.predict_text_concept(
                text, confidence_threshold=self.sam3_score_floor,
            )
            if not cands:
                continue

            # Optional support-centroid rerank.
            scores = np.array([c.score for c in cands], dtype=np.float32)
            centroid = self.support_centroids.get(cls) if alpha > 0 else None
            if centroid is not None:
                region_masks = [c.mask for c in cands]
                region_embeds = self.clip.encode_regions(image, region_masks)
                if region_embeds.numel() > 0:
                    import torch
                    centroid_t = torch.from_numpy(centroid).to(
                        region_embeds.device, dtype=region_embeds.dtype,
                    )
                    cent_sims = (region_embeds @ centroid_t).float().cpu().numpy()
                    scores = (1 - alpha) * scores + alpha * cent_sims

            # Apply floor on (possibly reranked) score.
            keep = scores >= self.sam3_score_floor
            if not keep.any():
                continue

            # Union the surviving instances → per-class semantic mask.
            union = np.zeros_like(cands[0].mask, dtype=bool)
            for i, c in enumerate(cands):
                if keep[i]:
                    union |= c.mask
            per_class_masks[cls] = union
            per_class_scores[cls] = float(scores[keep].max())

        return per_class_masks, per_class_scores

    # ------------------------------------------------------------------ Tier-2
    def _tier2_refine_masks(self, image: np.ndarray,
                            per_class_masks: Dict[str, np.ndarray]
                            ) -> Dict[str, np.ndarray]:
        """Boundary-band SAM refinement, ported from
        `dinov2-m2former-npgfss/src/test_dinov2_ipmt_sam.py`. Operates on
        already-set SAM image (caller manages set_image / reset)."""
        if not per_class_masks:
            return per_class_masks
        # Larger predicted areas first (matches Syn4Seg ordering).
        ordered = sorted(per_class_masks.keys(),
                         key=lambda c: -int(per_class_masks[c].sum()))
        # For each class, the union of all OTHER classes' masks acts as a
        # cheap "second-best" so band pixels SAM rejects can defer to a
        # neighbour rather than dropping straight to background.
        all_others = {}
        for c in ordered:
            others = np.zeros_like(per_class_masks[c], dtype=bool)
            for c2 in ordered:
                if c2 == c:
                    continue
                others |= per_class_masks[c2]
            all_others[c] = others

        refined: Dict[str, np.ndarray] = {}
        for c in ordered:
            refined[c] = refine_class_mask(
                image,
                coarse_mask=per_class_masks[c],
                sam=self.sam,
                second_best_mask=all_others[c],
                **self.tier2_kwargs,
            )
        return refined

    # ------------------------------------------------------------------ main
    def predict(self, image: np.ndarray, image_id: str) -> OvgfssPrediction:
        H, W = image.shape[:2]
        # 1. Read cached LLaVA presence dict (Stage A output). Used by the
        # SAM2/CLIP proposals + heatmap paths to avoid trying every class on
        # every image. SAM3 PCS has its own native presence score so the
        # cache is optional there (gated by sam3_use_llava_gate).
        grounding = load_grounding(self.cache_root, self.split, image_id) or {}
        present_classes = [c for c in self.all_classes
                           if (grounding.get(c) is not None
                               and grounding[c].present)]

        # 2. Set SAM image once (reused by Tier-2 and by SAM3 PCS).
        self.sam.set_image(image)

        # 3. Tier-1.
        if self.tier1_mode == "sam3_pcs":
            # V3: SAM3 native text-concept segmentation per class.
            if self.sam3_use_llava_gate:
                candidates = present_classes
            else:
                candidates = self.all_classes
            per_class_masks, per_class_scores = self._tier1_via_sam3_pcs(
                image, candidates
            )
        elif self.tier1_mode == "proposals":
            # V2: auto-mask + CLIP rerank — SAM image is set, but the auto
            # mask generator builds its own internal pipeline.
            per_class_masks, per_class_scores = self._tier1_via_proposals(
                image, present_classes
            )
        else:
            # V1 (legacy): per-class CLIP heatmap → bbox → SAM.
            per_class_masks, per_class_scores = {}, {}
            for cls in present_classes:
                res = self._tier1_class_mask(image, cls)
                if res is None:
                    continue
                mc, score = res
                per_class_masks[cls] = mc.mask
                per_class_scores[cls] = score

        # 4. Tier-2 boundary-band refinement (image still set on SAM).
        if self.tier2_enabled and per_class_masks:
            per_class_masks = self._tier2_refine_masks(image, per_class_masks)
        self.sam.reset()
        # 5. Resolve overlaps: per pixel, take the class with the highest score.
        label_map = np.zeros((H, W), dtype=np.int32)  # 0 = bg
        score_map = np.zeros((H, W), dtype=np.float32)
        for cls, mask in per_class_masks.items():
            score = per_class_scores[cls]
            cls_idx = self.all_classes.index(cls) + 1  # bg occupies 0
            update = mask & (score > score_map)
            label_map[update] = cls_idx
            score_map[update] = score
        return OvgfssPrediction(
            label_map=label_map,
            score_map=score_map,
            per_class_masks=per_class_masks,
            debug={"per_class_scores": per_class_scores,
                   "n_present_classes": len(per_class_masks),
                   "tier2_enabled": self.tier2_enabled},
        )
