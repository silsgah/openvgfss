"""SAM backend wrapper. Three options:
  - sam2 (DEFAULT): SAM2 hiera-tiny via HF, openly available, ~150 MB,
    ~0.5 GB peak VRAM. Installed from PyPI sam2 0.4.1 (--no-deps because
    metadata claims torch>=2.3.1 but it actually runs on 2.1.2).
  - sam1: SAM1 ViT-B from local `exp/sam/sam_vit_b.pth` (~375 MB).
  - sam3: SAM3 ViT-L via HF `facebook/sam3` (3.5 GB weights, ~4 GB peak
    VRAM). Adds two SAM2-doesn't-have modes: native text-concept
    segmentation (PCS) and box-prompted segmentation that conditions on a
    text "concept" jointly. Has NO AutomaticMaskGenerator equivalent —
    callers using `tier1_mode='proposals'` must stay on sam2.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from . import _torch_compat  # noqa: F401

import numpy as np
import torch


@dataclass
class MaskCandidate:
    mask: np.ndarray   # bool (H, W)
    score: float
    bbox_xyxy: Tuple[int, int, int, int]
    area: int


class SAMBackend:
    def __init__(self, sam_version: str = "sam2",
                 sam1_ckpt: Optional[str] = None,
                 sam1_model_type: str = "vit_b",
                 sam2_hf_id: str = "facebook/sam2-hiera-tiny",
                 device: str = "cuda"):
        self.version = sam_version
        self.device = device
        if sam_version == "sam1":
            from segment_anything import sam_model_registry, SamPredictor
            from segment_anything import SamAutomaticMaskGenerator
            assert sam1_ckpt is not None and Path(sam1_ckpt).exists(), \
                f"SAM1 checkpoint not found: {sam1_ckpt}"
            sam = sam_model_registry[sam1_model_type](checkpoint=sam1_ckpt)
            sam.to(device).eval()
            self._sam = sam
            self._predictor = SamPredictor(sam)
            self._auto_mask_gen_cls = SamAutomaticMaskGenerator
            self._image_set = False
        elif sam_version == "sam2":
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
            self._predictor = SAM2ImagePredictor.from_pretrained(
                sam2_hf_id, device=device
            )
            self._sam = self._predictor.model
            self._auto_mask_gen_cls = SAM2AutomaticMaskGenerator
            self._image_set = False
        elif sam_version == "sam3":
            # Import then patch — the addmm_act override only takes effect
            # after the perflib symbol exists.
            from sam3 import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor
            _torch_compat.patch_after_sam3_import()

            self._sam = build_sam3_image_model(
                load_from_HF=True, device=device, eval_mode=True,
            )
            # confidence_threshold is set per-call inside predict_text_concept
            # so callers can lower it without losing access to high-confidence
            # results elsewhere.
            self._processor = Sam3Processor(
                self._sam, device=device, confidence_threshold=0.5,
            )
            self._predictor = None  # SAM3 has its own state-dict workflow
            self._auto_mask_gen_cls = None  # not available on SAM3
            self._sam3_state = None
            self._image_set = False
        else:
            raise ValueError(f"unknown sam_version: {sam_version}")

    def set_image(self, image: np.ndarray) -> None:
        assert image.ndim == 3 and image.shape[2] == 3
        if self.version == "sam3":
            # SAM3 processor wants PIL or (C,H,W) tensor — its set_image
            # reads `shape[-2:]` which on an (H,W,C) ndarray reads (W,C).
            from PIL import Image as _PILImage
            pil = _PILImage.fromarray(image.astype(np.uint8))
            self._sam3_state = self._processor.set_image(pil)
        else:
            self._predictor.set_image(image)
        self._image_set = True

    def reset(self) -> None:
        if self.version == "sam3":
            if self._sam3_state is not None:
                self._processor.reset_all_prompts(self._sam3_state)
            self._sam3_state = None
        else:
            # SAM1 → reset_image(), SAM2 → reset_predictor()
            if hasattr(self._predictor, "reset_predictor"):
                self._predictor.reset_predictor()
            elif hasattr(self._predictor, "reset_image"):
                self._predictor.reset_image()
        self._image_set = False

    def predict_box(self, box_xyxy: np.ndarray,
                    multimask_output: bool = True) -> List[MaskCandidate]:
        assert self._image_set, "call set_image() first"
        if self.version == "sam3":
            return self._sam3_predict_box(np.asarray(box_xyxy, dtype=np.float32))
        masks, scores, _ = self._predictor.predict(
            box=np.asarray(box_xyxy, dtype=np.float32),
            multimask_output=multimask_output,
        )
        return [self._to_candidate(m, float(s)) for m, s in zip(masks, scores)]

    def predict_points(self, point_coords: np.ndarray,
                       point_labels: np.ndarray,
                       multimask_output: bool = True) -> List[MaskCandidate]:
        assert self._image_set, "call set_image() first"
        if self.version == "sam3":
            # SAM3's image processor only exposes box prompts. Convert points
            # to a tight enclosing box so Tier-2 boundary refinement keeps
            # working under sam_version=sam3.
            pos = np.asarray(point_coords)[np.asarray(point_labels) == 1]
            if len(pos) == 0:
                return []
            x0, y0 = pos.min(axis=0)
            x1, y1 = pos.max(axis=0)
            # Pad so a single point becomes a small box.
            box = np.array([x0 - 4, y0 - 4, x1 + 4, y1 + 4], dtype=np.float32)
            return self._sam3_predict_box(box)
        masks, scores, _ = self._predictor.predict(
            point_coords=np.asarray(point_coords, dtype=np.float32),
            point_labels=np.asarray(point_labels, dtype=np.int32),
            multimask_output=multimask_output,
        )
        return [self._to_candidate(m, float(s)) for m, s in zip(masks, scores)]

    def auto_mask_generator(self, image: np.ndarray, *,
                            points_per_side: int = 32,
                            pred_iou_thresh: float = 0.7,
                            stability_score_thresh: float = 0.85,
                            box_nms_thresh: float = 0.7,
                            min_mask_region_area: int = 100
                            ) -> List[MaskCandidate]:
        """Class-agnostic region proposals. Defaults are tuned looser than
        SAM2's defaults (0.8 / 0.95 thresholds) so we get more, overlapping
        proposals — matters because OV-Seg downstream needs proposals that
        actually CONTAIN the object, not just well-calibrated SAM masks.
        Tier-1 V2 unions top-K per class so over-coverage is fine."""
        if self.version == "sam3":
            raise NotImplementedError(
                "SAM3 has no AutomaticMaskGenerator — it's prompt-conditional "
                "only. Use tier1_mode='sam3_pcs' (text concept) instead, or "
                "switch to sam_version='sam2' for the proposals path."
            )
        amg = self._auto_mask_gen_cls(
            self._sam,
            points_per_side=points_per_side,
            pred_iou_thresh=pred_iou_thresh,
            stability_score_thresh=stability_score_thresh,
            box_nms_thresh=box_nms_thresh,
            min_mask_region_area=min_mask_region_area,
        )
        records = amg.generate(image)
        out = []
        for rec in records:
            m = rec["segmentation"].astype(bool)
            x, y, w, h = rec["bbox"]
            out.append(MaskCandidate(
                mask=m, score=float(rec["predicted_iou"]),
                bbox_xyxy=(int(x), int(y), int(x + w), int(y + h)),
                area=int(rec["area"]),
            ))
        return out

    # --- SAM3-only methods ----------------------------------------------------
    def predict_text_concept(self, text: str, *,
                             confidence_threshold: float = 0.5
                             ) -> List[MaskCandidate]:
        """SAM3 native PCS (Promptable Concept Segmentation) — returns one
        MaskCandidate per detected instance of the concept. Empty list if
        the concept isn't present above threshold.

        Note (empirical): SAM3 prefers bare class names (e.g. 'aeroplane')
        over CLIP-style 'a photo of a {cls}'. Tested on 2007_000033:
        'aeroplane' → 10 masks max-score 0.95;
        'a photo of an aeroplane' → 0 masks.
        """
        if self.version != "sam3":
            raise NotImplementedError(
                f"predict_text_concept requires sam_version='sam3'; "
                f"got {self.version!r}"
            )
        assert self._image_set, "call set_image() first"
        # Reset previous text/box prompts but keep image features.
        self._processor.reset_all_prompts(self._sam3_state)
        self._processor.set_confidence_threshold(
            confidence_threshold, self._sam3_state
        )
        self._sam3_state = self._processor.set_text_prompt(text, self._sam3_state)
        return self._sam3_results_to_candidates(self._sam3_state)

    def _sam3_predict_box(self, box_xyxy: np.ndarray) -> List[MaskCandidate]:
        """SAM3 box prompting via add_geometric_prompt. The processor expects
        [cx, cy, w, h] normalized in [0, 1], so we convert from pixel xyxy
        using the original image dims captured in set_image."""
        assert self._sam3_state is not None
        H = self._sam3_state["original_height"]
        W = self._sam3_state["original_width"]
        x0, y0, x1, y1 = [float(v) for v in box_xyxy]
        cx = (x0 + x1) * 0.5 / W
        cy = (y0 + y1) * 0.5 / H
        bw = max(x1 - x0, 1.0) / W
        bh = max(y1 - y0, 1.0) / H
        # Reset prompts first — add_geometric_prompt accumulates otherwise.
        self._processor.reset_all_prompts(self._sam3_state)
        self._sam3_state = self._processor.add_geometric_prompt(
            [cx, cy, bw, bh], True, self._sam3_state
        )
        return self._sam3_results_to_candidates(self._sam3_state)

    @staticmethod
    def _sam3_results_to_candidates(state) -> List[MaskCandidate]:
        masks = state.get("masks")
        if masks is None or masks.shape[0] == 0:
            return []
        scores = state["scores"].cpu().numpy()
        boxes = state["boxes"].cpu().numpy()  # xyxy pixels
        masks_np = masks.squeeze(1).cpu().numpy().astype(bool)
        out: List[MaskCandidate] = []
        for m, s, b in zip(masks_np, scores, boxes):
            x0, y0, x1, y1 = [int(round(v)) for v in b]
            out.append(MaskCandidate(
                mask=m, score=float(s),
                bbox_xyxy=(x0, y0, x1, y1),
                area=int(m.sum()),
            ))
        return out

    @staticmethod
    def _to_candidate(mask: np.ndarray, score: float) -> MaskCandidate:
        m = mask.astype(bool)
        ys, xs = np.where(m)
        if len(xs) == 0:
            bbox = (0, 0, 0, 0)
            area = 0
        else:
            bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
            area = int(m.sum())
        return MaskCandidate(mask=m, score=score, bbox_xyxy=bbox, area=area)
