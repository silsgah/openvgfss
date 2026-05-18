#!/usr/bin/env python
"""Alpha-sweep on ADE-OW for the support-centroid Tier-1 rerank.

The PASCAL alpha-sweep span is 76.11 to 76.55 HM, suggesting the K-shot
centroid is decorative on a vocabulary CLIP saw at scale. This script
repeats the sweep on ADE-OW (26 ADE-20K classes disjoint from
COCO-stuff, Pascal VOC, and ImageNet-1k by WordNet lemma overlap),
where CLIP pretraining is weakest. The expectation is a wider span.

Eval design (not full GFSS, there are no base classes on ADE-OW):
- Class-conditional mIoU over the 26 ADE-OW classes only.
- For each class, hold out the K val images with the highest pixel
  count of that class as support; the union forms a global support
  pool, removed from the query pool.
- For each query image, prediction is taken at 1024x1024 and compared
  against ADE GT resampled to the same grid via nearest-neighbor.
  Non-OW GT pixels (i.e. ADE pixels whose class id is not one of the
  26 OW ids) are treated as ignore. This isolates the centroid effect:
  the question is "does the centroid improve OW-pixel segmentation",
  not "does it suppress open-world false positives".

Outputs:
- logs/alpha_sweep_ade_ow/alpha_{a:.2f}.json: per-class IoU and meta.
- logs/alpha_sweep_ade_ow/predictions/{image_id}_alpha_{a:.2f}.npz:
  optional (off by default; pass --dump-preds to enable).

Run from openvgfss/ project root:

    python scripts/eval_ade_ow_alpha_sweep.py --alpha 0.5 --shot 5

The wrapper scripts/run_alpha_sweep_ade_ow.sh runs the full sweep and
aggregates a SUMMARY.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

OPENVGFSS_DIR = Path(__file__).resolve().parents[1]
NPGFSS_DIR = (OPENVGFSS_DIR.parent / "dinov2-m2former-npgfss").resolve()
sys.path.insert(0, str(NPGFSS_DIR))
sys.path.insert(0, str(OPENVGFSS_DIR))

import openvgfss._torch_compat  # noqa: F401,E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from openvgfss.clip_scoring import CLIPScorer  # noqa: E402
from openvgfss.pipeline import OpenVGFSSPipeline  # noqa: E402
from openvgfss.sam_backend import SAMBackend  # noqa: E402


ADE_OW_DIR = OPENVGFSS_DIR.parent / "owgfss" / "benchmarks" / "ade_ow"
ADE_IMG_DIR = (OPENVGFSS_DIR.parent / "data" / "ade20k"
               / "ADEChallengeData2016" / "images" / "validation")
ADE_ANN_DIR = (OPENVGFSS_DIR.parent / "data" / "ade20k"
               / "ADEChallengeData2016" / "annotations" / "validation")

EVAL_SIZE = 1024  # match make_qualitative_ade_ow.py


# ----------------------------------------------------------------- helpers
def load_ade_ow_meta() -> Tuple[List[dict], List[dict]]:
    """Return (classes, val_images). Class list order is canonical (matches
    ade_ow_classes.json), and is what we use to map ADE class_id <-> position.
    """
    classes = json.loads((ADE_OW_DIR / "ade_ow_classes.json")
                         .read_text())["classes"]
    val_images = json.loads((ADE_OW_DIR / "ade_ow_val_images.json")
                            .read_text())["images"]
    return classes, val_images


def split_support_query(val_images: List[dict],
                        classes: List[dict],
                        shot: int,
                        ) -> Tuple[Dict[int, List[dict]], List[dict]]:
    """For each class, pick the K val images with the highest pixel count
    of that class as support. The union of support is removed from the
    query pool.

    Deterministic (sorted by pixel count, tie-break by filename).

    Returns:
        support_by_class: {class_id -> [image_meta]*K} (may be < K if rare)
        query_images: [image_meta] (val minus union of supports)
    """
    by_class: Dict[int, List[dict]] = {}
    for cls in classes:
        cid = int(cls["class_id"])
        # Collect (pixel_count, filename, image_meta) for images containing cid.
        rows = []
        for im in val_images:
            for pc in im["present_classes"]:
                if int(pc["class_id"]) == cid:
                    rows.append((int(pc["pixel_count"]), im["filename"], im))
                    break
        # Sort by pixel_count desc, filename asc for determinism.
        rows.sort(key=lambda r: (-r[0], r[1]))
        chosen = [r[2] for r in rows[:shot]]
        by_class[cid] = chosen

    support_filenames = set()
    for chosen in by_class.values():
        for im in chosen:
            support_filenames.add(im["filename"])
    queries = [im for im in val_images if im["filename"] not in support_filenames]
    return by_class, queries


def load_image_rgb(filename_png: str) -> np.ndarray:
    """ADE val images on disk are .jpg; manifest uses .png stems."""
    path = ADE_IMG_DIR / filename_png.replace(".png", ".jpg")
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(f"image not found: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (EVAL_SIZE, EVAL_SIZE))


def load_ade_gt(filename_png: str) -> np.ndarray:
    """ADE annotation PNG: pixel = ADE class id (1..150, 0 = background/ignore).
    Returned at EVAL_SIZE x EVAL_SIZE via nearest-neighbor resampling.
    """
    path = ADE_ANN_DIR / filename_png
    gt = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if gt is None:
        raise FileNotFoundError(f"annotation not found: {path}")
    return cv2.resize(gt, (EVAL_SIZE, EVAL_SIZE),
                      interpolation=cv2.INTER_NEAREST)


def build_centroid(clip: CLIPScorer,
                   support_meta: List[dict],
                   class_id: int,
                   *,
                   min_pixels: int = 200) -> np.ndarray | None:
    """Average CLIP visual embeddings across K support shots for one class.

    Background is zero-filled inside the foreground bbox (CLIPScorer
    `mask_background=True` default). Skips shots with too few foreground
    pixels at EVAL_SIZE. Returns None if no usable shot.
    """
    import torch
    import torch.nn.functional as F

    embeds = []
    for meta in support_meta:
        rgb = load_image_rgb(meta["filename"])
        gt = load_ade_gt(meta["filename"])
        mask = (gt == class_id)
        if mask.sum() < min_pixels:
            continue
        emb = clip.encode_regions(rgb, [mask])  # (1, D), L2-normalized
        if emb.numel() == 0:
            continue
        embeds.append(emb[0])
    if not embeds:
        return None
    centroid = torch.stack(embeds, dim=0).mean(dim=0)
    centroid = F.normalize(centroid, dim=0)
    return centroid.detach().cpu().numpy().astype(np.float32)


# ----------------------------------------------------------------- IoU accum
class IoUAccumulator:
    """Per-class intersection / union counters at EVAL_SIZE.

    Pixels whose GT is not in the OW class set are excluded from both
    intersection and union (treated as ignore). A prediction of class C on
    an ignore pixel does NOT count as a false positive for C; we keep the
    scope to "given an OW pixel, how well does the model label it".
    """
    def __init__(self, n_classes: int):
        self.n = n_classes
        self.inter = np.zeros(n_classes, dtype=np.int64)
        self.union = np.zeros(n_classes, dtype=np.int64)
        # Per-class image count for diagnostics.
        self.imgs = np.zeros(n_classes, dtype=np.int64)

    def update(self,
               pred_label_map: np.ndarray,   # (H, W) ints in [0, n_classes]
               gt_remapped: np.ndarray,      # (H, W) ints in [0, n_classes] or 255
               ) -> None:
        valid = gt_remapped != 255
        # Per class, intersection = (pred == c) & (gt == c) & valid
        # union = ((pred == c) | (gt == c)) & valid
        for c in range(1, self.n + 1):
            pc = (pred_label_map == c)
            gc = (gt_remapped == c)
            v_pc = pc & valid
            inter = int((v_pc & gc).sum())
            uni = int((v_pc | gc).sum())
            self.inter[c - 1] += inter
            self.union[c - 1] += uni
            if int(gc.sum()) > 0:
                self.imgs[c - 1] += 1

    def per_class_iou(self) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            iou = np.where(self.union > 0,
                           self.inter / np.maximum(self.union, 1),
                           np.nan)
        return iou

    def mean_iou(self) -> float:
        iou = self.per_class_iou()
        iou = iou[~np.isnan(iou)]
        return float(iou.mean()) if iou.size else 0.0


def remap_gt_to_ow(gt: np.ndarray, cid_to_label: Dict[int, int]) -> np.ndarray:
    """ADE class id -> dense OW label (1..26), 255 elsewhere.
    Background / non-OW pixels are 255 (ignore for IoU).
    """
    out = np.full_like(gt, 255, dtype=np.int32)
    for cid, label in cid_to_label.items():
        out[gt == cid] = label
    return out


# ----------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description="ADE-OW alpha-sweep")
    p.add_argument("--alpha", type=float, required=True,
                   help="sam3_support_alpha in [0, 1]")
    p.add_argument("--shot", type=int, default=5,
                   help="K shots per class for the centroid (default 5)")
    p.add_argument("--max-queries", type=int, default=-1,
                   help="cap on number of query images (for variance probes)")
    p.add_argument("--sam3-score-floor", type=float, default=0.30)
    p.add_argument("--tier2-on", action="store_true", default=True)
    p.add_argument("--no-tier2", dest="tier2_on", action="store_false")
    p.add_argument("--outdir", default="logs/alpha_sweep_ade_ow")
    p.add_argument("--seed", type=int, default=0,
                   help="for query subsampling when --max-queries > 0")
    p.add_argument("--dump-preds", action="store_true",
                   help="dump per-image npz predictions (off by default)")
    args = p.parse_args()

    outdir = OPENVGFSS_DIR / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    # --- meta and split
    classes, val_images = load_ade_ow_meta()
    cid_to_name = {int(c["class_id"]): c["synonyms"][0] for c in classes}
    # Position in the canonical class list (1..26 in the label map).
    cid_to_label = {int(c["class_id"]): i + 1 for i, c in enumerate(classes)}
    class_names = [c["synonyms"][0] for c in classes]
    n_classes = len(class_names)

    support_by_class, queries = split_support_query(val_images, classes, args.shot)
    n_support_total = sum(min(args.shot, len(v)) for v in support_by_class.values())
    rare = [cid_to_name[cid] for cid, v in support_by_class.items() if len(v) < args.shot]
    print(f"=> {n_classes} OW classes, {len(val_images)} val images")
    print(f"=> shot={args.shot}: {n_support_total} support image-slots used")
    if rare:
        print(f"   classes with < {args.shot} support images (using all available): "
              f"{rare}")
    print(f"=> {len(queries)} query images after removing support union")
    if args.max_queries > 0:
        rng = np.random.default_rng(args.seed)
        order = rng.permutation(len(queries))[: args.max_queries]
        queries = [queries[i] for i in sorted(order)]
        print(f"   subsampled to {len(queries)} queries (seed={args.seed})")

    # --- backbone + pipeline
    print("\n=> loading SAM3 + CLIP...")
    t0 = time.time()
    sam = SAMBackend(sam_version="sam3")
    clip = CLIPScorer()
    pipe = OpenVGFSSPipeline(
        sam=sam, clip=clip,
        cache_root=OPENVGFSS_DIR / "cache" / "llava_grounding",
        base_classes=class_names, novel_classes=[],
        split=f"ade_ow_alpha_{args.alpha:.2f}_shot{args.shot}",
        tier1_mode="sam3_pcs",
        sam3_score_floor=args.sam3_score_floor,
        sam3_use_llava_gate=False,
        sam3_support_alpha=float(args.alpha),
        tier2_enabled=args.tier2_on,
    )
    print(f"   backbone init {time.time() - t0:.1f}s")

    # --- centroids
    print("\n=> building support centroids...")
    t0 = time.time()
    centroids: Dict[str, np.ndarray] = {}
    skipped = []
    for cid, support_meta in support_by_class.items():
        cname = cid_to_name[cid]
        centroid = build_centroid(clip, support_meta, cid)
        if centroid is None:
            skipped.append(cname)
            continue
        centroids[cname] = centroid
    if skipped:
        print(f"   centroid build skipped ({len(skipped)}): {skipped}")
    print(f"   built {len(centroids)} / {n_classes} centroids "
          f"in {time.time() - t0:.1f}s")
    pipe.set_support_centroids(centroids)

    # --- eval loop
    print(f"\n=> evaluating {len(queries)} queries at alpha={args.alpha}...")
    acc = IoUAccumulator(n_classes)
    t0 = time.time()
    for i, meta in enumerate(queries):
        try:
            rgb = load_image_rgb(meta["filename"])
            gt = load_ade_gt(meta["filename"])
        except FileNotFoundError as e:
            print(f"   [skip] {meta['filename']}: {e}")
            continue
        image_id = Path(meta["filename"]).stem
        pred = pipe.predict(rgb, image_id=image_id)
        gt_remapped = remap_gt_to_ow(gt, cid_to_label)
        acc.update(pred.label_map.astype(np.int32), gt_remapped)
        if args.dump_preds:
            np.savez_compressed(
                outdir / "predictions" / f"{image_id}_alpha_{args.alpha:.2f}.npz",
                label_map=pred.label_map.astype(np.uint8),
            )
        if (i + 1) % 25 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (len(queries) - (i + 1)) / max(rate, 1e-9)
            miou_now = acc.mean_iou()
            print(f"   [{i+1:>4}/{len(queries)}] mIoU={miou_now*100:.2f}%  "
                  f"{rate:.2f} im/s  eta {eta/60:.1f}m")

    # --- report
    per_class_iou = acc.per_class_iou()
    mean_iou = acc.mean_iou()
    elapsed = time.time() - t0
    print(f"\n=> done in {elapsed/60:.1f} min")
    print(f"   mean IoU (OW classes, valid pixels only) = {mean_iou*100:.2f}%")

    # Save JSON.
    rec = {
        "alpha": float(args.alpha),
        "shot": int(args.shot),
        "sam3_score_floor": float(args.sam3_score_floor),
        "tier2_enabled": bool(args.tier2_on),
        "n_queries": int(len(queries)),
        "n_support_total": int(n_support_total),
        "skipped_no_centroid": skipped,
        "mean_iou": float(mean_iou),
        "per_class": [
            {
                "class_name": class_names[i],
                "class_id": int(classes[i]["class_id"]),
                "iou": (None if np.isnan(per_class_iou[i])
                        else float(per_class_iou[i])),
                "img_count": int(acc.imgs[i]),
                "inter": int(acc.inter[i]),
                "union": int(acc.union[i]),
            }
            for i in range(n_classes)
        ],
        "elapsed_seconds": float(elapsed),
    }
    out_json = outdir / f"alpha_{args.alpha:.2f}.json"
    out_json.write_text(json.dumps(rec, indent=2))
    print(f"   wrote {out_json}")


if __name__ == "__main__":
    main()
