#!/usr/bin/env python
"""Strict-protocol GFSS evaluation for OpenV-GFSS.

Mirrors `test_dinov2_ipmt_sam.py` exactly — same dataset loader, same
`multi_way` support sampling, same `fast_intersection_and_union`, same
`n_runs` averaging. The only swap is the prediction backbone:
LLaVA-cache → CLIP-heatmap → SAM(box) → CLIP-rerank in place of the
DINOv2 + Mask2Former + IPMT stack.

Run from the project root (`openvgfss/`):

    python scripts/test_strict_gfss.py \\
        --config ../dinov2-m2former-npgfss/config/sam/pascal_test_split0_resnet50_ipmt_sam_1shot.yaml \\
        --openvgfss-cache-split pascal_val_probe10 \\
        --max-episodes 10
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict

OPENVGFSS_DIR = Path(__file__).resolve().parents[1]
NPGFSS_DIR = (OPENVGFSS_DIR.parent / "dinov2-m2former-npgfss").resolve()

# Order matters: prepend npgfss so `from src.*` resolves there. Our package
# is named `openvgfss` (different name), so there's no collision.
sys.path.insert(0, str(NPGFSS_DIR))
sys.path.insert(0, str(OPENVGFSS_DIR))

# Must run before any sam3 import path in our pipeline.
import openvgfss._torch_compat  # noqa: F401,E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from tqdm import tqdm  # noqa: E402

# --- Their evaluation harness (frozen, do-not-modify) -----------------------
from src.dataset.dataset import get_val_loader  # type: ignore  # noqa: E402
from src.dataset.classes import classId2className  # type: ignore  # noqa: E402
from src.util import (  # type: ignore  # noqa: E402
    fast_intersection_and_union, get_cfg, setup_seed,
)

# --- Our pipeline ------------------------------------------------------------
from openvgfss.clip_scoring import CLIPScorer  # noqa: E402
from openvgfss.dualstream_pipeline import DualStreamSAM3GFSS  # noqa: E402
from openvgfss.pipeline import OpenVGFSSPipeline  # noqa: E402
from openvgfss.sam_backend import SAMBackend  # noqa: E402
from openvgfss.support_utils import (  # noqa: E402
    _denormalize_to_uint8, build_support_centroids,
)
from openvgfss.vlm_grounding import (  # noqa: E402
    LlavaVLMGrounder, save_grounding, cache_path_for,
)
from PIL import Image as _PILImage  # noqa: E402


# Single source of truth — directly from npgfss/src/dataset/classes.py
# (e.g. 'airplane' not 'aeroplane', 'motorcycle' not 'motorbike', 'tv' not
# 'tvmonitor'). The dataset-specific table is selected inside main() from
# args.data_name ('pascal' or 'coco').


def build_novel_supports(spprt_imgs, s_label_original,
                         novel_class_ids, base_class_ids,
                         class_id_to_name, mean, std,
                         min_pixels=50):
    """Convert the loader's K-shot support tensors into a per-novel-class
    dict of (rgb_uint8 [H,W,3], fg_mask_bool [H,W]) pairs.

    Layout from `dataset.generate_support`:
      - spprt_imgs        : [num_novel * shot, 3, H, W] mean/std-normalized
      - s_label_original  : [num_novel * shot, H, W] in the REMAPPED scheme
        (bg=0, base=1..n_base, novel=n_base+1..n_base+n_novel, ignore=255).
      - For novel class index `ni`, shot `k`: tensor index is `ni*shot + k`,
        and its foreground in s_label_original equals `1 + n_base + ni`.

    NB: `s_label_original[idx]` is a 2D mask, NOT a scalar — extracting it
    via `int(...)` is the bug that produced the "1048576 elements cannot
    be converted to Scalar" error in earlier integration attempts.
    """
    if spprt_imgs.numel() == 0:
        return {}
    n_imgs = spprt_imgs.shape[0]
    n_novel = len(novel_class_ids)
    n_base = len(base_class_ids)
    if n_novel == 0 or n_imgs == 0:
        return {}
    if n_imgs % n_novel != 0:
        raise ValueError(
            f"support tensor size {n_imgs} not divisible by num_novel {n_novel}"
        )
    shot = n_imgs // n_novel

    # Single denorm pass — `_denormalize_to_uint8` requires [N, 3, H, W].
    rgb_uint8 = _denormalize_to_uint8(spprt_imgs, mean, std)  # [N, H, W, 3]
    s_label_np = s_label_original.cpu().numpy()              # [N, H, W]

    out = {}
    for ni, cls_id in enumerate(novel_class_ids):
        cls_name = class_id_to_name.get(int(cls_id))
        if cls_name is None:
            continue
        remapped_idx = 1 + n_base + ni  # the loader's novel encoding
        shots = []
        for k in range(shot):
            idx = ni * shot + k
            mask = s_label_np[idx] == remapped_idx
            if int(mask.sum()) < min_pixels:
                continue
            shots.append((rgb_uint8[idx], mask.astype(bool)))
        if shots:
            out[cls_name] = shots
    return out


def build_pascal_to_remap(base_class_list, novel_class_list):
    """Mirror dataset.adjust_label for multi_way: bg=0, base=1..len(base),
    novel=len(base)+1..len(base)+len(novel). Same scheme used by `q_label`."""
    out = {0: 0}
    for i, cls in enumerate(base_class_list):
        out[cls] = i + 1
    for i, cls in enumerate(novel_class_list):
        out[cls] = 1 + len(base_class_list) + i
    return out


def parse_args():
    """Read everything from the YAML config. `--opts k1 v1 k2 v2 ...` still
    works (it goes through their `get_cfg → merge_cfg_from_list`) for
    quick command-line overrides during ablations."""
    parser = argparse.ArgumentParser(description="OpenV-GFSS strict eval")
    cfg = get_cfg(parser)

    # Provide sensible defaults for any OPENVGFSS key the config omits.
    defaults = {
        "cache_root": str(OPENVGFSS_DIR / "cache" / "llava_grounding"),
        "sam1_ckpt": str(OPENVGFSS_DIR / "exp" / "sam" / "sam_vit_b.pth"),
        "sam2_hf_id": "facebook/sam2-hiera-tiny",
        "sam_version": "sam2",
        "inline_llava": False,
        "tier1_mode": "proposals",
        "tier1_support_alpha": 0.5,
        "tier1_points_per_side": 32,
        "tier1_min_region_area": 1000,
        "tier1_max_area_ratio": 0.40,
        "tier1_topk": 1,
        "tier1_topk_score_drop": 0.02,
        "score_floor": 0.20,
        "sam3_score_floor": 0.30,
        "sam3_use_llava_gate": False,
        "sam3_support_alpha": 0.0,
        "sam3_use_template_prompt": False,
        "prompt_template": "a photo of a {}",
        "tier2_enabled": True,
        "tier2_min_pixels": 50,
        "tier2_box_margin": 8,
        "tier2_boundary_delta": 5,
        "tier2_overlap_thresh": 0.3,
        "tier2_point_mode": "interior_centroid",
        "max_episodes": -1,
        "n_runs_override": -1,
        # Dual-stream: 'sam3_pcs' or 'dualstream'. The latter routes novel
        # classes through canvas-based exemplar prompting (no CLIP rerank)
        # while keeping base classes on SAM3 PCS text prompts.
        "gfss_method": "sam3_pcs",
        "ds_novel_score_floor": 0.20,
        "ds_canvas_h": 1024,
        "ds_canvas_w": 2048,
        "ds_query_frac": 0.5,
        "ds_min_query_overlap": 0.5,
        "ds_mask_support_bg": True,
        # Alignment-principle probe (Direction 1). `letterbox` (default) feeds
        # the loader's already-letterboxed image into the predictor, matching
        # the GT coordinate frame. `square_stretch` reproduces the buggy path:
        # re-load the disk image and apply cv2.resize(I, (S, S)). Used by
        # scripts/run_alignment_principle.sh to test whether the failure mode
        # transfers across predictor backbones.
        "alignment_mode": "letterbox",
    }
    for k, v in defaults.items():
        if k not in cfg:
            cfg[k] = v

    # Resolve cache_root / sam1_ckpt to absolute paths if relative.
    for k in ("cache_root", "sam1_ckpt"):
        p = Path(cfg[k])
        if not p.is_absolute():
            cfg[k] = str((OPENVGFSS_DIR / p).resolve())

    if "cache_split" not in cfg:
        raise SystemExit(
            "Config is missing required key OPENVGFSS.cache_split — "
            "this names the per-image JSON folder under cache_root."
        )
    return cfg


def main(args):
    print("=" * 70)
    print("OpenV-GFSS — strict GFSS protocol")
    print("=" * 70)
    print(f"split={args.split}  shot={args.shot}  multi_way={args.multi_way}")
    setup_seed(args.manual_seed)

    if args.n_runs_override > 0:
        args.n_runs = args.n_runs_override

    # Resolve dataset paths — the npgfss config stores them relative to its
    # own working directory (e.g. `src/lists/pascal/val.txt`, `data/pascal`).
    # Promote them to absolute paths so we can run from any cwd.
    def _resolve(p):
        p = Path(p)
        if p.is_absolute():
            return str(p)
        for root in (NPGFSS_DIR, OPENVGFSS_DIR):
            candidate = (root / p).resolve()
            if candidate.exists():
                return str(candidate)
        return str(p)
    args.train_list = _resolve(args.train_list)
    args.val_list = _resolve(args.val_list)
    args.data_root = _resolve(args.data_root)
    print(f"data_root={args.data_root}")
    print(f"val_list ={args.val_list}")

    # 1. Their dataset loader.
    val_loader, val_data = get_val_loader(args)
    base_class_ids = val_data.base_class_list
    novel_class_ids = val_data.novel_class_list
    all_classes = val_data.all_classes
    print(f"base classes : {base_class_ids}")
    print(f"novel classes: {novel_class_ids}")

    if args.data_name not in classId2className:
        raise SystemExit(
            f"Unknown data_name={args.data_name!r}; expected 'pascal' or 'coco'."
        )
    name_for_idx = dict(classId2className[args.data_name])

    pascal_to_remap = build_pascal_to_remap(base_class_ids, novel_class_ids)
    name_to_remap = {name_for_idx[i]: pascal_to_remap[i]
                     for i in pascal_to_remap if i in name_for_idx}

    base_names = [name_for_idx[i] for i in base_class_ids]
    novel_names = [name_for_idx[i] for i in novel_class_ids]

    # 2. Backends + pipeline (CLIP + SAM; LLaVA reads from cache).
    print(f"\n=> loading SAM ({args.sam_version}) + CLIP...")
    sam = SAMBackend(
        sam_version=args.sam_version,
        sam1_ckpt=args.sam1_ckpt,
        sam2_hf_id=args.sam2_hf_id,
    )
    clip = CLIPScorer()
    pipeline = OpenVGFSSPipeline(
        sam=sam, clip=clip,
        cache_root=args.cache_root,
        base_classes=base_names, novel_classes=novel_names,
        split=args.cache_split,
        tier1_mode=args.tier1_mode,
        tier1_points_per_side=args.tier1_points_per_side,
        tier1_min_region_area=args.tier1_min_region_area,
        tier1_max_area_ratio=args.tier1_max_area_ratio,
        tier1_support_alpha=args.tier1_support_alpha,
        tier1_topk=args.tier1_topk,
        tier1_topk_score_drop=args.tier1_topk_score_drop,
        score_floor=args.score_floor,
        sam3_score_floor=args.sam3_score_floor,
        sam3_use_llava_gate=args.sam3_use_llava_gate,
        sam3_support_alpha=args.sam3_support_alpha,
        sam3_use_template_prompt=args.sam3_use_template_prompt,
        prompt_template=args.prompt_template,
        tier2_enabled=args.tier2_enabled,
        tier2_min_pixels=args.tier2_min_pixels,
        tier2_box_margin=args.tier2_box_margin,
        tier2_boundary_delta=args.tier2_boundary_delta,
        tier2_overlap_thresh=args.tier2_overlap_thresh,
        tier2_point_mode=args.tier2_point_mode,
    )
    if args.tier1_mode == "sam3_pcs":
        print(f"=> backends ready  Tier1=sam3_pcs  "
              f"score_floor={args.sam3_score_floor}  "
              f"support_alpha={args.sam3_support_alpha}  "
              f"llava_gate={args.sam3_use_llava_gate}  "
              f"Tier2={args.tier2_enabled}")
    else:
        print(f"=> backends ready  Tier1={args.tier1_mode} "
              f"support_alpha={args.tier1_support_alpha}  "
              f"Tier2={args.tier2_enabled}")

    dual_stream = None
    if str(args.gfss_method).lower() == "dualstream":
        if args.tier1_mode != "sam3_pcs":
            raise SystemExit(
                "OPENVGFSS.gfss_method=dualstream requires "
                "OPENVGFSS.tier1_mode=sam3_pcs (the base stream uses SAM3 PCS)."
            )
        if args.sam_version != "sam3":
            raise SystemExit(
                "OPENVGFSS.gfss_method=dualstream requires "
                "OPENVGFSS.sam_version=sam3."
            )
        dual_stream = DualStreamSAM3GFSS(
            pipeline,
            novel_classes=novel_names,
            novel_score_floor=args.ds_novel_score_floor,
            canvas_h=args.ds_canvas_h,
            canvas_w=args.ds_canvas_w,
            query_frac=args.ds_query_frac,
            mask_support_bg=args.ds_mask_support_bg,
            min_query_overlap=args.ds_min_query_overlap,
        )
        print(f"=> dual-stream wired  novel_classes={novel_names}  "
              f"canvas={args.ds_canvas_h}x{args.ds_canvas_w}  "
              f"q_frac={args.ds_query_frac}  "
              f"novel_floor={args.ds_novel_score_floor}")

    # 2b. Optional in-process LLaVA — for L4 / A10-class GPUs that can co-load
    # all three models. On first cache miss the grounder is lazy-loaded and
    # any subsequent missing images are computed inline + persisted to disk.
    grounder = None
    if args.inline_llava:
        print("=> loading LLaVA-1.5-7B inline (requires ≥20 GB VRAM)...")
        grounder = LlavaVLMGrounder()
        print(f"   LLaVA ready. VRAM={torch.cuda.memory_allocated()/1e9:.1f}GB")

    nb_episodes = (len(val_loader) if args.test_num == -1
                   else args.test_num // args.batch_size_val)
    if args.max_episodes > 0:
        nb_episodes = min(nb_episodes, args.max_episodes)

    base_mIoU_runs = torch.zeros(args.n_runs)
    novel_mIoU_runs = torch.zeros(args.n_runs)

    for run in range(args.n_runs):
        print(f"\n--- Run {run + 1}/{args.n_runs} ---")
        # Sample support — mirrors validate() lines 579-594. We capture the
        # support tensors so we can build a per-class CLIP centroid that
        # Tier-1 fuses with the open-vocab text score.
        support_centroids: Dict[str, np.ndarray] = {}
        if (not args.generate_new_support_set_for_each_task) and args.multi_way:
            with torch.no_grad():
                spprt_imgs, s_label, s_label_original = (
                    val_loader.dataset.generate_support(
                        [], remove_them_from_query_data_list=True
                    )
                )
                # Mirror validate() line 584: refresh nb_episodes when
                # test_num == -1 (the query pool just shrank).
                if args.test_num == -1:
                    nb_episodes = len(val_loader)
                    if args.max_episodes > 0:
                        nb_episodes = min(nb_episodes, args.max_episodes)

                if args.tier1_support_alpha > 0:
                    support_centroids = build_support_centroids(
                        spprt_imgs=spprt_imgs.cuda(non_blocking=True),
                        s_label_original=s_label_original.cuda(non_blocking=True),
                        novel_class_ids=list(novel_class_ids),
                        base_class_ids=list(base_class_ids),
                        class_id_to_name=name_for_idx,
                        mean=args.mean, std=args.std,
                        clip=clip,
                    )
                    print(f"  built {len(support_centroids)} support centroids: "
                          f"{list(support_centroids.keys())}")

                if dual_stream is not None:
                    novel_supports = build_novel_supports(
                        spprt_imgs=spprt_imgs,
                        s_label_original=s_label_original,
                        novel_class_ids=list(novel_class_ids),
                        base_class_ids=list(base_class_ids),
                        class_id_to_name=name_for_idx,
                        mean=args.mean, std=args.std,
                    )
                    dual_stream.set_novel_supports(novel_supports)
                    n_shots_total = sum(len(v) for v in novel_supports.values())
                    print(f"  built dual-stream novel supports for "
                          f"{len(novel_supports)} classes "
                          f"({n_shots_total} shots): {list(novel_supports)}")
        pipeline.set_support_centroids(support_centroids)

        cls_intersection = torch.zeros(args.classes)
        cls_union = torch.zeros(args.classes)
        cls_target = torch.zeros(args.classes)

        iter_loader = iter(val_loader)
        ep_runtime = 0.0
        n_done = 0
        for ep in tqdm(range(nb_episodes), desc=f"Run {run + 1}", leave=True):
            # Mirror validate() lines 678-683: reset iterator on exhaustion
            # rather than break.
            try:
                qry_img, q_label, q_valid_pix, img_path = next(iter_loader)
            except StopIteration:
                iter_loader = iter(val_loader)
                qry_img, q_label, q_valid_pix, img_path = next(iter_loader)

            path = img_path[0] if isinstance(img_path, (list, tuple)) else img_path
            image_id = Path(path).stem

            t0 = time.time()
            # Image source for the predictor. Two branches, controlled by
            # OPENVGFSS.alignment_mode (default 'letterbox', the fixed
            # recipe). The 'square_stretch' branch reproduces the buggy
            # drop-in that the alignment-principle probe is designed to
            # measure. See scripts/run_alignment_principle.sh.
            #
            # letterbox: use the loader's already-aligned `qry_img`. The
            #   loader's transform is `Resize(image_size)` which letterboxes
            #   (aspect-preserved resize → top-left of a square canvas,
            #   padded). This keeps the predictor's coordinate frame
            #   identical to `q_label`.
            # square_stretch: re-load the disk image and call
            #   cv2.resize(I, (S, S)). This stretches the image to a square,
            #   placing object centroids in spatial positions incompatible
            #   with the loader's letterbox. Small/contained objects (cat,
            #   chair, pottedplant) shift outside their GT and IoU collapses
            #   to ~0 even though the pipeline finds them.
            if args.alignment_mode == "square_stretch":
                disk_img = cv2.imread(path)
                if disk_img is None:
                    raise RuntimeError(f"cv2.imread returned None for {path}")
                disk_img = cv2.cvtColor(disk_img, cv2.COLOR_BGR2RGB)
                img_rgb = cv2.resize(
                    disk_img, (args.image_size, args.image_size),
                    interpolation=cv2.INTER_LINEAR,
                )
            else:
                img_rgb = _denormalize_to_uint8(qry_img, args.mean, args.std)[0]

            # Inline LLaVA on cache miss (only if --inline-llava).
            if grounder is not None:
                cache_p = cache_path_for(args.cache_root,
                                         args.cache_split, image_id)
                if not cache_p.exists():
                    pil = _PILImage.fromarray(img_rgb)
                    results = grounder.ground_many(
                        pil, list(name_for_idx.values()),
                        with_location=False,
                    )
                    save_grounding(args.cache_root,
                                   args.cache_split,
                                   image_id, results)

            if dual_stream is not None:
                pred = dual_stream.predict(img_rgb, image_id)
            else:
                pred = pipeline.predict(img_rgb, image_id)

            # Pipeline outputs labels indexed by `pipeline.all_classes`
            # (= base_names + novel_names, i.e. base-first ordering), with
            # `label_map[update] = all_classes.index(cls) + 1`. Convert to
            # the loader's remapped scheme `{0=bg, 1..15=base, 16..20=novel}`.
            remapped = np.zeros_like(pred.label_map)
            for i, name in enumerate(pipeline.all_classes, start=1):
                if name in name_to_remap:
                    remapped[pred.label_map == i] = name_to_remap[name]

            remapped_t = torch.from_numpy(remapped).long()
            probas = F.one_hot(remapped_t, num_classes=args.classes)
            probas = probas.permute(2, 0, 1).float().unsqueeze(0).unsqueeze(0)
            gt = q_label.unsqueeze(1)  # [1, 1, H, W]

            intersection, union, target = fast_intersection_and_union(
                probas, gt,
                novel_classes=args.classes - args.num_classes_tr,
            )
            cls_intersection += intersection.squeeze(1).cpu().sum(0)
            cls_union += union.squeeze(1).cpu().sum(0)
            cls_target += target.squeeze(1).cpu().sum(0)
            ep_runtime += time.time() - t0
            n_done += 1

        # Per-run report.
        sum_base = sum_novel = 0.0
        n_base = n_novel = 0
        per_class = []
        for i, c in enumerate(all_classes):
            if cls_union[i] == 0:
                continue
            iou = (cls_intersection[i] / (cls_union[i] + 1e-10)).item()
            per_class.append((c, iou))
            if c in base_class_ids:
                sum_base += iou
                n_base += 1
            elif c in novel_class_ids:
                sum_novel += iou
                n_novel += 1
        # Mirror validate() lines 811-812: divide by (count + 1e-8), not
        # max(count, 1). Same when count > 0; matches theirs exactly.
        avg_base = sum_base / (n_base + 1e-8)
        avg_novel = sum_novel / (n_novel + 1e-8)
        base_mIoU_runs[run] = avg_base
        novel_mIoU_runs[run] = avg_novel

        print(f"\nRun {run + 1}: episodes={n_done}  "
              f"runtime={ep_runtime:.1f}s")
        print(f"  base_mIoU  = {avg_base*100:.2f}%   (n={n_base})")
        print(f"  novel_mIoU = {avg_novel*100:.2f}%   (n={n_novel})")
        print("  per-class:")
        for c, iou in per_class:
            tag = ("N" if c in novel_class_ids
                   else ("B" if c in base_class_ids else " "))
            name = name_for_idx.get(c, "bg")
            print(f"    [{tag}] cls={c:>2d} {name:<14s} {iou*100:6.2f}%")

    # Aggregate.
    base_avg = base_mIoU_runs.mean().item()
    novel_avg = novel_mIoU_runs.mean().item()
    hm = (2 * base_avg * novel_avg / (base_avg + novel_avg + 1e-8))
    print("\n" + "=" * 70)
    print("OPENV-GFSS FINAL  (strict GFSS, n_runs={})".format(args.n_runs))
    print("=" * 70)
    print(f"Average base mIoU  : {base_avg*100:.2f}%")
    print(f"Average novel mIoU : {novel_avg*100:.2f}%")
    print(f"Harmonic mean      : {hm*100:.2f}%")
    print("=" * 70)


if __name__ == "__main__":
    args = parse_args()
    if hasattr(args, "gpus"):
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(x) for x in args.gpus)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    main(args)
