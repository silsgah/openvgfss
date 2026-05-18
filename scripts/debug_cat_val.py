#!/usr/bin/env python
"""For each cat-containing val image in the first 50 episodes, dump:
  - cat ground-truth pixel count
  - cat predicted pixel count + SAM3 score
  - intersection
  - WHAT classes are predicted on the pixels where GT says cat
    (this is the diagnostic — if dog/sofa/person consistently take cat's
    pixels, the bug is cross-class score arbitration; if it's bg, then
    SAM3 didn't fire or tier-2 destroyed the mask).

Diagnoses why cat=0% on split 0 even though SAM3 PCS fires cat at 0.955
on clean cat images (probe: 2007_000528.jpg).

Run from project root:

    python scripts/debug_cat_val.py \\
        --config config/pascal_split0_1shot_sam3.yaml \\
        --opts DATA.image_size 1024
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

OPENVGFSS_DIR = Path(__file__).resolve().parents[1]
NPGFSS_DIR = (OPENVGFSS_DIR.parent / "dinov2-m2former-npgfss").resolve()
sys.path.insert(0, str(NPGFSS_DIR))
sys.path.insert(0, str(OPENVGFSS_DIR))

import openvgfss._torch_compat  # noqa: F401,E402

import numpy as np  # noqa: E402

from src.dataset.classes import classId2className  # type: ignore  # noqa: E402
from src.dataset.dataset import get_val_loader  # type: ignore  # noqa: E402
from src.util import get_cfg, setup_seed  # type: ignore  # noqa: E402

from openvgfss.clip_scoring import CLIPScorer  # noqa: E402
from openvgfss.pipeline import OpenVGFSSPipeline  # noqa: E402
from openvgfss.sam_backend import SAMBackend  # noqa: E402
from openvgfss.support_utils import _denormalize_to_uint8  # noqa: E402


PASCAL_NAME_FOR_IDX = dict(classId2className["pascal"])


def build_pascal_to_remap(base_class_list, novel_class_list):
    """Mirror dataset.adjust_label remapping for multi_way."""
    out = {0: 0}
    for i, cls in enumerate(base_class_list):
        out[cls] = i + 1
    for i, cls in enumerate(novel_class_list):
        out[cls] = 1 + len(base_class_list) + i
    return out


def _resolve(p):
    p = Path(p)
    if p.is_absolute():
        return str(p)
    for root in (NPGFSS_DIR, OPENVGFSS_DIR):
        c = (root / p).resolve()
        if c.exists():
            return str(c)
    return str(p)


def main():
    parser = argparse.ArgumentParser(description="cat=0% diagnostic")
    args = get_cfg(parser)
    setup_seed(args.manual_seed)

    args.train_list = _resolve(args.train_list)
    args.val_list = _resolve(args.val_list)
    args.data_root = _resolve(args.data_root)

    val_loader, val_data = get_val_loader(args)
    base_class_ids = list(val_data.base_class_list)
    novel_class_ids = list(val_data.novel_class_list)
    base_names = [PASCAL_NAME_FOR_IDX[i] for i in base_class_ids]
    novel_names = [PASCAL_NAME_FOR_IDX[i] for i in novel_class_ids]
    all_names = base_names + novel_names

    pascal_to_remap = build_pascal_to_remap(base_class_ids, novel_class_ids)
    if 8 not in pascal_to_remap:
        raise SystemExit("cat (PASCAL id 8) is not part of this split's classes")
    cat_remapped = pascal_to_remap[8]            # GT/q_label idx for cat
    cat_pred_idx = all_names.index("cat") + 1    # label_map idx for cat

    print(f"split={args.split}  shot={args.shot}")
    print(f"cat is {'BASE' if 8 in base_class_ids else 'NOVEL'} on this split")
    print(f"cat_remapped (q_label idx)   = {cat_remapped}")
    print(f"cat_pred_idx (label_map idx) = {cat_pred_idx}")

    print("\n=> loading SAM3 + CLIP...")
    sam = SAMBackend(
        sam_version=getattr(args, "sam_version", "sam3"),
        sam1_ckpt=str(OPENVGFSS_DIR / "exp" / "sam" / "sam_vit_b.pth"),
    )
    clip = CLIPScorer()
    p = OpenVGFSSPipeline(
        sam=sam, clip=clip,
        cache_root=OPENVGFSS_DIR / "cache" / "llava_grounding",
        base_classes=base_names, novel_classes=novel_names,
        split=getattr(args, "cache_split", "pascal_val_split0_full"),
        tier1_mode="sam3_pcs",
        sam3_score_floor=getattr(args, "sam3_score_floor", 0.20),
        sam3_use_llava_gate=False,
        sam3_support_alpha=0.0,   # disable centroid rerank for clean diagnostic
        tier2_enabled=getattr(args, "tier2_enabled", True),
    )

    max_ep = 50
    print(f"\nIterating first {max_ep} episodes; flagging cat-containing GT...\n")
    it = iter(val_loader)
    n_cat_imgs = 0
    for ep in range(max_ep):
        try:
            qry_img, q_label, _, img_path = next(it)
        except StopIteration:
            break

        gt = q_label.squeeze().cpu().numpy()
        cat_gt_pixels = int((gt == cat_remapped).sum())
        if cat_gt_pixels < 50:
            continue
        n_cat_imgs += 1

        img_rgb = _denormalize_to_uint8(qry_img, args.mean, args.std)[0]
        path = img_path[0] if isinstance(img_path, (list, tuple)) else img_path
        image_id = Path(path).stem

        pred = p.predict(img_rgb, image_id)
        cat_pred_pixels = int((pred.label_map == cat_pred_idx).sum())
        cat_score = pred.debug["per_class_scores"].get("cat", 0.0)
        intersection = int(((pred.label_map == cat_pred_idx) &
                            (gt == cat_remapped)).sum())

        # KEY DIAGNOSTIC: which classes are predicted in cells where GT==cat?
        pred_in_cat_gt = pred.label_map[gt == cat_remapped]
        if pred_in_cat_gt.size > 0:
            vals, counts = np.unique(pred_in_cat_gt, return_counts=True)
            order = np.argsort(-counts)[:3]
            taken_by = []
            for k in order:
                v = int(vals[k])
                name = "bg" if v == 0 else all_names[v - 1]
                taken_by.append(f"{name}={int(counts[k])}")
            taken_by = ", ".join(taken_by)
        else:
            taken_by = "—"

        # Top-3 competing classes (by SAM3 score, anywhere on the image).
        comps = sorted(
            [(c, s) for c, s in pred.debug["per_class_scores"].items() if c != "cat"],
            key=lambda kv: -kv[1],
        )[:3]
        comps_str = ", ".join(f"{c}={s:.2f}" for c, s in comps)

        print(f"ep{ep:>3d} {image_id}: "
              f"cat_gt={cat_gt_pixels:>6d}  "
              f"cat_pred={cat_pred_pixels:>6d}  "
              f"cat_score={cat_score:.2f}  "
              f"intersect={intersection:>6d}")
        print(f"        in cat-GT pixels, predictions are: {taken_by}")
        print(f"        top scoring competitors:           {comps_str}")
        print()

    if n_cat_imgs == 0:
        print(f"No cat-containing images in first {max_ep} episodes — "
              f"that *is* the answer (sample bias).")
    else:
        print(f"\n{n_cat_imgs} cat-containing images probed.")


if __name__ == "__main__":
    main()
