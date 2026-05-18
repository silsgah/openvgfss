#!/usr/bin/env python
"""Build the OUT-OF-BENCHMARK qualitative figure for the paper.

Runs the same OpenV-GFSS pipeline on ADE-OW, a 26-class held-out set
explicitly disjoint from PASCAL VOC, COCO-stuff, and ImageNet-1k. No
parameter is changed, no class name is hard-coded — the only thing that
moves is the text concept passed to SAM3-PCS. Demonstrates that the
``open-vocabulary'' claim in the title is load-bearing.

Picks images that contain at least one of the most-frequent ADE-OW
classes (lamp, cushion, awning, ...) and saves a [query | prediction]
mosaic. No ground-truth panel because the focus is qualitative
open-vocab demo, not benchmark numbers.

Run from project root:

    python scripts/make_qualitative_ade_ow.py \\
        --out paper/figs/qualitative_ade_ow.png

Note: SAM3 + CLIP, ~14 GB VRAM. Pause Option C first.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

OPENVGFSS_DIR = Path(__file__).resolve().parents[1]
NPGFSS_DIR = (OPENVGFSS_DIR.parent / "dinov2-m2former-npgfss").resolve()
sys.path.insert(0, str(NPGFSS_DIR))
sys.path.insert(0, str(OPENVGFSS_DIR))

import openvgfss._torch_compat  # noqa: F401,E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from openvgfss.clip_scoring import CLIPScorer  # noqa: E402
from openvgfss.pipeline import OpenVGFSSPipeline  # noqa: E402
from openvgfss.sam_backend import SAMBackend  # noqa: E402


ADE_OW_DIR = OPENVGFSS_DIR.parent / "owgfss" / "benchmarks" / "ade_ow"
ADE_IMG_DIR = OPENVGFSS_DIR.parent / "data" / "ade20k" / "ADEChallengeData2016" / "images" / "validation"


def main():
    p = argparse.ArgumentParser(description="ADE-OW qualitative figure")
    p.add_argument("--out", default="paper/figs/qualitative_ade_ow.png")
    p.add_argument("--n-images", type=int, default=6)
    p.add_argument("--score-floor", type=float, default=0.20)
    args = p.parse_args()

    # Load class list and val image manifest.
    classes_meta = json.loads((ADE_OW_DIR / "ade_ow_classes.json").read_text())
    val_meta = json.loads((ADE_OW_DIR / "ade_ow_val_images.json").read_text())
    classes = classes_meta["classes"]
    cid_to_name = {c["class_id"]: c["synonyms"][0] for c in classes}
    images = val_meta["images"]

    # Pick the first N images with at least 2 OW-classes present, descending
    # by total OW pixel coverage (richer scenes).
    images_sorted = sorted(images, key=lambda im: -im["total_ow_pixels"])
    picked = []
    for im in images_sorted:
        if im["n_ow_classes_present"] >= 1:
            picked.append(im)
            if len(picked) >= args.n_images:
                break
    print(f"=> picked {len(picked)} ADE images:")
    for im in picked:
        names = [cid_to_name[c["class_id"]] for c in im["present_classes"]]
        print(f"  {im['filename']}  classes={names}")

    print("\n=> loading SAM3 + CLIP...")
    sam = SAMBackend(sam_version="sam3")
    clip = CLIPScorer()
    # base_classes / novel_classes are just the union of ADE-OW class names —
    # they enter the pipeline only via SAM3-PCS text prompts.
    all_class_names = [c["synonyms"][0] for c in classes]
    pipe = OpenVGFSSPipeline(
        sam=sam, clip=clip,
        cache_root=OPENVGFSS_DIR / "cache" / "llava_grounding",
        base_classes=all_class_names, novel_classes=[],
        split="ade_ow_qualitative",
        tier1_mode="sam3_pcs",
        sam3_score_floor=args.score_floor,
        sam3_use_llava_gate=False,
        sam3_support_alpha=0.0,           # no support → pure text-concept seg
        tier2_enabled=True,
    )

    # Stable colour map per class.
    base = plt.cm.tab20(np.linspace(0, 1, 20))
    extra = plt.cm.Set3(np.linspace(0, 1, 12))
    palette = np.vstack([base, extra])[: len(all_class_names) + 1]
    palette[0] = [0, 0, 0, 1]
    cmap = ListedColormap(palette)

    rows = []
    for im in picked:
        path = ADE_IMG_DIR / im["filename"].replace(".png", ".jpg")
        if not path.exists():
            print(f"  WARN: {path} missing, skipping")
            continue
        img_bgr = cv2.imread(str(path))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_rgb = cv2.resize(img_rgb, (1024, 1024))
        pred = pipe.predict(img_rgb, image_id=Path(im["filename"]).stem)
        rows.append((path.stem, img_rgb, pred.label_map, pred.per_class_masks))

    if not rows:
        raise SystemExit("no rows produced")

    n = len(rows)
    fig, axs = plt.subplots(n, 2, figsize=(8, 4 * n))
    if n == 1:
        axs = axs[None, :]
    global_present = set()
    for r, (image_id, img_rgb, label_map, _per_class) in enumerate(rows):
        axs[r, 0].imshow(img_rgb); axs[r, 0].set_title(image_id, fontsize=9)
        axs[r, 1].imshow(label_map, cmap=cmap, vmin=0, vmax=cmap.N - 1)
        axs[r, 1].set_title("OpenV-GFSS prediction (text-concept only)", fontsize=9)
        for c in range(2):
            axs[r, c].set_xticks([]); axs[r, c].set_yticks([])
        global_present.update(int(v) for v in np.unique(label_map))

    # Horizontal class legend at the bottom of the figure — every class that
    # fired in any row, with its colour swatch next to the class name.
    present_idx = sorted(i for i in global_present if 1 <= i <= len(all_class_names))
    legend_handles = [
        mpatches.Patch(color=tuple(palette[idx]), label=all_class_names[idx - 1])
        for idx in present_idx
    ]
    if legend_handles:
        ncol = min(5, len(legend_handles))
        fig.legend(handles=legend_handles, loc="lower center",
                   bbox_to_anchor=(0.5, -0.01), ncol=ncol,
                   fontsize=8, frameon=True, framealpha=0.9,
                   handlelength=1.2, handleheight=1.2,
                   columnspacing=1.0, borderpad=0.5)
        legend_rows = (len(legend_handles) + ncol - 1) // ncol
        bottom = min(0.10, 0.022 * legend_rows + 0.03)
        plt.tight_layout(rect=(0.0, bottom, 1.0, 1.0))
    else:
        plt.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\n=> saved {out}  ({n} rows)")


if __name__ == "__main__":
    main()
