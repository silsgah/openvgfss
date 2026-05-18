#!/usr/bin/env python
"""Build a PASCAL-5^i qualitative results figure for the paper.

Picks the first N val episodes containing one of a target class set
(default: bird, dog, cat, sofa, train, person), runs the OpenV-GFSS
pipeline (SAM3-PCS + CLIP centroid rerank, alignment-fixed), and saves a
multi-row PNG with columns [query | ground truth | prediction].

Run from project root:

    python scripts/make_qualitative_pascal.py \\
        --config config/pascal_split0_1shot_sam3.yaml \\
        --opts DATA.image_size 1024 \\
        --out paper/figs/qualitative_pascal.png

Note: uses the same SAM3 + CLIP weights as the eval. Will compete with
any other GPU process for VRAM — pause Option C first.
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
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from src.dataset.classes import classId2className  # type: ignore  # noqa: E402
from src.dataset.dataset import get_val_loader  # type: ignore  # noqa: E402
from src.util import get_cfg, setup_seed  # type: ignore  # noqa: E402

from openvgfss.clip_scoring import CLIPScorer  # noqa: E402
from openvgfss.pipeline import OpenVGFSSPipeline  # noqa: E402
from openvgfss.sam_backend import SAMBackend  # noqa: E402
from openvgfss.support_utils import (  # noqa: E402
    _denormalize_to_uint8, build_support_centroids,
)


PASCAL_NAME_FOR_IDX = dict(classId2className["pascal"])
TARGET_CLASS_NAMES = ["bird", "dog", "cat", "sofa", "train", "person"]


def build_pascal_to_remap(base_class_list, novel_class_list):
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


def make_label_cmap(n_classes_total):
    """Stable, distinct colours per class index (0=bg → black)."""
    base = plt.cm.tab20(np.linspace(0, 1, 20))
    extra = plt.cm.Set3(np.linspace(0, 1, 12))
    palette = np.vstack([base, extra])[: max(n_classes_total, 21)]
    palette[0] = [0, 0, 0, 1]  # bg → black
    return ListedColormap(palette)


def main():
    # Strip our custom flags out of sys.argv *before* get_cfg() sees them,
    # otherwise the npgfss YAML merger raises "Non-existent key: --out".
    out_path = "paper/figs/qualitative_pascal.png"
    n_rows = 6
    new_argv, i = [sys.argv[0]], 1
    while i < len(sys.argv):
        if sys.argv[i] == "--out":
            out_path = sys.argv[i + 1]; i += 2
        elif sys.argv[i] in ("--n-rows", "--n_rows"):
            n_rows = int(sys.argv[i + 1]); i += 2
        else:
            new_argv.append(sys.argv[i]); i += 1
    sys.argv = new_argv

    parser = argparse.ArgumentParser(description="PASCAL qualitative figure")
    cfg = get_cfg(parser)
    args_extra = argparse.Namespace(out=out_path, n_rows=n_rows)
    setup_seed(cfg.manual_seed)

    cfg.train_list = _resolve(cfg.train_list)
    cfg.val_list = _resolve(cfg.val_list)
    cfg.data_root = _resolve(cfg.data_root)

    val_loader, val_data = get_val_loader(cfg)
    base_ids = list(val_data.base_class_list)
    novel_ids = list(val_data.novel_class_list)
    base_names = [PASCAL_NAME_FOR_IDX[i] for i in base_ids]
    novel_names = [PASCAL_NAME_FOR_IDX[i] for i in novel_ids]
    all_names = base_names + novel_names
    pascal_to_remap = build_pascal_to_remap(base_ids, novel_ids)

    # Map target names → remapped GT idx (so we can scan q_label).
    target_remapped = {}
    for name in TARGET_CLASS_NAMES:
        for pid, n in PASCAL_NAME_FOR_IDX.items():
            if n == name and pid in pascal_to_remap:
                target_remapped[name] = pascal_to_remap[pid]
                break

    print("=> loading SAM3 + CLIP...")
    sam = SAMBackend(sam_version="sam3")
    clip = CLIPScorer()
    pipe = OpenVGFSSPipeline(
        sam=sam, clip=clip,
        cache_root=OPENVGFSS_DIR / "cache" / "llava_grounding",
        base_classes=base_names, novel_classes=novel_names,
        split=cfg.cache_split,
        tier1_mode="sam3_pcs",
        sam3_score_floor=0.20,
        sam3_use_llava_gate=False,
        sam3_support_alpha=0.5,
        tier2_enabled=True,
    )

    # Sample a support set so the centroid rerank is on (matches eval).
    spprt_imgs, _, s_label_original = val_data.generate_support([],
        remove_them_from_query_data_list=True,
    )
    centroids = build_support_centroids(
        spprt_imgs=spprt_imgs.cuda(non_blocking=True),
        s_label_original=s_label_original.cuda(non_blocking=True),
        novel_class_ids=novel_ids, base_class_ids=base_ids,
        class_id_to_name=PASCAL_NAME_FOR_IDX,
        mean=cfg.mean, std=cfg.std, clip=clip,
    )
    pipe.set_support_centroids(centroids)
    print(f"   {len(centroids)} novel centroids built.")

    cmap = make_label_cmap(len(all_names) + 1)
    rows = []
    seen_classes = set()
    target_set = set(target_remapped.values())
    it = iter(val_loader)
    for ep in range(200):
        try:
            qry_img, q_label, _, img_path = next(it)
        except StopIteration:
            break
        gt = q_label.squeeze().cpu().numpy()
        present = set(np.unique(gt)) - {0, 255}
        hit = present & target_set - seen_classes
        if not hit:
            continue
        cls_idx = sorted(hit)[0]
        cls_name = next(n for n, v in target_remapped.items() if v == cls_idx)
        seen_classes.add(cls_idx)
        img_rgb = _denormalize_to_uint8(qry_img, cfg.mean, cfg.std)[0]
        path = img_path[0] if isinstance(img_path, (list, tuple)) else img_path
        image_id = Path(path).stem
        pred = pipe.predict(img_rgb, image_id)
        # Convert pipeline label_map (indexed by all_names+1) to remapped scheme.
        remapped_pred = np.zeros_like(pred.label_map)
        for i, name in enumerate(all_names, start=1):
            for pid, n in PASCAL_NAME_FOR_IDX.items():
                if n == name and pid in pascal_to_remap:
                    remapped_pred[pred.label_map == i] = pascal_to_remap[pid]
                    break
        rows.append((cls_name, image_id, img_rgb, gt, remapped_pred))
        print(f"  picked ep{ep} {image_id} for class={cls_name}")
        if len(rows) >= args_extra.n_rows:
            break

    if not rows:
        raise SystemExit("No target classes found in val — adjust TARGET_CLASS_NAMES")

    n = len(rows)
    fig, axs = plt.subplots(n, 3, figsize=(9, 3 * n))
    if n == 1:
        axs = axs[None, :]
    present_idx = set()
    for r, (cls_name, image_id, img_rgb, gt, pred) in enumerate(rows):
        gt_show = np.where(gt == 255, 0, gt)  # mask ignore as bg for display
        axs[r, 0].imshow(img_rgb); axs[r, 0].set_title(f"{cls_name}\n{image_id}", fontsize=9)
        axs[r, 1].imshow(gt_show, cmap=cmap, vmin=0, vmax=cmap.N - 1); axs[r, 1].set_title("ground truth", fontsize=9)
        axs[r, 2].imshow(pred, cmap=cmap, vmin=0, vmax=cmap.N - 1); axs[r, 2].set_title("OpenV-GFSS", fontsize=9)
        for c in range(3):
            axs[r, c].set_xticks([]); axs[r, c].set_yticks([])
        present_idx.update(int(v) for v in np.unique(gt_show))
        present_idx.update(int(v) for v in np.unique(pred))

    # Horizontal class legend at the bottom, only for classes that actually
    # appear in any GT or prediction across the rows.
    present_idx = sorted(i for i in present_idx if 1 <= i <= len(all_names))
    legend_handles = []
    for idx in present_idx:
        cname = all_names[idx - 1]
        legend_handles.append(mpatches.Patch(color=tuple(cmap(idx)), label=cname))
    if legend_handles:
        ncol = min(6, len(legend_handles))
        fig.legend(handles=legend_handles, loc="lower center",
                   bbox_to_anchor=(0.5, -0.01), ncol=ncol,
                   fontsize=8, frameon=True, framealpha=0.9,
                   handlelength=1.2, handleheight=1.2,
                   columnspacing=1.0, borderpad=0.5)
        # leave room for the legend so it isn't clipped by bbox_inches="tight"
        legend_rows = (len(legend_handles) + ncol - 1) // ncol
        bottom = min(0.10, 0.025 * legend_rows + 0.03)
        plt.tight_layout(rect=(0.0, bottom, 1.0, 1.0))
    else:
        plt.tight_layout()
    out = Path(args_extra.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\n=> saved {out} ({n} rows)")


if __name__ == "__main__":
    main()
