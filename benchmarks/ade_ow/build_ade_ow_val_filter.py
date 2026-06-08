"""
Build the ADE-OW val-image filter for OW-GFSS (NEURIPS.md §2.3, README item 1).

Walks ADE-20K validation annotations and keeps the val frames containing
>=1 pixel of any ADE-OW class (per `ade_ow_classes.json` in this dir).
The output manifest is consumed by the stream-order spec (item 2) and
the scoring harness (item 3).

ADE-20K is not shipped with this repo. Pass the path to the val
annotation directory via --ade-val-dir. The directory is expected to
contain ADE_val_*.png files (one 8-bit PNG per val image, pixel value =
ADE150 class index 1..150, 0 = unlabeled).

Inputs (in this directory):
    ade_ow_classes.json        -- the 26-class ADE-OW list

Args:
    --ade-val-dir PATH         -- ADE val annotation dir (required)
    --min-pixels N             -- keep image if sum of OW pixels >= N
                                  (default 1 = "any presence", as spec'd)
    --limit N                  -- only scan first N annotation files
                                  (debugging; default 0 = scan all)

Output:
    ade_ow_val_images.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent


def load_ow_class_ids(classes_json: Path) -> dict[int, str]:
    """Return {class_id: display_name} for the OW classes."""
    spec = json.loads(classes_json.read_text())
    return {c["class_id"]: c["name"] for c in spec["classes"]}


def scan_annotation(path: Path, ow_ids: np.ndarray) -> dict | None:
    """Read one annotation PNG and return per-OW-class pixel counts.

    Returns None if the image contains no OW pixels.
    """
    arr = np.asarray(Image.open(path), dtype=np.int32)
    if arr.ndim != 2:
        # ADE annotations are 8-bit grayscale; anything else is unexpected.
        raise ValueError(f"{path.name}: expected 2D annotation, got shape "
                         f"{arr.shape}")

    # np.bincount over the per-image label distribution is O(H*W) and far
    # cheaper than np.isin + per-class masking when H*W >> n_ow_classes.
    flat = arr.ravel()
    # Clamp to the 0..150 range we care about so bincount stays bounded
    # (defensive; ADE annotations should never exceed 150).
    flat = flat[flat <= 150]
    counts = np.bincount(flat, minlength=151)

    ow_counts = counts[ow_ids]
    total = int(ow_counts.sum())
    if total == 0:
        return None

    present = [
        {"class_id": int(idx), "pixel_count": int(cnt)}
        for idx, cnt in zip(ow_ids.tolist(), ow_counts.tolist())
        if cnt > 0
    ]
    present.sort(key=lambda d: -d["pixel_count"])
    return {
        "filename": path.name,
        "image_total_pixels": int(arr.size),
        "total_ow_pixels": total,
        "n_ow_classes_present": len(present),
        "present_classes": present,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ade-val-dir", type=Path, required=True,
                    help="ADE-20K val annotation directory "
                         "(e.g. .../ADEChallengeData2016/annotations/validation)")
    ap.add_argument("--classes-json", type=Path,
                    default=HERE / "ade_ow_classes.json",
                    help="Class-list JSON (default ade_ow_classes.json "
                         "next to this script)")
    ap.add_argument("--out", type=Path,
                    default=HERE / "ade_ow_val_images.json",
                    help="Output manifest path (default ade_ow_val_images.json)")
    ap.add_argument("--min-pixels", type=int, default=1,
                    help="Keep image if sum of OW pixels >= this (default 1)")
    ap.add_argument("--limit", type=int, default=0,
                    help="Only scan first N files (0 = scan all)")
    args = ap.parse_args()

    if not args.ade_val_dir.is_dir():
        raise SystemExit(f"--ade-val-dir does not exist or is not a "
                         f"directory: {args.ade_val_dir}")

    ow_id_to_name = load_ow_class_ids(args.classes_json)
    ow_ids = np.array(sorted(ow_id_to_name.keys()), dtype=np.int64)
    print(f"ADE-OW classes: {len(ow_ids)} "
          f"(idx range {int(ow_ids.min())}..{int(ow_ids.max())})")

    files = sorted(args.ade_val_dir.glob("*.png"))
    if args.limit:
        files = files[:args.limit]
    if not files:
        raise SystemExit(f"No .png files found in {args.ade_val_dir}")
    print(f"Scanning {len(files)} ADE val annotations...")

    kept: list[dict] = []
    per_class_image_count: Counter[int] = Counter()
    n_skipped_below_min = 0

    for i, path in enumerate(files, 1):
        rec = scan_annotation(path, ow_ids)
        if rec is None:
            continue
        if rec["total_ow_pixels"] < args.min_pixels:
            n_skipped_below_min += 1
            continue
        kept.append(rec)
        for c in rec["present_classes"]:
            per_class_image_count[c["class_id"]] += 1
        if i % 200 == 0 or i == len(files):
            print(f"  [{i}/{len(files)}] kept={len(kept)} "
                  f"skipped_below_min={n_skipped_below_min}")

    # Sanity check: every OW class must have >=1 val image, otherwise that
    # class is unevaluable and should be dropped from ade_ow_classes.json.
    zero_classes = [
        (idx, ow_id_to_name[idx])
        for idx in ow_ids.tolist()
        if per_class_image_count[idx] == 0
    ]
    if zero_classes:
        print(f"\nWARNING: {len(zero_classes)} ADE-OW classes have ZERO val "
              f"images and are unevaluable:")
        for idx, name in zero_classes:
            print(f"  idx={idx:3d}  {name}")

    out = {
        "name": "ADE-OW val image filter",
        "version": "1.0",
        "source_dir": str(args.ade_val_dir.resolve()),
        "filter_rule": (
            "Keep ADE-20K val annotations containing at least "
            f"{args.min_pixels} pixel(s) of any ADE-OW class. ADE-OW "
            "class IDs come from ade_ow_classes.json (26 classes). "
            "Pixel counts are read directly from the 8-bit annotation "
            "PNGs (pixel value = ADE150 class index)."
        ),
        "min_pixels": args.min_pixels,
        "n_val_total": len(files),
        "n_val_kept": len(kept),
        "n_val_skipped_below_min": n_skipped_below_min,
        "ow_class_ids": ow_ids.tolist(),
        "per_class_image_count": {
            str(idx): per_class_image_count[idx] for idx in ow_ids.tolist()
        },
        "unevaluable_classes": [
            {"class_id": idx, "name": name} for idx, name in zero_classes
        ],
        # Sort by filename for determinism. Stream-order spec (item 2) is
        # responsible for re-ordering (random-with-seed / freq-sorted).
        "images": sorted(kept, key=lambda d: d["filename"]),
    }

    args.out.write_text(json.dumps(out, indent=2))
    print(f"\nWrote {args.out}")
    print(f"  kept {len(kept)}/{len(files)} val images "
          f"({100.0 * len(kept) / len(files):.1f}%)")


if __name__ == "__main__":
    main()
