"""
Build the ADE-OW stream-order spec for OW-GFSS (NEURIPS.md §2.2, §5, §7).

Why this exists (paper pinpoints):
  - §2.2: first-occurrence mIoU vs repeat mIoU is split by index t in the
    stream; without a fixed stream order both metrics are undefined.
  - §5 / §6.4: memory-dynamics diagnostics (per-frame fast-path hit rate,
    within-class prototype spread, recovery time) are all functions of t.
  - §7 line 180: "We report results under random and frequency-sorted
    orderings." Frequency-sorted (rare-classes-first) is the named §7
    adversarial worst case for the online-memory contribution.

Inputs (in this directory):
    ade_ow_val_images.json   -- output of build_ade_ow_val_filter.py

Modes:
    random              -- shuffle kept val images via random.Random(seed).
                           Pass --seed one or more times to emit one
                           manifest per seed; paper convention is 3-5
                           seeds for mean+/-std reporting.
    frequency-sorted    -- ascending class frequency from the val
                           manifest's per_class_image_count. For each
                           class in that order, emit all not-yet-emitted
                           images that contain it (sorted by filename
                           for deterministic tie-breaking). This makes
                           the first-occurrence rank of each class
                           monotone in class rarity, which is the §7
                           adversarial.

Output (per invocation):
    ade_ow_stream_random_seed{NNN}.json    (one per --seed)
  or
    ade_ow_stream_frequency_sorted.json
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_val_manifest(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(
            f"Missing {path}. Run a val-image filter first "
            "(build_ade_ow_val_filter.py or build_lvis_rare_ow_val_filter.py)."
        )
    return json.loads(path.read_text())


def first_occurrence_map(stream: list[dict]) -> dict[int, int]:
    """For each OW class id, the smallest t at which a stream item
    contains a pixel of that class. Stream is 1-indexed in t.
    """
    first: dict[int, int] = {}
    for t, item in enumerate(stream, start=1):
        for c in item["present_classes"]:
            idx = int(c["class_id"])
            if idx not in first:
                first[idx] = t
    return first


def build_random(images: list[dict], seed: int) -> list[dict]:
    # Sort by filename first so the input to shuffle is deterministic
    # regardless of dict ordering or filesystem walk order.
    base = sorted(images, key=lambda d: d["filename"])
    rng = random.Random(seed)
    rng.shuffle(base)
    return base


def build_frequency_sorted(
    images: list[dict], per_class_image_count: dict[str, int]
) -> list[dict]:
    """Order images so first-occurrence rank is monotone in class rarity.

    Algorithm:
      1. Sort classes ascending by image count (rarest first); ties
         broken by class_id for determinism.
      2. For each class c in that order, append every not-yet-emitted
         image that contains c, sorted by (#OW classes the image
         contains, filename) so dense images don't block subsequent
         classes from getting an early first-occurrence.

    Property: for any pair of classes (a, b) with freq(a) < freq(b),
    first_occurrence_t(a) < first_occurrence_t(b). This is the §7
    "rare classes first" adversarial.

    Every kept image contains at least one OW class (by construction of
    the val filter), so all images are emitted by the loop.
    """
    # Order classes by frequency, ascending; tie-break by class_id.
    class_order = sorted(
        ((int(idx), cnt) for idx, cnt in per_class_image_count.items()),
        key=lambda kv: (kv[1], kv[0]),
    )
    by_filename = {im["filename"]: im for im in images}
    images_by_class: dict[int, list[str]] = {}
    for im in images:
        for c in im["present_classes"]:
            images_by_class.setdefault(int(c["class_id"]), []).append(
                im["filename"]
            )
    # Sort each class's image list by (#OW classes ascending, filename).
    for idx, names in images_by_class.items():
        names.sort(key=lambda n: (
            by_filename[n]["n_ow_classes_present"], n
        ))

    emitted: set[str] = set()
    stream: list[dict] = []
    for idx, _cnt in class_order:
        for fname in images_by_class.get(idx, []):
            if fname in emitted:
                continue
            emitted.add(fname)
            stream.append(by_filename[fname])

    # Defensive: every kept image must have been emitted.
    if len(emitted) != len(images):
        missing = [im["filename"] for im in images
                   if im["filename"] not in emitted]
        raise RuntimeError(
            f"frequency-sorted dropped {len(missing)} images: "
            f"{missing[:5]}..."
        )
    return stream


def emit(
    stream: list[dict],
    *,
    mode: str,
    seed: int | None,
    ow_class_ids: list[int],
    source_manifest: Path,
    out_dir: Path,
    out_prefix: str,
) -> Path:
    first = first_occurrence_map(stream)
    never_seen = [idx for idx in ow_class_ids if idx not in first]

    payload = {
        "name": f"{out_prefix.rstrip('_')} stream order",
        "version": "1.0",
        "mode": mode,
        "seed": seed,
        "source_manifest": source_manifest.name,
        "n_images": len(stream),
        "ow_class_ids": ow_class_ids,
        # Pre-computed for the scoring harness (NEURIPS.md §2.2): given
        # this stream, the first frame each class appears in. Frames at
        # t < first_occurrence_t[class] do not contribute to repeat
        # mIoU for that class; the frame at exactly t = first_*
        # contributes to first-occurrence mIoU; all later frames
        # containing that class contribute to repeat mIoU.
        "first_occurrence_t": {str(k): first[k] for k in sorted(first)},
        # Sanity-check field for the README's gating condition: any OW
        # class with no first-occurrence index is unevaluable under
        # this stream and should be flagged.
        "classes_never_seen": never_seen,
        "stream": [
            {
                "t": t,
                "filename": item["filename"],
                "present_classes": item["present_classes"],
                "total_ow_pixels": item["total_ow_pixels"],
                "n_ow_classes_present": item["n_ow_classes_present"],
            }
            for t, item in enumerate(stream, start=1)
        ],
    }
    if mode == "random":
        out_name = f"{out_prefix}stream_random_seed{seed:03d}.json"
    else:
        out_name = f"{out_prefix}stream_frequency_sorted.json"
    out_path = out_dir / out_name
    out_path.write_text(json.dumps(payload, indent=2))
    return out_path


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--mode",
        choices=["random", "frequency-sorted"],
        required=True,
    )
    ap.add_argument(
        "--seed",
        type=int,
        action="append",
        default=None,
        help="(random mode only) seed for shuffling; pass multiple "
             "times to emit one manifest per seed",
    )
    ap.add_argument(
        "--val-manifest", type=Path,
        default=HERE / "ade_ow_val_images.json",
        help="Val-image manifest from a *_val_filter.py script "
             "(default ade_ow_val_images.json next to this script). "
             "The output filename's prefix is derived from this name's "
             "stem with `_val_images` stripped, so "
             "lvis_rare_ow_val_images.json yields lvis_rare_ow_stream_*.",
    )
    ap.add_argument(
        "--out-dir", type=Path, default=None,
        help="Directory to write stream manifests into "
             "(default: parent dir of --val-manifest)",
    )
    args = ap.parse_args()

    if args.mode == "random" and not args.seed:
        ap.error("--mode random requires at least one --seed N")
    if args.mode == "frequency-sorted" and args.seed:
        ap.error("--mode frequency-sorted does not accept --seed")

    manifest = load_val_manifest(args.val_manifest)
    images = manifest["images"]
    ow_class_ids = manifest["ow_class_ids"]
    # Derive output prefix from manifest stem: strip the "_val_images"
    # suffix if present, else use the bare stem.
    stem = args.val_manifest.stem
    if stem.endswith("_val_images"):
        stem = stem[: -len("_val_images")]
    out_prefix = f"{stem}_"
    out_dir = args.out_dir or args.val_manifest.parent
    print(
        f"Loaded {len(images)} kept val images, "
        f"{len(ow_class_ids)} OW classes."
    )

    if args.mode == "random":
        for seed in args.seed:
            stream = build_random(images, seed)
            out = emit(
                stream,
                mode="random",
                seed=seed,
                ow_class_ids=ow_class_ids,
                source_manifest=args.val_manifest,
                out_dir=out_dir,
                out_prefix=out_prefix,
            )
            never = json.loads(out.read_text())["classes_never_seen"]
            tag = "OK" if not never else f"WARN never-seen={never}"
            print(f"  seed={seed:>3}  ->  {out.name}  ({tag})")
    else:
        stream = build_frequency_sorted(
            images, manifest["per_class_image_count"]
        )
        out = emit(
            stream,
            mode="frequency-sorted",
            seed=None,
            ow_class_ids=ow_class_ids,
            source_manifest=args.val_manifest,
            out_dir=out_dir,
            out_prefix=out_prefix,
        )
        payload = json.loads(out.read_text())
        first = payload["first_occurrence_t"]
        # Print the rare-first first-occurrence schedule for paper-figure
        # use; should be monotone in class frequency.
        print(f"  ->  {out.name}")
        if first:
            print("  first-occurrence schedule (rarest classes first):")
            counts = manifest["per_class_image_count"]
            ordered = sorted(
                first.items(), key=lambda kv: int(kv[1])
            )[:10]
            for cls, t in ordered:
                print(f"    t={int(t):4d}  class_id={cls}  "
                      f"val_image_count={counts.get(cls, '?')}")


if __name__ == "__main__":
    main()
