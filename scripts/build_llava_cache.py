"""Stage A: precompute LLaVA presence (and optionally a location hint) for
every (image, class) pair on a split, and dump per-image JSONs under
`cache/llava_grounding/<split>/<image_id>.json`.

This script is the only place LLaVA is loaded — it has full GPU access.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NPGFSS_DIR = (ROOT.parent / "dinov2-m2former-npgfss").resolve()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(NPGFSS_DIR))

import openvgfss._torch_compat  # noqa: F401

from PIL import Image

from openvgfss.vlm_grounding import (
    LlavaVLMGrounder, save_grounding, cache_path_for,
)
# Single source of truth — pulled directly from the frozen npgfss codebase.
# Names: 'airplane' (not 'aeroplane'), 'motorcycle' (not 'motorbike'), 'tv'
# (not 'tvmonitor'). Importing instead of duplicating prevents drift.
from src.dataset.classes import classId2className  # type: ignore  # noqa: E402

PASCAL_CLASSES = [classId2className["pascal"][i] for i in range(1, 21)]


def iter_split_images(split_file: Path, jpeg_dir: Path):
    """Yield (image_id, full_path) for every line in the split file.
    Repo lists are formatted `JPEGImages/<id>.jpg SegmentationClassAug/<id>.png`;
    we accept that, plus the bare-id fallback."""
    for line in split_file.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        first = line.split()[0]
        stem = Path(first).stem  # 'JPEGImages/2007_000033.jpg' -> '2007_000033'
        yield stem, jpeg_dir / f"{stem}.jpg"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-file", required=True, type=Path,
                    help="path to split list file (one image_id per line)")
    ap.add_argument("--jpeg-dir", type=Path,
                    default=ROOT / "data" / "pascal" / "JPEGImages")
    ap.add_argument("--cache-root", type=Path,
                    default=ROOT / "cache" / "llava_grounding")
    ap.add_argument("--split-name", required=True,
                    help="folder name under cache-root, e.g. 'pascal_split0_val'")
    ap.add_argument("--classes", nargs="+", default=PASCAL_CLASSES)
    ap.add_argument("--with-location", action="store_true",
                    help="also ask LLaVA for a one-phrase location hint")
    ap.add_argument("--limit", type=int, default=None,
                    help="cap on number of images (for smoke-test)")
    ap.add_argument("--resume", action="store_true",
                    help="skip image_ids whose JSON already exists")
    args = ap.parse_args()

    print(f"[build_llava_cache] classes={args.classes}")
    print(f"[build_llava_cache] cache_root={args.cache_root}/{args.split_name}")

    pairs = list(iter_split_images(args.split_file, args.jpeg_dir))
    if args.limit:
        pairs = pairs[: args.limit]
    print(f"[build_llava_cache] {len(pairs)} images")

    print(f"[build_llava_cache] loading LLaVA...")
    t0 = time.time()
    with LlavaVLMGrounder() as grounder:
        print(f"[build_llava_cache] loaded in {time.time()-t0:.1f}s")
        total = 0
        for i, (image_id, path) in enumerate(pairs):
            cache_p = cache_path_for(args.cache_root, args.split_name, image_id)
            if args.resume and cache_p.exists():
                continue
            if not path.exists():
                print(f"[build_llava_cache] missing image: {path}")
                continue
            img = Image.open(path).convert("RGB")
            tt = time.time()
            results = grounder.ground_many(
                img, args.classes, with_location=args.with_location
            )
            save_grounding(args.cache_root, args.split_name, image_id, results)
            total += 1
            n_present = sum(1 for r in results.values() if r.present)
            dt = time.time() - tt
            print(f"[{i+1}/{len(pairs)}] {image_id}  present={n_present}/"
                  f"{len(args.classes)}  ({dt:.2f}s)")
        print(f"[build_llava_cache] done. wrote {total} cache files")


if __name__ == "__main__":
    main()
