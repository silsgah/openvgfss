"""
Build the CLIP label-embedding cache for ADE-OW lenient scoring
(NEURIPS.md §2.2 line 57; consumed by build_ade_ow_score.py).

Why this exists: build_ade_ow_score.py's CLIPCacheMatcher does cosine
matching over a *pre-computed* embedding cache rather than running CLIP
at score time. Decoupling has three benefits:
  1. The scoring harness has zero CLIP dependency and runs on CPU.
  2. The cache is committed alongside the predictions file, making
     scoring numbers exactly reproducible from artifacts (no model
     download / version drift between scoring runs).
  3. The same cache serves both tau=0.85 (lenient) and tau=1.0 (strict
     equivalent) by varying --clip-tau at score time.

What goes into the cache: every label whose embedding the scoring
harness will need to look up:
  - Every synonym of every ADE-OW class (from ade_ow_classes.json),
    plus the canonical display name. These are the GT-side keys.
  - Every distinct predicted label string in any --predictions file
    you pass. These are the prediction-side keys. Predictions whose
    labels are not in the cache fall through unmatched at score time
    (defensive but easy to miss — pass your predictions to this
    builder before scoring).

Inputs:
    ade_ow_classes.json (in this dir)
    --predictions PATH (repeatable, optional)
    --existing-cache PATH (optional; incremental: skip already-cached
                           labels, append new ones)
    --model NAME              default ViT-B-16
    --pretrained TAG          default laion2b_s34b_b88k
    --prompt-template STR     repeatable; default "a photo of a {label}".
                              When multiple templates are given, the
                              embeddings are averaged (after L2-norm)
                              and re-L2-normalised, the standard OVS
                              ensemble convention.
    --device cuda|cpu         default cuda if available
    --batch-size N            default 64
    --out PATH                default ade_ow_clip_label_cache.json

Output: ade_ow_clip_label_cache/v1 JSON consumable by
        build_ade_ow_score.py --clip-cache.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent

DEFAULT_TEMPLATES = ["a photo of a {label}"]


def normalise(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[\-_/]", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def collect_class_labels() -> set[str]:
    """Synonyms + canonical names of all ADE-OW classes (normalised)."""
    spec = json.loads((HERE / "ade_ow_classes.json").read_text())
    out: set[str] = set()
    for c in spec["classes"]:
        out.add(normalise(c["name"]))
        for syn in c["synonyms"]:
            n = normalise(syn)
            if n:
                out.add(n)
    return out


def collect_prediction_labels(pred_paths: list[Path]) -> set[str]:
    out: set[str] = set()
    for p in pred_paths:
        d = json.loads(p.read_text())
        for fname, frame in d.get("frames", {}).items():
            for inst in frame.get("instances", []):
                lbl = inst.get("label")
                if isinstance(lbl, str):
                    n = normalise(lbl)
                    if n:
                        out.add(n)
    return out


def load_existing_cache(path: Path | None) -> tuple[dict, set[str]]:
    """Returns (full cache dict, set of normalised labels already cached)."""
    if path is None or not path.exists():
        return {}, set()
    cache = json.loads(path.read_text())
    if cache.get("format") != "ade_ow_clip_label_cache/v1":
        raise SystemExit(
            f"--existing-cache has unexpected format "
            f"{cache.get('format')!r}; refusing to extend."
        )
    return cache, set(normalise(k) for k in cache.get("labels", {}))


def encode_labels(
    labels: list[str],
    *,
    model_name: str,
    pretrained: str,
    templates: list[str],
    device: str,
    batch_size: int,
) -> tuple[np.ndarray, int]:
    """Run open_clip to embed a batch of normalised labels.

    Returns (matrix [n_labels, dim], dim). Each row is L2-normalised; if
    multiple templates are given, the row is the L2-normalised mean of
    the per-template L2-normalised embeddings (the standard OVS
    template-ensemble convention used by OVSeg / CAT-Seg / SAN).
    """
    import open_clip

    model, _, _ = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained
    )
    tokenizer = open_clip.get_tokenizer(model_name)
    model = model.to(device).eval()

    all_rows: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(labels), batch_size):
            batch = labels[start:start + batch_size]
            # Per-template embedding, then ensemble.
            tmpl_embs: list[torch.Tensor] = []
            for tmpl in templates:
                texts = [tmpl.format(label=lbl) for lbl in batch]
                tokens = tokenizer(texts).to(device)
                feats = model.encode_text(tokens).float()
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                tmpl_embs.append(feats)
            mean = torch.stack(tmpl_embs, dim=0).mean(dim=0)
            mean = mean / mean.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            all_rows.append(mean.cpu().numpy())
    matrix = np.concatenate(all_rows, axis=0)
    return matrix.astype(np.float32), int(matrix.shape[1])


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--predictions", type=Path, action="append", default=[],
        help="Predictions JSON to harvest predicted-label strings from. "
             "Pass multiple times to ingest several files.",
    )
    ap.add_argument("--existing-cache", type=Path, default=None)
    ap.add_argument("--model", default="ViT-B-16")
    ap.add_argument("--pretrained", default="laion2b_s34b_b88k")
    ap.add_argument(
        "--prompt-template", action="append", default=None,
        help="Prompt template with literal {label} placeholder. Pass "
             "multiple times to ensemble (mean of L2-normalised "
             "embeddings, re-L2-normalised). Default: "
             '"a photo of a {label}".',
    )
    ap.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument(
        "--out", type=Path,
        default=HERE / "ade_ow_clip_label_cache.json",
    )
    args = ap.parse_args()

    templates = args.prompt_template or DEFAULT_TEMPLATES

    class_labels = collect_class_labels()
    pred_labels = collect_prediction_labels(args.predictions)
    needed = class_labels | pred_labels
    print(f"OW-class labels: {len(class_labels)}")
    print(f"Prediction labels: {len(pred_labels)} "
          f"(from {len(args.predictions)} predictions file(s))")
    print(f"Total unique normalised labels: {len(needed)}")

    existing, already = load_existing_cache(args.existing_cache)
    if existing:
        # Compatibility check: must be same model+templates, otherwise
        # mixing embeddings would silently corrupt cosine ranks.
        prior_model = (existing.get("model"), existing.get("pretrained"))
        if prior_model != (args.model, args.pretrained):
            raise SystemExit(
                f"--existing-cache built with model={prior_model}, "
                f"refusing to mix with current "
                f"({args.model}, {args.pretrained})."
            )
        if existing.get("prompt_templates") != templates:
            raise SystemExit(
                "--existing-cache built with prompt_templates="
                f"{existing.get('prompt_templates')!r}, refusing to "
                f"mix with current {templates!r}."
            )
        print(f"Reusing {len(already)} cached labels from "
              f"{args.existing_cache}")
    new_labels = sorted(needed - already)
    print(f"Need to embed {len(new_labels)} new labels.")

    if new_labels:
        print(f"Loading open_clip {args.model} ({args.pretrained}) "
              f"on {args.device}...")
        matrix, dim = encode_labels(
            new_labels,
            model_name=args.model,
            pretrained=args.pretrained,
            templates=templates,
            device=args.device,
            batch_size=args.batch_size,
        )
    else:
        matrix, dim = (
            np.zeros((0, existing.get("dim", 0)), dtype=np.float32),
            existing.get("dim", 0),
        )

    # Merge: existing labels + new labels. Sorted for byte-determinism.
    merged_labels: dict[str, list[float]] = dict(existing.get("labels", {}))
    for lbl, row in zip(new_labels, matrix):
        merged_labels[lbl] = row.tolist()
    merged_labels = dict(sorted(merged_labels.items()))

    payload = {
        "format": "ade_ow_clip_label_cache/v1",
        "model": args.model,
        "pretrained": args.pretrained,
        "prompt_templates": templates,
        "dim": dim or (
            len(next(iter(merged_labels.values())))
            if merged_labels else 0
        ),
        "n_labels": len(merged_labels),
        "labels": merged_labels,
    }
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"Wrote {args.out}  ({payload['n_labels']} labels, "
          f"dim={payload['dim']})")


if __name__ == "__main__":
    main()
