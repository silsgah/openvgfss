"""
Score ADE-OW predictions for OW-GFSS (NEURIPS.md §2.2).

Reports three flavours of mIoU committed in §2.2 lines 57-58:
  - **strict** (tau=1.0, exact label match after normalisation)
  - **lenient** (tau=0.85 on CLIP text-embedding cosine; requires a
    label-embedding cache, see --clip-cache)
  - **mask-only** (geometric upper bound; predicted labels ignored)

Each is split into **first-occurrence** vs **repeat** per the
stream-order manifest: for each ADE-OW class c, the relevant frames
are those where c appears in the ground-truth annotation. The first
such frame contributes to first-occurrence IoU; all later such frames
contribute to repeat IoU.

Per-class IoU is sum-of-intersections over sum-of-unions (frame-pooled,
not per-frame averaged), so small classes are not unstable. mIoU is
the mean over evaluable classes; mask-only "FP" is zero by construction
because the geometric upper bound counts any prediction overlapping a
GT pixel as correctly localising whatever class is at that pixel.

Inputs:
    --predictions PATH   ade_ow_predictions/v1 JSON (see schema below)
    --stream PATH        ade_ow_stream_*.json from build_ade_ow_stream_order.py
    --ade-val-dir PATH   ADE val annotation dir (for ground-truth PNGs)
    --clip-cache PATH    (optional) ade_ow_clip_label_cache/v1 JSON
                         enabling tau<1.0 lenient matching
    --clip-tau FLOAT     (default 0.85) cosine threshold for lenient
    --out PATH           (default ade_ow_score_<stream-stem>.json)

Predictions schema:
    {
      "format": "ade_ow_predictions/v1",
      "frames": {
        "ADE_val_NNNNNNNN.png": {
          "H": int, "W": int,
          "instances": [
            {"label": str,
             "score": float,
             "rle": {"size": [H,W], "counts": str}}    # pycocotools RLE
          ]
        }, ...
      }
    }

CLIP cache schema:
    {
      "format": "ade_ow_clip_label_cache/v1",
      "model": str,
      "dim": int,
      "labels": {label: [floats; vectors NOT necessarily L2-normalised]}
    }
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as cocomask

HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------- normalise

def normalise(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[\-_/]", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


# ------------------------------------------------------------ label matchers

class StrictMatcher:
    """tau=1.0: predicted label matches an OW class iff its normalised
    form equals one of that class's normalised synonyms.
    """

    def __init__(self, ow_classes: list[dict]):
        self._idx_for: dict[str, int] = {}
        for c in ow_classes:
            for syn in c["synonyms"]:
                self._idx_for[normalise(syn)] = c["class_id"]
            # The ';'-separated raw name is also a valid match key.
            self._idx_for[normalise(c["name"])] = c["class_id"]

    def __call__(self, label: str) -> int | None:
        return self._idx_for.get(normalise(label))


class CLIPCacheMatcher:
    """Pre-computed-cache cosine matcher (NEURIPS.md §2.2 line 57).

    Matches predicted label l_k to OW class c iff
        max_{s in synonyms(c)} cos(emb[l_k], emb[s]) >= tau.
    Uses cached vectors only — the cache must contain entries for every
    predicted label observed AND for every synonym of every OW class.
    Missing labels fall through unmatched (defensive — open-vocabulary
    predictions might use unseen strings).
    """

    def __init__(
        self,
        ow_classes: list[dict],
        cache: dict,
        tau: float,
    ):
        self.tau = tau
        labels = cache.get("labels", {})
        if not labels:
            raise ValueError("CLIP cache has no 'labels' entry")
        # Pre-normalise to unit length once; stack into (n_labels, dim).
        self._label_to_row: dict[str, int] = {}
        rows: list[np.ndarray] = []
        for raw, vec in labels.items():
            v = np.asarray(vec, dtype=np.float32)
            n = float(np.linalg.norm(v))
            if n > 0:
                v = v / n
            self._label_to_row[normalise(raw)] = len(rows)
            rows.append(v)
        self._matrix = np.stack(rows, axis=0)
        # For each OW class, the set of cache rows for its synonyms.
        self._class_rows: dict[int, np.ndarray] = {}
        for c in ow_classes:
            keys = set(normalise(s) for s in c["synonyms"])
            keys.add(normalise(c["name"]))
            row_ids = sorted(
                self._label_to_row[k]
                for k in keys
                if k in self._label_to_row
            )
            if row_ids:
                self._class_rows[c["class_id"]] = np.array(
                    row_ids, dtype=np.int64
                )

    def __call__(self, label: str) -> int | None:
        key = normalise(label)
        row_id = self._label_to_row.get(key)
        if row_id is None:
            return None
        v = self._matrix[row_id]
        # cosine to every cached label, restricted per-class to the
        # synonym rows we captured above.
        best_idx, best_sim = None, -1.0
        for class_id, rows in self._class_rows.items():
            sims = self._matrix[rows] @ v  # already unit-norm
            top = float(sims.max())
            if top > best_sim:
                best_sim = top
                best_idx = class_id
        if best_idx is None or best_sim < self.tau:
            return None
        return best_idx


# ------------------------------------------------------ per-class accumulator

class ClassAccum:
    """Per-class TP/FP/FN counters for strict/lenient/mask-only,
    split into first-occurrence vs repeat frames."""

    SCORERS = ("strict", "lenient", "maskonly")
    SPLITS = ("first", "repeat")

    def __init__(self):
        self.tp: dict[tuple[str, str], int] = {
            (sc, sp): 0 for sc in self.SCORERS for sp in self.SPLITS
        }
        self.fp: dict[tuple[str, str], int] = {
            (sc, sp): 0 for sc in self.SCORERS for sp in self.SPLITS
        }
        self.fn: dict[tuple[str, str], int] = {
            (sc, sp): 0 for sc in self.SCORERS for sp in self.SPLITS
        }
        self.n_frames: dict[str, int] = {sp: 0 for sp in self.SPLITS}

    def iou(self, scorer: str, split: str) -> float | None:
        denom = (
            self.tp[(scorer, split)]
            + self.fp[(scorer, split)]
            + self.fn[(scorer, split)]
        )
        if denom == 0:
            return None
        return self.tp[(scorer, split)] / denom


# ------------------------------------------------------ frame painters

def paint_pred_idx_map(
    instances: list[dict],
    H: int,
    W: int,
    matcher,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (pred_id_map, covered).

    pred_id_map[h,w] = matched ADE-OW class id at (h,w), or 0 if no
    matched prediction. Resolves overlaps by score descending: highest-
    scoring matched instance wins; later (lower-score) matched
    instances only paint pixels not yet claimed.

    covered[h,w] = True iff ANY predicted instance (matched or not)
    covers (h,w). Used for mask-only scoring — labels ignored.
    """
    pred_id = np.zeros((H, W), dtype=np.int32)
    covered = np.zeros((H, W), dtype=bool)
    # Decode masks once, sort by score descending for paint priority.
    decoded = []
    for inst in instances:
        rle = inst["rle"]
        # pycocotools needs bytes for 'counts'.
        rle = {"size": rle["size"], "counts": rle["counts"].encode("ascii")
               if isinstance(rle["counts"], str) else rle["counts"]}
        m = cocomask.decode(rle).astype(bool)
        if m.shape != (H, W):
            raise ValueError(
                f"Instance mask shape {m.shape} != frame ({H},{W})"
            )
        decoded.append((float(inst.get("score", 0.0)), inst["label"], m))
    decoded.sort(key=lambda t: -t[0])
    for _score, label, m in decoded:
        covered |= m
        idx = matcher(label)
        if idx is None:
            continue
        # Paint only pixels not yet claimed by a higher-scoring matched
        # instance.
        unclaimed = m & (pred_id == 0)
        if unclaimed.any():
            pred_id[unclaimed] = idx
    return pred_id, covered


# ------------------------------------------------------ stream walking

def build_per_class_schedule(
    stream: list[dict], ow_class_ids: list[int]
) -> dict[int, list[int]]:
    """For each OW class c, the ordered list of t (1-indexed) at which
    c appears in any frame's `present_classes` (the val-image filter
    populated this from GT). Used to split frames into first vs repeat.
    """
    sched: dict[int, list[int]] = {idx: [] for idx in ow_class_ids}
    for item in stream:
        for c in item["present_classes"]:
            idx = int(c["class_id"])
            if idx in sched:
                sched[idx].append(int(item["t"]))
    return sched


def split_for_class(schedule: list[int]) -> tuple[set[int], set[int]]:
    """(first-occurrence frames, repeat frames). first is at most one t."""
    if not schedule:
        return set(), set()
    return {schedule[0]}, set(schedule[1:])


# ------------------------------------------------------ main scoring loop

def score(
    *,
    predictions: dict,
    stream: dict,
    gt_dir: Path,
    ow_classes: list[dict],
    matchers: dict[str, object],  # name -> matcher | None ; None means skip
) -> dict:
    ow_class_ids = list(stream["ow_class_ids"])
    ow_class_id_set = set(ow_class_ids)
    accums: dict[int, ClassAccum] = {idx: ClassAccum() for idx in ow_class_ids}

    schedule = build_per_class_schedule(stream["stream"], ow_class_ids)
    splits = {idx: split_for_class(schedule[idx]) for idx in ow_class_ids}

    pred_frames = predictions.get("frames", {})
    n_frames_with_predictions = 0
    n_frames_scored = 0

    for item in stream["stream"]:
        t = int(item["t"])
        fname = item["filename"]
        gt_path = gt_dir / fname
        if not gt_path.exists():
            raise FileNotFoundError(
                f"Ground-truth annotation not found: {gt_path}"
            )
        gt = np.asarray(Image.open(gt_path), dtype=np.int32)
        H, W = gt.shape

        # Pre-mask GT to OW classes only (other pixels never count for
        # any OW class).
        gt_ow_mask_by_class: dict[int, np.ndarray] = {}
        for idx in ow_class_id_set:
            m = (gt == idx)
            if m.any():
                gt_ow_mask_by_class[idx] = m

        frame_pred = pred_frames.get(fname)
        if frame_pred is None:
            # No prediction => everything is FN for any class present.
            covered = np.zeros((H, W), dtype=bool)
            pred_id_strict = np.zeros((H, W), dtype=np.int32)
            pred_id_lenient = np.zeros((H, W), dtype=np.int32)
        else:
            n_frames_with_predictions += 1
            if frame_pred["H"] != H or frame_pred["W"] != W:
                raise ValueError(
                    f"{fname}: prediction shape "
                    f"({frame_pred['H']},{frame_pred['W']}) != "
                    f"GT shape ({H},{W})"
                )
            instances = frame_pred.get("instances", [])
            pred_id_strict, covered = paint_pred_idx_map(
                instances, H, W, matchers["strict"]
            )
            if matchers.get("lenient") is not None:
                pred_id_lenient, _ = paint_pred_idx_map(
                    instances, H, W, matchers["lenient"]
                )
            else:
                pred_id_lenient = np.zeros((H, W), dtype=np.int32)

        n_frames_scored += 1

        # Per-class accumulation, restricted to classes present in GT.
        for idx, gt_c in gt_ow_mask_by_class.items():
            split_first, split_rest = splits[idx]
            if t in split_first:
                split_name = "first"
            elif t in split_rest:
                split_name = "repeat"
            else:
                # Class is in GT but not in stream's per-class schedule —
                # impossible by construction of build_per_class_schedule,
                # but defend.
                continue
            accums[idx].n_frames[split_name] += 1

            # strict
            ps_c = (pred_id_strict == idx)
            tp = int(np.logical_and(ps_c, gt_c).sum())
            fp = int(np.logical_and(ps_c, ~gt_c).sum())
            fn = int(np.logical_and(~ps_c, gt_c).sum())
            accums[idx].tp[("strict", split_name)] += tp
            accums[idx].fp[("strict", split_name)] += fp
            accums[idx].fn[("strict", split_name)] += fn

            # lenient
            if matchers.get("lenient") is not None:
                pl_c = (pred_id_lenient == idx)
                tp = int(np.logical_and(pl_c, gt_c).sum())
                fp = int(np.logical_and(pl_c, ~gt_c).sum())
                fn = int(np.logical_and(~pl_c, gt_c).sum())
                accums[idx].tp[("lenient", split_name)] += tp
                accums[idx].fp[("lenient", split_name)] += fp
                accums[idx].fn[("lenient", split_name)] += fn

            # mask-only (geometric upper bound; FP=0 by construction)
            tp_mo = int(np.logical_and(covered, gt_c).sum())
            fn_mo = int(np.logical_and(~covered, gt_c).sum())
            accums[idx].tp[("maskonly", split_name)] += tp_mo
            accums[idx].fn[("maskonly", split_name)] += fn_mo
            # FP stays 0

    # ---- aggregate -----------------------------------------------------
    name_for = {c["class_id"]: c["name"] for c in ow_classes}
    per_class: dict[str, dict] = {}
    for idx, acc in accums.items():
        rec: dict = {
            "class_id": idx,
            "name": name_for.get(idx, "?"),
            "n_first_frames": acc.n_frames["first"],
            "n_repeat_frames": acc.n_frames["repeat"],
        }
        for scorer in ClassAccum.SCORERS:
            if scorer == "lenient" and matchers.get("lenient") is None:
                continue
            for split in ClassAccum.SPLITS:
                v = acc.iou(scorer, split)
                rec[f"iou_{scorer}_{split}"] = v
        per_class[str(idx)] = rec

    # mIoU = mean over classes that have a defined IoU in that bucket.
    summary: dict = {}
    for scorer in ClassAccum.SCORERS:
        if scorer == "lenient" and matchers.get("lenient") is None:
            continue
        for split in ClassAccum.SPLITS:
            vals = [
                per_class[k][f"iou_{scorer}_{split}"]
                for k in per_class
                if per_class[k][f"iou_{scorer}_{split}"] is not None
            ]
            summary[f"miou_{scorer}_{split}"] = (
                float(np.mean(vals)) if vals else None
            )
            summary[f"n_classes_{scorer}_{split}"] = len(vals)
        f = summary.get(f"miou_{scorer}_first")
        r = summary.get(f"miou_{scorer}_repeat")
        summary[f"gap_{scorer}_repeat_minus_first"] = (
            (r - f) if (f is not None and r is not None) else None
        )

    return {
        "name": "ADE-OW score",
        "version": "1.0",
        "stream_mode": stream.get("mode"),
        "stream_seed": stream.get("seed"),
        "n_frames_in_stream": len(stream["stream"]),
        "n_frames_scored": n_frames_scored,
        "n_frames_with_predictions": n_frames_with_predictions,
        "scorers_run": [
            s for s in ClassAccum.SCORERS
            if s != "lenient" or matchers.get("lenient") is not None
        ],
        "lenient_tau": (
            matchers["lenient"].tau
            if matchers.get("lenient") is not None
            else None
        ),
        "summary": summary,
        "per_class": per_class,
    }


# ------------------------------------------------------ CLI

def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--stream", type=Path, required=True)
    ap.add_argument("--ade-val-dir", type=Path, required=True)
    ap.add_argument("--clip-cache", type=Path, default=None)
    ap.add_argument("--clip-tau", type=float, default=0.85)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if not args.ade_val_dir.is_dir():
        raise SystemExit(f"--ade-val-dir not found: {args.ade_val_dir}")
    predictions = json.loads(args.predictions.read_text())
    stream = json.loads(args.stream.read_text())

    ow_classes = json.loads(
        (HERE / "ade_ow_classes.json").read_text()
    )["classes"]

    matchers: dict[str, object] = {
        "strict": StrictMatcher(ow_classes),
        "lenient": None,
    }
    if args.clip_cache is not None:
        cache = json.loads(args.clip_cache.read_text())
        matchers["lenient"] = CLIPCacheMatcher(
            ow_classes, cache, tau=args.clip_tau
        )

    report = score(
        predictions=predictions,
        stream=stream,
        gt_dir=args.ade_val_dir,
        ow_classes=ow_classes,
        matchers=matchers,
    )

    out = args.out
    if out is None:
        stem = args.stream.stem.replace("ade_ow_stream_", "")
        out = HERE / f"ade_ow_score_{stem}.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"Wrote {out}")
    s = report["summary"]
    for k in sorted(s):
        if k.startswith("miou_") or k.startswith("gap_"):
            v = s[k]
            shown = f"{v:.4f}" if isinstance(v, float) else str(v)
            print(f"  {k}: {shown}")


if __name__ == "__main__":
    main()
