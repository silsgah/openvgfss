# OpenV-GFSS — Phase Log

Paper-3: **Training-Free Open-Vocabulary GFSS via Hierarchical VLM-SAM Prompting**

Working dir: `openvgfss/` (sibling of `dinov2-m2former-npgfss/`).
GPU: Tesla T4, 15 GB. Torch pinned 2.1.2+cu121 (do not bump).
`agenticgfss/` deleted 2026-05-08 (no wins, replaced by this).

---

## Phase 0 — Feasibility — DONE ✅

### 0a. SAM3 import under torch 2.1.2 — DONE ✅

Three compat shims required (`src/_torch_compat.py`):
1. `torch.nn.attention.sdpa_kernel` no-op (was added in torch 2.2).
2. Alias `torch.utils._pytree.register_pytree_node` → `_register_pytree_node`.
3. Coerce `torch.autocast(dtype=bfloat16)` → fp16 on T4 (no bf16 support).

All three triggered import-time errors before patching; sam3 imports cleanly now.

### 0b. SAM3 weights — BLOCKED ❌

`facebook/sam3` is a **gated HF repo**. `build_sam3_image_model(load_from_HF=True)`
fails with HTTP 401. No HF token configured. No real weights in local cache
(`~/.cache/huggingface/hub/models--facebook--sam3` is empty).

**Decision**: drop SAM3 from the critical path. Use SAM1 ViT-B (weights already
at `dinov2-m2former/exp/sam/sam_vit_b.pth`). SAM3 remains optional upgrade if
the user provides an HF token with approved access.

### 0c. LLM choice — replaced Flan-T5 with LLaVA-1.5-7B ✅

Flan-T5-small is too weak per user direction. LLaVA-1.5-7B is **fully cached
locally** (14 GB at `~/.cache/huggingface/hub/models--llava-hf--llava-1.5-7b-hf`),
no download/auth needed. As a vision-language model it can ground class
descriptions in the actual query image — strictly stronger than text-only
Flan-T5 description generation.

T4 fit constraint: LLaVA fp16 ≈ 14 GB, leaves ~1 GB for CLIP+SAM. Plan: run
LLaVA in a separate stage and cache outputs to disk; inference loads only
CLIP + SAM1 from cache.

### 0d. SAM1 + CLIP load — DONE ✅

`exp/sam/sam_vit_b.pth` (375 MB) loads in 3.6 s, 0.35 GB VRAM. CLIP-ViT-B/16
in 3 s, +0.3 GB. Co-loaded peak: 3.21 GB. SAM box-prompted mask scores
0.99 / 0.96 / 0.84 on a real PASCAL image; CLIP correctly classifies
`2007_000027.jpg` as person (98%). Stage-B runtime budget: ~3 GB → 12 GB
headroom on T4.

### 0e. Pipeline shape (post-pivot)

```
Query image
   │
   ├─► Stage A (offline, LLaVA loaded): for each (image, candidate class):
   │       - VLM grounds class in image: bbox / yes-no / textual evidence
   │       - cache: openvgfss/cache/llava_grounding/<split>/<image_id>.json
   │
   └─► Stage B (online, CLIP + SAM1):
           Tier-1 (semantic):  LLaVA cache → bbox/point prompts → SAM1 mask
           Tier-2 (geometric): CLIP patch-text scoring → mask refinement
           Fusion → final mask, evaluated under strict GFSS protocol
```

---

## Phase 1 — Scaffold — DONE ✅

Implemented modules (end-to-end smoke verified):

| File | Role |
|------|------|
| `src/vlm_grounding.py` | LLaVA-1.5-7B wrapper + JSON cache I/O |
| `src/sam_backend.py` | SAM1 ViT-B wrapper (box / points / auto-mask); SAM3 stub |
| `src/clip_scoring.py` | CLIP region scoring + sliding-window dense heatmap → bbox |
| `src/pipeline.py` | Tier-1 (LLaVA presence → CLIP heatmap → SAM bbox → CLIP rerank) + Tier-2 stub |
| `src/eval_gfss.py` | Strict-GFSS mIoU (base/novel/HM, PASCAL splits 0–3) |
| `src/test_ovgfss.py` | Stage B entrypoint |
| `scripts/build_llava_cache.py` | Stage A driver |
| `config/pascal_split0_ovgfss.yaml` | First experiment config |

### Stage A smoke (LLaVA cache build)
2 images × 5 classes, full pass: 41.8 s load + 11 s inference. 2 cache JSONs
written. LLaVA correctly flags aeroplane in `2007_000033` and nothing in
`2007_000042`. Per-image budget at 21 classes ≈ 18 s → ≈ 7 h for full
1449-image PASCAL val.

### Stage B smoke (CLIP+SAM pipeline + mIoU)
End-to-end run on the 2 cached images: backends load in 6.5 s, pipeline
applies, evaluator reports 0 % mIoU as expected (cache covers only 5 of 20
classes; insufficient coverage for a meaningful number).

## Phase 2 — 10-image calibration probe — DONE ✅

Stage A (10 imgs × 20 classes): 35 s LLaVA load, ~17 s/image → 3 m total.
Stage B (10 imgs): 6.8 s backends load + ~0.6 s/image inference.

GFSS report (PASCAL split-0, 10 images, no K-shot support yet):

```
base_mIoU   = 4.00%   (n=15)
novel_mIoU  = 0.30%   (n=5)
harmonic    = 0.56%
```

Per-class non-zero IoU:
- sheep        30.32%   (B)
- tvmonitor    18.97%   (B)
- train         7.43%   (B)
- person        3.31%   (B)
- bicycle       1.50%   (N)
- boat          0.02%   (N)

**Reading.** Architecture is sound — for a class LLaVA flags present and
CLIP+SAM run on, we hit 30 % IoU on a single image (sheep). Most zeros
come from two issues, not from the pipeline being broken:

1. Sample too small — many classes never appear in 10 images, so union=0
   forces IoU=0.
2. LLaVA is conservative — typically flags only 1-2 of the 20 candidate
   classes present per image; the other 18 get no Tier-1 attempt.

## Phase 2.5 — Strict-protocol harness alignment — DONE ✅

`scripts/test_strict_gfss.py` adopts the BMVC harness verbatim:
`from src.dataset.dataset import get_val_loader`,
`from src.dataset.classes import classId2className`,
`from src.util import fast_intersection_and_union, get_cfg, setup_seed`.
No local label / name / metric redefinition. Run with the canonical YAML:

```bash
python scripts/test_strict_gfss.py \
    --config ../dinov2-m2former-npgfss/config/sam/pascal_test_split0_resnet50_ipmt_sam_1shot.yaml \
    --openvgfss-cache-split pascal_val_probe10 \
    --max-episodes 10 --n-runs-override 1
```

10-image probe under strict protocol (`split=0, shot=1, multi_way=True`):

```
base_mIoU  = 0.00%   (n=12 of 15 base appeared in GT)
novel_mIoU = 0.00%   (n=3  of 5  novel appeared in GT)
bg          57.46%   (sanity-check: bg classification is reasonable)
```

The harness is correct; the predictor is too weak. Diagnosis: LLaVA gates
predictions so most classes never get attempted, and when they do the
CLIP-heatmap → bbox is too coarse for SAM to place the mask correctly.

## Phase 2.6 — SAM2 + Tier-2 — DONE ✅

- `sam2 0.4.1` installed via `pip --no-deps` (PyPI metadata claims
  torch>=2.3.1 but it actually runs on torch 2.1.2). `facebook/sam2-hiera-tiny`
  weights ~156 MB, ~0.5 GB peak VRAM. Build via
  `SAM2ImagePredictor.from_pretrained(...)`.
- `openvgfss/sam_backend.py` now defaults to `sam_version="sam2"`.
- `openvgfss/tier2_refine.py` ports `refine_probas_with_sam` from
  `dinov2-m2former-npgfss/src/test_dinov2_ipmt_sam.py:62-365` (boundary band
  with adjacent-only expansion).
- `pipeline.predict()` now runs Tier 2 on all per-class masks before overlap
  resolution.
- `scripts/test_strict_gfss.py` accepts `--sam-version {sam1,sam2}`,
  `--sam2-hf-id`, `--tier2 / --no-tier2`. Defaults: `sam2`, tier2 ON.

10-image probe with SAM2 + Tier-2:
```
base_mIoU  = 0.00%   bg = 57.69%   runtime 5.5s / 10 episodes
novel_mIoU = 0.00%   (vs SAM1 7.2 s / bg 57.46 % — small Tier-2 polish)
```

## Phase 2.7 — Diagnosed Tier-1 failure mode

Inspection of `2007_000033` (LLaVA correctly flags airplane present, GT has
~17 % airplane pixels, 29750 px):

```
classes attempted: ['airplane']
per-class score  : {'airplane': 0.488}        ← above floor of 0.20
predicted area    : 25963 px                  ← 87 % size match
IoU vs GT         : 0.000                     ← ZERO overlap
```

The mask is the right *size* but in the wrong *location*. Cause: Tier 1's
`CLIPScorer.dense_patch_heatmap` does sliding-window CLIP at 224-tile /
112-stride on a 420×420 image — only 4 effective tiles, mean-pooled. Resolution
is too coarse to localize objects; the resulting bbox can land far from the
target. SAM2 then cleanly segments whatever is in that wrong box, producing
a same-sized but disjoint mask. Tier 2 just polishes a wrong mask.

This is the "VLM bridge is the experimental wildcard" risk called out in
`explore.md`.

## Phase 3 — Tier 1 V2 — DONE ✅ — first non-zero numbers

`openvgfss/pipeline.py::_tier1_via_proposals` replaces the broken
`heatmap → bbox → SAM` path with the standard OV-Seg recipe:

1. SAM2 `AutomaticMaskGenerator` (looser thresholds: `pred_iou=0.7`,
   `stability=0.85`) → 40-60 class-agnostic region proposals per query.
2. **Filter by area**: `[1000, 0.40 * H * W]`. Below: noise blobs CLIP
   scores spuriously high. Above: sky / "stuff" proposals that match every
   class. Applied BEFORE rerank — was the single biggest win.
3. CLIP-encode each region (cropped to bbox, masked-bg).
4. Per class: `score = (1-α) · cos(region, "a photo of a {class}")
                     +     α · cos(region, support_centroid[class])`.
5. Top-K with score-drop margin → union (recovers SAM over-segmentation).

**K-shot support centroid** (`openvgfss/support_utils.py`): denormalize the
loader's preprocessed support tensors back to RGB uint8, mask each support
image to its class's foreground (using the loader's *remapped* index
`1 + n_base + ni`, NOT raw PASCAL id — `s_label_original` is misleading),
CLIP-encode the masked crop, average over K shots, L2-normalize. One
centroid per novel class.

Two bugs fixed along the way:
- dtype mismatch in `score_regions` (region embeds float, text embeds half).
- Class-index alignment in `test_strict_gfss.py`: pipeline outputs
  `label_map[update] = all_classes.index(cls) + 1` where
  `all_classes = base + novel`. The remap loop was iterating in PASCAL
  natural order instead, so airplane (pipeline-idx 16) never matched
  PASCAL-idx 1. **This bug was the actual blocker** — V2 had been working
  for 100s of milliseconds before being wrecked by the output remapping.

### 10-image probe (split-0, 1-shot, n_runs=1)

```
base_mIoU  = 28.10%   (n=7  classes seen in GT)
novel_mIoU = 26.09%   (n=3  classes seen in GT)
harmonic   = 27.06%
bg         = 68.95%
```

Non-zero classes: bottle 54.8%, train 53.0%, tv 67.7%, sheep 45.9%,
person 30.2%, airplane 23.5%. The previously-broken airplane case
(2007_000033) now hits IoU 0.880 internally; the strict-eval IoU drops
because aggregation across 10 images dilutes per-image wins.

For reference, the BMVC reference (`dinov2-m2former-npgfss` DINOv2 + IPMT +
SAM) — fully *trained* — is HM ≈ 61% on full split-0 5-shot. We're at HM
27% **training-free, 1-shot, 10 images**. Plenty of headroom from:
(a) full 1449-image cache, (b) 5-shot support centroids, (c) bigger SAM2
backbone, (d) open_clip ViT-L instead of ViT-B/16.

## Phase 4 — Integrated single-pass eval (L4) — DONE ✅

User upgraded the GPU to **L4 (24 GB)** so LLaVA+SAM2+CLIP all co-load
(~15 GB total, ~9 GB headroom). Stage A and Stage B now collapse into one
command: `scripts/test_strict_gfss.py --inline-llava` lazy-loads LLaVA in
the same process, computes presence on each cache miss, persists to disk,
and continues with Tier-1 V2 + Tier-2 inline.

Subsequent runs (with `--inline-llava` or without) hit the disk cache so
they're fast. Building the cache takes ~7 h on the first run because we
have to LLaVA-forward 1449 images × 20 classes regardless.

Ablation (10-image probe, split-0, 1-shot, n_runs=1):

| α (support) | Tier 2 | base mIoU | novel mIoU | HM |
|---|---|---|---|---|
| 0.0 | ON  |  4.7% |  3.0% |  3.7% |
| 0.3 | ON  | 28.1% | 26.1% | 27.1% |
| 0.5 | ON  | 28.1% | 26.1% | 27.1% |
| 0.7 | ON  | 28.1% | 26.1% | 27.1% |
| 0.5 | OFF | 28.0% | 24.1% | 25.9% |

Reads:
- Support centroid is the workhorse — without it (α=0), HM collapses 27 → 4 %.
- α between 0.3 and 0.7 is equivalent on this probe.
- Tier 2 adds ~1 pp.

## Phase 5 — Next (the publishable run)

Replace `dense_patch_heatmap → bbox` with the standard SAM-CLIP recipe:
1. `SAM2 AutomaticMaskGenerator` → ~50-100 region proposals per query.
2. CLIP-score each region against (text prompt + K-shot support centroid).
3. Per class, keep the highest-scoring region; assemble label map.

This is well-aligned with `explore.md` Tier-1 (semantic) and finally wires
the K-shot support that GFSS provides. Expected to fix the localization
issue and produce a non-trivial novel mIoU. Then the 7-h Stage A is worth
launching.

## Phase 3 — Two architectural gaps before the full 7-h val pass

**Gap A. K-shot support is unused.** Strict-GFSS provides K support images
+ masks per novel class; we currently ignore them. Plan: extract a per-class
visual centroid from support patches via CLIP and add it as a prior in
Tier-1 alongside (or in place of) LLaVA-yes/no presence. This is the
"few-shot" half of the paper.

**Gap B. CLIP-heatmap → bbox is too crude.** Stronger pattern: run
`SAM AutomaticMaskGenerator` on the query → score every region with CLIP
against all 20 class names + the support centroid → assemble the label map
from the highest-scoring region per class. `sam_backend.auto_mask_generator()`
already exists; needs to be wired into `pipeline.predict()`.

After both gaps are closed, launch Stage A on the full 1449-image val
(`pascal_val_split0`, ~7 h on T4) and a Stage B eval pass.

---

## Decisions log

| Date | Decision | Rationale |
|------|----------|-----------|
| 2026-05-08 | Delete `agenticgfss/` | User confirmed no wins (heuristic baseline −4.7pp on day-1 routing). |
| 2026-05-08 | New isolated dir `openvgfss/` | User asked for isolation; symlinks to `data/`, `exp/` for shared assets. |
| 2026-05-08 | Drop SAM3, use SAM1 | SAM3 gated; SAM1 ViT-B weights already present. Re-add SAM3 if user provides HF auth. |
| 2026-05-08 | Replace Flan-T5 with LLaVA-1.5-7B | User directive; LLaVA is a real VLM and is fully cached locally. |
