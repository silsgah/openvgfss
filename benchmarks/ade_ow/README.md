# ADE-OW: Held-out class list for OW-GFSS

This directory ships the held-out class list for **ADE-OW**, the
held-out subset of ADE-20K used to evaluate Open-World GFSS (paper:
`paper/NEURIPS.md` §2.3).

## What this is

A list of 26 ADE-20K (150-class scene-parsing split) classes that do
**not** appear among the union of:

- **COCO-stuff** (181 thing+stuff labels)
- **Pascal VOC** (20 foreground classes)
- **ImageNet-1k** (1000 classes)

via WordNet synset-lemma overlap. These are the classes a CLIP/SAM/SD
pretraining vocabulary is *least* likely to have seen as labels, and
therefore the cleanest probe of open-world segmentation behaviour.

## Files

| File | Description |
|---|---|
| `ade_ow_classes.json` | The 26 ADE-OW classes with metadata. **Cite this file from §2.3 of the paper.** |
| `ade_ow_rejected.json` | The 124 ADE classes that were filtered out, with overlap reasons (for transparency). |
| `build_ade_ow.py` | Class-list filter script — reproducible, runs in seconds on CPU. |
| `build_ade_ow_val_filter.py` | Val-image filter — keeps ADE val frames containing >=1 pixel of any ADE-OW class. Requires the ADE-20K val annotations on disk. Produces `ade_ow_val_images.json`. |
| `build_ade_ow_stream_order.py` | Stream-order spec (NEURIPS.md §2.2/§5/§7) — produces deterministic `random` (seeded) and `frequency-sorted` (rare-classes-first, the §7 adversarial) orderings over the kept val images, with pre-computed `first_occurrence_t` per class for the scoring harness. Produces `ade_ow_stream_{mode}[_seedNNN].json`. |
| `build_ade_ow_score.py` | Scoring harness (NEURIPS.md §2.2 lines 57-58) — three reportable mIoUs (**strict** tau=1.0, **lenient** tau=0.85 via CLIP-cosine cache, **mask-only** geometric upper bound) each split into first-occurrence vs repeat per the stream. Predictions ingested as COCO-RLE per instance. Produces `ade_ow_score_{stream-stem}.json`. |
| `build_ade_ow_clip_cache.py` | CLIP label-embedding cache builder (companion to the scoring harness). Harvests labels from `ade_ow_classes.json` + (optional) `--predictions` files, encodes them via `open_clip` (default `ViT-B-16` + `laion2b_s34b_b88k`) under a templated prompt (`"a photo of a {label}"` default; multi-template ensemble supported). Produces `ade_ow_clip_label_cache.json` — committed alongside predictions for reproducibility. |
| `objectInfo150.csv` | ADE150 source ([CSAILVision/sceneparsing](https://github.com/CSAILVision/sceneparsing)). |
| `cocostuff_labels.txt` | COCO-stuff source ([nightrome/cocostuff](https://github.com/nightrome/cocostuff)). |
| `imagenet1k_class_index.json` | IN-1k synset-name source. |

## Filter rule (cite this in the paper)

> An ADE150 class is dropped if any of its `;`-separated synonyms shares
> a WordNet noun-synset lemma with any label from COCO-stuff, Pascal
> VOC, or ImageNet-1k. WordNet matching uses **direct synset lemmas
> only** (no hypernym/hyponym expansion). For COCO-stuff alone, the
> compound `{class}-other` / `{class}-stuff` / `{class}-merged` labels
> are additionally decomposed into their whitespace tokens, so that
> `sky-other` contributes the lemma `sky`. IN-1k and VOC labels are
> kept as wholes — `table_lamp` does *not* leak the bare class `lamp`.

## Why not 30 classes?

NEURIPS.md §2.3 originally specified "30 classes". The strict filter
yields **26** survivors. We ship all 26 rather than relax the filter
to hit a round number. **Update §2.3 of NEURIPS.md to "26 classes"
when revising the draft.**

## Provenance and reproducibility

```bash
cd owgfss/benchmarks/ade_ow
pip install nltk
python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
python build_ade_ow.py
```

The CSV at `objectInfo150.csv` from CSAILVision has an upstream
mangling bug on rows where the original Name field contained both `;`
(synonym separator) and a space (multi-word synonym): spaces became
semicolons. We patch the **display** names of the affected surviving
rows in `ADE150_NAME_OVERRIDES` (rows 18, 50, 74, 88, 97, 106, 113,
121, 148). The **filter logic** is robust to the mangled form because
WordNet lookup operates on each whitespace token.

## Val-image filter

Run after fetching ADE-20K (the dataset is not shipped with this repo):

```bash
python build_ade_ow_val_filter.py \
    --ade-val-dir /path/to/ADEChallengeData2016/annotations/validation
# default: --min-pixels 1 (keep image if it contains >=1 pixel of any
# ADE-OW class). Override with --min-pixels N to require a denser
# presence.
```

Output: `ade_ow_val_images.json`, listing kept val frames with their
per-class pixel counts (sorted by filename). The manifest is consumed
by the stream-order spec and the scoring harness. The script emits a
warning at run time if any ADE-OW class has zero val images (those
classes would be unevaluable and need to be dropped from
`ade_ow_classes.json`).

## Stream-order spec

Run after the val-image filter has produced `ade_ow_val_images.json`:

```bash
# §7-paper convention: 3-5 random seeds for mean +/- std reporting
python build_ade_ow_stream_order.py --mode random --seed 1 --seed 2 --seed 3
# §7 adversarial (rare classes first, repeated never)
python build_ade_ow_stream_order.py --mode frequency-sorted
```

Each invocation emits one JSON per ordering (`ade_ow_stream_random_seed001.json`,
..., `ade_ow_stream_frequency_sorted.json`). Each manifest contains the
ordered stream of frames *and* the pre-computed `first_occurrence_t`
map (ADE class id → first frame index t at which that class appears),
so the scoring harness (item 3) does not have to reimplement the
first-vs-repeat split. A non-empty `classes_never_seen` would mean some
OW class is unevaluable under that stream — should never trigger if
the val-image filter's `unevaluable_classes` field is empty.

## Scoring harness

Run after model predictions are written in the `ade_ow_predictions/v1`
schema (see the docstring of `build_ade_ow_score.py` for the JSON
shape). Strict + mask-only need no extra deps:

```bash
python build_ade_ow_score.py \
    --predictions /path/to/preds.json \
    --stream      ade_ow_stream_random_seed001.json \
    --ade-val-dir /path/to/ADEChallengeData2016/annotations/validation
```

Lenient (CLIP-cosine, tau=0.85, the §2.2 line-57 default) requires a
pre-computed label-embedding cache covering every OW class synonym AND
every predicted label string observed in the predictions file. Build
the cache once, commit it alongside the predictions:

```bash
# Build the cache (default: open_clip ViT-B-16 + laion2b_s34b_b88k,
# single template "a photo of a {label}").
python build_ade_ow_clip_cache.py --predictions /path/to/preds.json

# Score lenient using the cache.
python build_ade_ow_score.py \
    --predictions ...  --stream ...  --ade-val-dir ... \
    --clip-cache ade_ow_clip_label_cache.json \
    --clip-tau 0.85
```

The cache builder is decoupled from the scoring harness so the harness
stays CLIP-free and CPU-runnable, and so scoring is reproducible from
just the cache file (no model download / version drift between scoring
runs). The cache is invalidated if `--model`, `--pretrained`, or
`--prompt-template` change — the builder refuses to mix embeddings.

**Threshold caveat.** Empirically, with `ViT-B-16 / laion2b_s34b_b88k`
and the default single-template prompt, `cos("lamp", "computer") ~
0.82` — uncomfortably close to the committed tau=0.85. Template
ensembling (pass `--prompt-template` repeatedly) typically lowers
off-class cosines uniformly and sharpens the threshold. The paper's
commitment to tau=0.85 should be re-examined once real predictions
exist; sweeping `--clip-tau` over {0.70, 0.80, 0.85, 0.90} in the
scoring harness is cheap.

The scoring harness reports:

- `miou_strict_{first,repeat}` — exact label match (tau=1.0)
- `miou_lenient_{first,repeat}` — CLIP-cosine >= tau (if cache provided)
- `miou_maskonly_{first,repeat}` — geometric upper bound, labels ignored
- `gap_{scorer}_repeat_minus_first` — the headline §2.2 number

## What's NOT in this artifact (next steps)

This artifact ships the held-out class list, the val-image filter, the
stream-order spec, and the scoring harness. To turn it into a working
benchmark we still need:

1. ~~Val-image filter.~~ **Done — `build_ade_ow_val_filter.py` (2026-05-07).**
2. ~~Stream-order spec.~~ **Done — `build_ade_ow_stream_order.py` (2026-05-07).**
3. ~~Scoring harness.~~ **Done — `build_ade_ow_score.py` (2026-05-07).**
   ~~CLIP cache builder.~~ **Done — `build_ade_ow_clip_cache.py` (2026-05-07).**
4. The companion **LVIS-rare-OW** spec (NEURIPS.md §2.3).

These are tracked separately and don't block the class list itself.
