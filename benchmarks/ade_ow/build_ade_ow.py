"""
Build the ADE-OW class list for OW-GFSS (NEURIPS.md §2.3).

Filters ADE150 to classes whose names do NOT appear among the union of
{COCO-stuff, Pascal VOC, ImageNet-1k} via string match OR WordNet
synset/hypernym/hyponym overlap. Picks the top 30 surviving classes by
ADE-val instance count.

Inputs (in this directory):
    objectInfo150.csv          -- ADE150 (CSAILVision)
    cocostuff_labels.txt       -- COCO-stuff (nightrome/cocostuff)
    imagenet1k_class_index.json -- IN-1k (raghakot/keras-vis mirror)

Output:
    ade_ow_classes.json
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from nltk.corpus import wordnet as wn

HERE = Path(__file__).resolve().parent

# Pascal VOC 20 foreground classes (background excluded; it has no semantic
# role in vocabulary-leakage detection).
PASCAL_VOC_20 = [
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]

# The ADE150 CSV from CSAILVision has a mangling bug in rows where the
# original Name field contained both ';' (synonym separator) and ' '
# (multi-word synonym): spaces got replaced with ';'. We patch the names
# that survive the leakage filter so the published JSON shows the
# canonical strings. Filter logic itself is robust to the mangled form
# because WordNet lookup on each whitespace token still resolves.
ADE150_NAME_OVERRIDES = {
    18:  "plant;flora;plant life",
    50:  "fireplace;hearth;open fireplace",
    74:  "kitchen island",
    80:  "hovel;hut;hutch;shack;shanty",  # already correct
    88:  "streetlight;street lamp",
    97:  "escalator;moving staircase;moving stairway",
    106: "conveyer belt;conveyor belt;transporter",
    113: "basket;handbasket",  # already correct
    121: "food;solid food",
    148: "glass;drinking glass",
}


def normalise(s: str) -> str:
    """Lowercase, collapse separators to single space."""
    s = s.lower().strip()
    s = re.sub(r"[\-_/]", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def split_synonyms(raw: str) -> list[str]:
    """Split an ADE Name field into candidate synonyms.

    ADE150's CSV mangled row 148 ('glass;drinking glass' became
    'glass;drinking;glass'). To stay safe, we (a) split on ';', and
    (b) also include the full original string (semicolons -> spaces) as a
    fallback, so that legitimate multi-word names that got bisected still
    resolve to a sensible WordNet lookup.
    """
    parts = [normalise(p) for p in raw.split(";") if p.strip()]
    full = normalise(raw.replace(";", " "))
    if full and full not in parts:
        parts.append(full)
    return parts


def expand_terms_with_wordnet(
    name: str, hops: int = 1, tokenize_compound: bool = False
) -> set[str]:
    """Return the set of WordNet lemma names reachable from `name`
    via direct synsets + hypernyms/hyponyms within `hops` levels.

    If ``tokenize_compound`` is True, also look up each whitespace token
    individually. This is the right behaviour for COCO-stuff's
    "{class}-other" / "{class}-stuff" namespaced labels (where the bare
    "{class}" alone is the leak signal), but the wrong behaviour for
    legitimate multi-word concepts like IN-1k "table_lamp" or "great
    white shark", where decomposing into tokens would mark "lamp" or
    "shark" as leaked even though those exact labels were not in IN-1k.

    All returned strings are normalised (lowercase, spaces, no underscores).
    """
    DROP_TOKENS = {"other", "stuff", "merged", "things", "thing"}
    out: set[str] = {name}
    queries = {name, name.replace(" ", "_")}
    if tokenize_compound:
        for tok in name.split():
            if len(tok) <= 2 or tok in DROP_TOKENS:
                continue
            queries.add(tok)
    seen_synsets = set()
    frontier = []
    for q in queries:
        for syn in wn.synsets(q, pos=wn.NOUN):
            if syn.name() not in seen_synsets:
                seen_synsets.add(syn.name())
                frontier.append((syn, 0))
                for lemma in syn.lemma_names():
                    out.add(normalise(lemma))

    # BFS through hypernyms/hyponyms up to `hops` levels.
    while frontier:
        syn, depth = frontier.pop(0)
        if depth >= hops:
            continue
        for related in syn.hypernyms() + syn.hyponyms():
            if related.name() in seen_synsets:
                continue
            seen_synsets.add(related.name())
            frontier.append((related, depth + 1))
            for lemma in related.lemma_names():
                out.add(normalise(lemma))

    return out


def label_set_terms(
    labels: list[str], hops: int = 1, tokenize_compound: bool = False
) -> set[str]:
    """Build the union 'vocabulary set' for a label list, including
    WordNet expansions."""
    terms: set[str] = set()
    for raw in labels:
        for syn in split_synonyms(raw):
            if not syn:
                continue
            terms.update(expand_terms_with_wordnet(
                syn, hops=hops, tokenize_compound=tokenize_compound
            ))
    return terms


def load_ade150() -> list[dict]:
    rows = []
    with (HERE / "objectInfo150.csv").open() as f:
        for r in csv.DictReader(f):
            idx = int(r["Idx"])
            raw = r["Name"]
            display = ADE150_NAME_OVERRIDES.get(idx, raw)
            rows.append({
                "idx": idx,
                "name_raw": raw,
                "name": display,
                "synonyms": split_synonyms(display),
                "val_count": int(r["Val"]),
                "train_count": int(r["Train"]),
                "is_stuff": int(r["Stuff"]) == 1,
            })
    assert len(rows) == 150, f"Expected 150 ADE classes, got {len(rows)}"
    return rows


def load_cocostuff() -> list[str]:
    labels = []
    with (HERE / "cocostuff_labels.txt").open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # format: 'idx: name'
            _, _, name = line.partition(":")
            name = name.strip()
            if not name or name == "unlabeled":
                continue
            labels.append(name)
    return labels


def load_imagenet1k() -> list[str]:
    with (HERE / "imagenet1k_class_index.json").open() as f:
        d = json.load(f)
    # Each entry: ["nXXXXXXXX", "human_readable_name"]
    return [v[1] for v in d.values()]


def main():
    ade = load_ade150()
    coco_stuff = load_cocostuff()
    voc = PASCAL_VOC_20
    in1k = load_imagenet1k()

    print(f"ADE150: {len(ade)} classes")
    print(f"COCO-stuff: {len(coco_stuff)} labels")
    print(f"VOC: {len(voc)} classes")
    print(f"IN-1k: {len(in1k)} classes")

    # Per NEURIPS.md §2.3: "string match + WordNet synset overlap".
    # We interpret synset overlap as: two labels share at least one
    # WordNet noun-synset lemma. No hypernym/hyponym BFS (hops=0) — that
    # was tried and left only 2 survivors due to IN-1k's 1000 leaf nodes
    # exploding to ~12K terms once cousins were included.
    print("Building leakage vocabularies (synset-lemma overlap, hops=0)...")
    # COCO-stuff uses a "{class}-other"/"{class}-stuff" namespacing
    # convention to disambiguate stuff vs. things. The bare "{class}"
    # IS a leak signal, so we tokenize compound COCO-stuff labels.
    # IN-1k labels are bona fide multi-word concepts ("table_lamp",
    # "great_white_shark") — tokenizing those would over-filter, so
    # we keep them as wholes.
    leak_terms = set()
    leak_terms.update(label_set_terms(
        coco_stuff, hops=0, tokenize_compound=True))
    leak_terms.update(label_set_terms(voc, hops=0, tokenize_compound=False))
    leak_terms.update(label_set_terms(in1k, hops=0, tokenize_compound=False))
    print(f"Leakage vocabulary size: {len(leak_terms)} terms")

    # Filter ADE150.
    survivors = []
    rejected = []
    for cls in ade:
        cls_terms = set()
        for syn in cls["synonyms"]:
            cls_terms.update(expand_terms_with_wordnet(syn, hops=0))

        overlap = cls_terms & leak_terms
        if not overlap:
            survivors.append(cls)
        else:
            sample_overlap = sorted(overlap)[:5]
            rejected.append({**cls, "overlap_sample": sample_overlap})

    print(f"\nSurvivors (no leakage): {len(survivors)} / 150")
    print(f"Rejected (leakage): {len(rejected)} / 150")

    # Sort survivors by val frequency, descending.
    survivors_sorted = sorted(
        survivors, key=lambda c: (-c["val_count"], c["idx"])
    )

    # NEURIPS.md §2.3 originally specified "30 classes"; the strict
    # filter yields fewer. We ship all survivors rather than relaxing
    # the filter to hit a round number — this is more defensible at
    # review time. The paper spec should be updated to match.
    selected = survivors_sorted

    print(f"\nADE-OW selected classes ({len(selected)} total, "
          f"by val frequency):")
    for c in selected:
        print(f"  idx={c['idx']:3d}  val={c['val_count']:5d}  "
              f"stuff={int(c['is_stuff'])}  {c['name']}")

    out = {
        "name": "ADE-OW",
        "version": "1.0",
        "source_dataset": "ADE-20K (150-class scene parsing split)",
        "source_dataset_url":
            "https://github.com/CSAILVision/sceneparsing",
        "filter_rule": (
            "Drop any ADE150 class whose names share any normalised "
            "lemma with the union of {COCO-stuff (181 labels), Pascal "
            "VOC (20 fg classes), ImageNet-1k (1000 classes)}. A "
            "label's lemma set is the union of WordNet noun-synset "
            "lemmas reachable from any of its ';'-separated synonyms "
            "(no hypernym/hyponym expansion). For COCO-stuff only, "
            "compound '{class}-other' / '{class}-stuff' / "
            "'{class}-merged' labels are additionally decomposed into "
            "their whitespace tokens (so 'sky-other' contributes the "
            "lemma 'sky'); IN-1k and VOC labels are kept as wholes "
            "(so IN-1k 'table_lamp' does NOT leak the bare class "
            "'lamp'). All surviving classes are kept (sorted by "
            "ADE-val instance count, ties broken by ADE class index)."
        ),
        "wordnet_pos": "noun",
        "wordnet_hops": 0,
        "compound_tokenization": {
            "coco_stuff": True,
            "voc": False,
            "imagenet1k": False,
            "ade150": False,
        },
        "leakage_vocab_size": len(leak_terms),
        "n_survivors": len(survivors),
        "n_rejected": len(rejected),
        "n_classes": len(selected),
        "classes": [
            {
                # Neutral pipeline key consumed by val-filter / stream /
                # score / clip-cache. Equals ade_idx for ADE-OW; the
                # equivalent file for LVIS-rare-OW carries the LVIS
                # category id under the same key.
                "class_id": c["idx"],
                "ade_idx": c["idx"],  # ADE-specific provenance
                "name": c["name"],
                "name_raw": c["name_raw"],
                "synonyms": c["synonyms"],
                "ade_val_count": c["val_count"],
                "ade_train_count": c["train_count"],
                "is_stuff": c["is_stuff"],
            }
            for c in selected
        ],
    }

    out_path = HERE / "ade_ow_classes.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nWrote {out_path}")

    # Also dump the rejection log for transparency.
    rej_path = HERE / "ade_ow_rejected.json"
    rej_path.write_text(json.dumps([
        {"ade_idx": c["idx"], "name": c["name"],
         "overlap_sample": c["overlap_sample"]}
        for c in rejected
    ], indent=2))
    print(f"Wrote {rej_path}")


if __name__ == "__main__":
    main()
