# OpenV-GFSS: ACCV 2026 Plan

**Target venue:** ACCV 2026 (primary), ECCV / NeurIPS extension after.
**Deadline:** 2026-07-05.
**Today:** 2026-05-14 (52 days remaining).
**Decision:** "Do it properly." Not workshop, not partial.

---

## 1. Contribution hierarchy (the reframe)

Earlier framing led with the pipeline architecture. The lit survey on
2026-05-14 (VRP-SAM CVPR 2024, FSSAM ICML 2025, OpenWorldSAM NeurIPS 2025,
FSS-SAM3) confirmed that SAM-based FSS/GFSS papers do not address pretraining
leakage empirically. Standard practice is direct comparison on PASCAL-5^i and
COCO-20^i, optionally with row grouping into "Classical FSS" vs
"Foundation-based FSS." We follow that norm.

Final contribution order, intro and conclusion must reflect this:

1. **Spatial alignment finding** (letterbox vs. square-stretch). Promoted
   from buried bug-fix to named diagnostic. Venue-independent and durable.
2. **Training-free GFSS recipe** (SAM3-PCS + CLIP centroid + Tier-2).
   Standard PASCAL-5^i + COCO-20^i tables, grouped with VRP-SAM, FSSAM,
   OpenWorldSAM, FSS-SAM3 as "Foundation-based FSS."
3. **Negative result on FSS-SAM3 spatial concat.** Corrects concurrent work.
4. **One-paragraph leakage acknowledgment** in §5, citing Hossain page 3.

## 2. Leakage handling

Community norm is to acknowledge in writing, not to build a held-out
benchmark. Hossain CVPR 2024 (page 3, "Concurrent Work") is the only paper
in the GFSS lineage that flags it:

> "More importantly, the use of extensive data to train the model makes it
> unsuitable for few-shot tasks since it has likely encountered many target
> classes during training."

Cite this in §5. One paragraph of acknowledgment, no new benchmark, no
ADE-OW K-shot eval.

**Not building:** ADE-OW K-shot eval pipeline. LVIS-rare-OW eval. Any
custom held-out benchmark. ADE-OW stays as the qualitative open-vocab demo
in §4.7 only, relabeled zero-shot per Issues.md §5.2.

**Prior-work survey** (full report at `paper/sam_leakage_priorwork.md`).
VRP-SAM (CVPR 2024) and SAM-CLIP (Apple 2024) were inspected directly. Key
findings:

- Neither acknowledges SAM's SA-1B pretraining as a potential confound
  against trained-from-scratch baselines. Hossain page 3 remains the only
  direct acknowledgment in the lineage.
- VRP-SAM Table 1 uses sub-table grouping with an explicit "† indicates
  method using SAM" footnote, and "Gray indicates trained by in-domain
  datasets" for in-domain baselines. This is the most established precedent
  for separating SAM-based rows from trained-from-scratch rows.
- SAM-CLIP Table 2 footnote calls out one baseline (SegCLIP) for being
  trained on COCO before COCO-Stuff evaluation. Per-baseline footnote
  pattern for training-condition transparency.
- Neither paper builds a held-out benchmark.

**What we copy:** VRP-SAM's † marker on the main results table to flag
foundation-based methods, plus SAM-CLIP's footnote pattern for any baseline
whose training conditions differ from ours. The Hossain page-3 quote anchors
the one-paragraph limitations discussion in §5.

## 3. Seven-week plan

### Week 1 (May 14 to May 20): α sweep, table grouping

- **α sweep on PASCAL split-0**, max_episodes=200, α ∈ {0.0, 0.3, 0.5, 0.7,
  1.0}. Fills Table 4. Script: `scripts/run_alpha_sweep.sh`. Compute ~10 h.
- **Main table restructure**: introduce "Classical FSS" and "Foundation-based
  FSS" sub-row blocks. Populate Foundation-based sub-block with reported
  numbers from VRP-SAM, FSSAM, OpenWorldSAM, FSS-SAM3.
- **Split-0 5-shot full-val × 5 runs** runs in the background (started
  2026-05-14, expected ~64 h, requires multiple studio sessions).

### Week 2 (May 21 to May 27): Tier-1 backbone, Tier-2 on/off

- **Tier-1 backbone ablation**: SAM2-AutoMask + CLIP rerank vs SAM3-PCS on
  split-0. Distinguishes SAM3-PCS specifically from the generic SAM+CLIP
  recipe (Issues.md §1.2).

  **What it tests.** Our pipeline has Tier-1 (coarse proposals + class
  assignment) and Tier-2 (boundary-band refinement). Tier-1 currently uses
  SAM3-PCS: give it a text prompt, it returns masks for that concept. The
  canonical alternative is SAM2-AutoMask + CLIP rerank: generate ALL masks
  in the image with SAM's auto generator, then CLIP-classify each one.
  This ablation runs both under matched conditions (same Tier-2, same
  CLIP centroid α, same dataset, same support sampling) so the single delta
  is the Tier-1 backbone.

  **Files**
  - `config/pascal_split0_1shot_sam2_baseline.yaml` — SAM2 baseline config
    (only `sam_version` and `tier1_mode` differ from the SAM3 config).
  - `scripts/run_tier1_backbone_ablation.sh` — runs both rows sequentially,
    writes a markdown summary to `logs/tier1_backbone/SUMMARY.md`.

  **Run (Week 2, after split-0 5-shot finishes)**
  ```bash
  # inside tmux, from openvgfss/
  bash scripts/run_tier1_backbone_ablation.sh 200 1   # ~4 h, variance probe
  bash scripts/run_tier1_backbone_ablation.sh -1 1    # ~26 h, full-val
  ```

  **Interpretation matrix**

  | Outcome | Reading |
  |---|---|
  | SAM3-PCS wins by >2 HM | Paper claim "SAM3-PCS is the right Tier-1" holds. Use as written. |
  | Within 1 HM | SAM3-PCS is *one* working backbone, not *the* right one. Reframe contribution as "any modern SAM+CLIP works; we contribute the spatial-alignment fix and the centroid recipe." |
  | SAM2 baseline wins | Significant rework needed. Either SAM2 baseline is misconfigured, or SAM3-PCS adds nothing here. Pause and diagnose before further runs. |

- **Tier-2 ON/OFF** on split-0 (Issues.md §1.3).

  **What it tests.** Tier-2 is the boundary-band SAM refinement
  (`openvgfss/tier2_refine.py`). It takes Tier-1's coarse mask, computes a
  ±δ band around the contour, runs SAM with point + box prompts inside the
  band, and updates ONLY the band region. Interior pixels are locked, so
  Tier-2 cannot wipe out a well-localised Tier-1 prediction. The ablation
  isolates how much HM comes from boundary refinement vs from Tier-1 alone.
  Current paper text claims "~1pp HM" without a number. This nails it down.

  **Files** (no new YAML; toggle via CLI override)
  - `scripts/run_tier2_ablation.sh` runs Tier-2 ON and OFF rows
    sequentially using `pascal_split0_1shot_sam3.yaml` with
    `OPENVGFSS.tier2_enabled True/False` overrides. Writes
    `logs/tier2_ablation/SUMMARY.md`.

  **Run**
  ```bash
  bash scripts/run_tier2_ablation.sh 200 1   # ~4 h, variance probe
  bash scripts/run_tier2_ablation.sh -1 1    # ~26 h, full-val
  ```

  **Interpretation matrix**

  | Outcome | Reading |
  |---|---|
  | Tier-2 adds >1 HM | Real contribution. Boundary-band-only design is a defensible engineering finding. Keep as written. |
  | Tier-2 adds 0.3 to 1 HM | Cosmetic but non-zero. Report honestly. Frame as "Tier-2 polishes boundaries; the bulk of accuracy is Tier-1." |
  | Tier-2 adds <0.3 HM | Decorative. Either drop Tier-2 from the recipe or report as a negative-style finding (Tier-1 saturates; refinement is marginal). |
- **Prompt format ablation** on full split-0 val (Issues.md §4.3).

  **What it tests.** SAM3 PCS takes a text prompt per class. The two
  natural formats are bare class name (e.g. `cat`) and the CLIP-style
  template (`a photo of a cat`). An earlier 10-image probe found that the
  templated form sometimes returns zero masks where the bare form works
  (`sam_backend.py:189-191`). This ablation runs both formats on the
  full split-0 val set so the finding is a proper ablation row in the
  paper, not a footnote. The practical implication for downstream SAM3
  users is non-trivial: prompt formatting matters and must be validated.

  **Code changes (already landed)**
  - `pipeline.py:_tier1_via_sam3_pcs` now branches between
    `cls` and `self.prompt_template.format(cls)` based on a new
    `sam3_use_template_prompt: bool = False` flag (default False keeps
    the existing paper recipe).
  - `test_strict_gfss.py` adds `sam3_use_template_prompt` and
    `prompt_template` defaults and passes them through.

  **Files** (no new YAML; toggle via CLI override)
  - `scripts/run_prompt_format_ablation.sh` runs bare and templated rows
    sequentially. Writes `logs/prompt_format/SUMMARY.md`.

  **Run**
  ```bash
  bash scripts/run_prompt_format_ablation.sh 200 1   # ~4 h, variance probe
  bash scripts/run_prompt_format_ablation.sh -1 1    # ~26 h, full-val
  ```

  **Interpretation matrix**

  | Outcome | Reading |
  |---|---|
  | Bare beats template by >2 HM | Confirms the 10-image probe at scale. Strong "prompt formatting matters" finding. Recommend bare as the default for SAM3 users. |
  | Within 1 HM | Both formats work. Note the absence of a strong template penalty as a finding (SAM3 is robust to wrapper text). |
  | Template beats bare | Probe was misleading. Reframe the §4.3 paragraph; switch our default to templated. |

### Week 3 (May 28 to June 3): Related Work + remaining 5-shot

- **Full Related Work rewrite**: drop the `[TODO]` block. Engage with
  VRP-SAM, FSSAM, OpenWorldSAM, FSS-SAM3, TIPSv2. Include Hossain page 3.
- **Splits 1 to 3 5-shot full-val × 5 runs** sequential. Compute ~40 h each.

### Week 4 (June 4 to June 10): OpenWorldSAM head-to-head + encoder ablation

- **OpenWorldSAM head-to-head** on PASCAL split-0 only. Their checkpoint
  requires torch 2.5.1 + Detectron2 (conflicts with our pinned
  torch 2.1.2+cu121), so use an isolated env. If not runnable in two days,
  defer to "future work" with explicit reasoning.
- **Encoder ablation** on split-0: CLIP ViT-B/16 vs ViT-L/14 centroid.

### Week 5 (June 11 to June 17): Statistical significance, writing

- **Per-fold std and 95% CIs** from the 5-run repeats. Paired t-tests
  against Visual Prompting (Issues.md §3).
- **Abstract rewrite** per Issues.md §5.1: lead with spatial alignment, then
  clean recipe.
- **Per-class IoU breakdown** for the calibration weakness discussion
  (Issues.md §4.2).

### Week 6 (June 18 to June 24): Code audit (done), figures

- ~~Code audit on the three correctness risks in Issues.md §6: masked
  centroid, ignore-index, η=8 box.~~ **Done 2026-05-14, all clean** (see §5).
- **PASCAL qualitative figure** with at least one failure case
  (Issues.md §5.3).
- **ADE-OW figure** relabeled as zero-shot open-vocab demo.

### Week 7 (June 25 to July 1): Polish

- All `[TODO]` markers resolved.
- Equation 8 formatting fix.
- Page 5 duplicate paragraph removed.
- Internal red-team review.

### Week 8 (July 2 to July 5): Submit

- Anonymization check.
- Final read-through.
- Submit by 2026-07-05.

## 4. Status

### Done

- PASCAL-5^i 1-shot full-val × 5 runs, all 4 splits. HM 77.86% cross-fold
  (see `project_paper3_openvgfss` memory for per-split breakdown).
- PASCAL-5^i split-0 5-shot, full-val × 5 runs (2026-05-15 → 2026-05-16).
  Base 79.08 / Novel 75.06 / **HM 77.02**. Log:
  `logs/eval_split0_5shot.log`.
- PASCAL-5^i split-1 5-shot, full-val × 5 runs (2026-05-16 → 2026-05-17).
  Base 77.29 / Novel 79.80 / **HM 78.52**. Log:
  `logs/eval_split1_5shot.log`. Partial cross-fold 5-shot mean over
  splits 0-1: HM 77.77.
- PASCAL-5^i split-2 5-shot, full-val × 5 runs (2026-05-17).
  Base 77.52 / Novel 80.27 / **HM 78.87**. Log:
  `logs/eval_split2_5shot.log`. Partial cross-fold 5-shot mean over
  splits 0-2: HM 78.14.
- **ADE-OW α-sweep landed 2026-05-18.** K=5, N=860 queries, single run,
  5 α values. Mean IoU 60.65 (α=0.0) → **61.62 (α=0.7, peak)** → 58.72
  (α=1.0). **Span 2.90 pp, a 6.6× widening over PASCAL's 0.44 pp.**
  Optimum shifts from α=0.5 (PASCAL) to α=0.7 (ADE-OW), supporting
  the principle "optimal α tracks foundation text-prior reliability."
  Per-class four-regime structure (α-flat / centroid arbitrates /
  pure-centroid better / pure-centroid catastrophic) empirically
  motivates the convex combination. Paper updates: tab:alpha_ade_ow
  filled (main body), tab:alpha_ade_ow_per_class extracted to
  `paper/supplementary.tex` (§A, 2 pages), §1 contribution upgraded
  from "qualitative" to "quantitative + qualitative", §5 limitation
  rewritten to cite the ablation. Main paper back at 16 pages
  (14 body + 2 refs). Driver: `scripts/eval_ade_ow_alpha_sweep.py`,
  wrapper: `scripts/run_alpha_sweep_ade_ow.sh`. Logs:
  `logs/alpha_sweep_ade_ow/SUMMARY.md`.
- COCO-20^i split-0 1-shot, 1000-ep × 1 run. HM 58.68%.
- Spatial-alignment fix (`test_strict_gfss.py:394`, +47.5 HM on split-0
  50-ep probe).
- Negative result on dual-stream exemplar concat documented.
- α sweep launch script (`scripts/run_alpha_sweep.sh`).
- OpenWorldSAM positioning summary (`paper/openworldsam_summary.md`).
- Correctness audit on CLIP centroid, IoU, Tier-2 box. All clean.
- α sweep, PASCAL split-0, 200 ep (2026-05-15). HM band 76.11 → 76.55
  over α ∈ {0.0, 0.3, 0.5, 0.7, 1.0}. Populated `tab:alpha`, replaced
  the §4 TODO with a "defensive component" reading. Logs:
  `logs/alpha_sweep/SUMMARY.md`.
- Tier-2 ON/OFF ablation, PASCAL split-0, 200 ep (2026-05-15). Δ = +0.02
  HM. Populated new `tab:tier2`, rewrote §3.3 closing paragraph as
  "safe-but-marginal" and the §4 paragraph as a negative-style finding
  paired with dual-stream concat. Logs: `logs/tier2_ablation/SUMMARY.md`.
- **Paper reframe (Direction A) applied 2026-05-16.** Abstract dropped
  the "three ingredients" framing and now leads with the spatial-alignment
  diagnostic. §1 contribution (2) rewritten as "diagnosis and fix for
  spatial-alignment failure mode"; contribution (3) extended with the two
  negative-style ablations (dual-stream, boundary-band). Abstract's
  centroid sentence softened ("contributes a small, defensive margin").
  PDF compiles clean at 16 pages.
- SAM2 baseline diagnosis (2026-05-16). The first Tier-1 backbone run
  scored 0.00 across all 20 classes because `_tier1_via_proposals` is
  gated by `present_classes`, the cache_split pointed at an empty dir,
  and `inline_llava: False`. Fix: `cache_split` repointed to
  `pascal_val_split0_full` (cache content is SAM-backbone-independent;
  verified by reading a cache entry). One-line config edit; no code
  change. Tier-1 backbone ablation needs a re-run with the fix.
- Alignment-principle probe scaffolding (2026-05-16, Direction 1). Added
  `alignment_mode` flag to `test_strict_gfss.py` (`letterbox` default,
  `square_stretch` reproduces the buggy `cv2.resize(I,(S,S))` drop-in)
  and declared it in both probe YAMLs so yacs strict-merge accepts the
  override. New wrapper `scripts/run_alignment_principle.sh` runs four
  rows: SAM3-PCS × {letterbox, square_stretch} ⊗ SAM2 × {letterbox,
  square_stretch}. Logs land at `logs/alignment_principle/`.

- **Direction 1 alignment principle landed 2026-05-16.** PASCAL split-0,
  200 ep, four rows. SAM3-PCS drops from 72.92 to 35.79 HM
  ($\Delta\!=\!-37.13$) and SAM2 + CLIP rerank drops from 28.61 to 12.25
  HM ($\Delta\!=\!-16.36$) when fed square-stretched input. Both
  backbones drop $>$10 HM, confirming the failure is a property of the
  foundation-segmenter integration class. Paper updates: replaced
  `tab:alignment` with the 200-ep numbers, added new
  `tab:alignment_principle` (cross-backbone), added the methodology
  principle paragraph (susceptibility properties + recommended
  centroid-displacement diagnostic), updated abstract + §1
  contribution (2) to lead with the cross-backbone replication.
  Filled the §4.3 Tier-1 backbone TODO from the same probe: SAM3-PCS
  beats SAM2 baseline by +44.31 HM. Logs:
  `logs/alignment_principle/SUMMARY.md`.

### Running

- (none)

### Done in this cycle (2026-05-17 → 2026-05-18)

- PASCAL-5^i split-2 5-shot full-val × 5 runs landed. HM 78.87.
  Partial cross-fold mean over splits 0-2: HM 78.14.
- **Direction 2 (ADE-OW α-sweep) landed end-to-end.** New eval driver
  `scripts/eval_ade_ow_alpha_sweep.py` (~280 LOC) and bash wrapper
  `scripts/run_alpha_sweep_ade_ow.sh` (~100 LOC). Probe (100 queries,
  ~75 min) validated plumbing 2026-05-17. Full sweep (860 queries × 5 α,
  ~10.3 h) completed 2026-05-18. Headline: span 2.90 pp, 6.6×
  PASCAL's 0.44 pp; peak α=0.7. Confirms the centroid earns its keep
  on leakage-controlled vocabulary.
- Paper edits from the sweep: `tab:alpha_ade_ow` (main body) and
  companion paragraph filled with full-sweep numbers; new appendix
  `\section{Per-Class IoU on ADE-OW Across $\alpha$}` with 26-class
  breakdown table; §1 contribution upgraded; §5 limitation paragraph
  rewritten.
- **Supplementary file extracted.** `paper/supplementary.tex` is now
  a standalone LNCS document (2 pages, S-prefixed table numbering)
  containing the per-class breakdown; appendix block removed from
  `main.tex`. Cross-references in main paper rewired from
  `\cref{sec:appendix_ade_ow_per_class}` to prose "supplementary
  material, §A". Both files compile clean (16 main, 2 supp).

### Done in this cycle (2026-05-16 → 2026-05-17)

- Direction 1 (alignment principle) landed. New `tab:alignment_principle`
  and methodology paragraph in §4.X; abstract and §1 contributions
  updated; Tier-1 backbone TODO filled inline from the same probe;
  `tab:alignment` merged into `tab:alignment_principle` and dropped.
- Direction 4 (conceptual reframe to "semantic arbitration") landed.
  Title, abstract, §1 new paragraph, §3.5 subsection rename, conclusion.
- Hossain leakage acknowledgement paragraph in §5 with VRP-SAM and
  SAM-CLIP precedents cited; bibtex entries added.
- Page-count remediation: paper trimmed from 18 → 16 pages
  (14 body + 2 references). Inside the ACCV 14-page main-content limit.
  Trims: redundant `tab:alignment` merged; pipeline TikZ figure
  resized to 0.7\columnwidth and caption tightened; both qualitative
  figure `\TODO` placeholders dropped; §3.3 Tier-2 closing paragraph
  shortened; §4 $\alpha$-sweep paragraph shortened; per-fold breakdown
  paragraph tightened; obsolete `\TODO` "5-shot deferred" §5 paragraph
  updated with split-0 5-shot result and a forward note for splits 1-3;
  conclusion compressed by one paragraph; §5 "Score arbitration"
  redundant limitation dropped.

### Queued (in order)

1. **Cross-table consistency note.** `tab:alignment_principle` SAM3
   letterbox row (72.92 HM) differs from `tab:alpha` $\alpha\!=\!0.5$
   row (76.55 HM) by $\sim$3.6 HM despite identical configurations,
   due to independent support sampling per single-run probe. Add a
   one-line caveat at the start of §4 ablations.
2. **PASCAL split-3 5-shot full-val × 5 runs.** ~64 h. Splits 0-2 done
   (HM 77.02 / 78.52 / 78.87). Once split-3 lands, update `tab:main`
   with the cross-fold 5-shot mean and amend the §5 "Shot count"
   paragraph from "splits 0-2" to "cross-fold."
3. Prompt format ablation, full split-0 (Week 2 original queue;
   `main.tex` still has a TODO in the §4 ablation block).
4. Related Work TODO at `main.tex:163-165`.
5. COCO splits 1 to 3 1-shot (Week 4).
6. OpenWorldSAM head-to-head, isolated env (Week 4).
7. CLIP ViT-L/14 centroid ablation (Week 4).
8. **Direction 3 (optional)**: support-conditioned semantic arbitration
    at the conflict-resolution argmax. Weeks 4 to 5. High-risk; only run
    if remaining queue leaves clear slack.

## 5. Audit results (2026-05-14)

The three risks Issues.md §6 flagged were inspected. All clean.

| Risk | File | Verdict |
|---|---|---|
| Masked-foreground centroid | `openvgfss/support_utils.py`, `clip_scoring.py:56-82` | Clean. Background zero-filled inside tight bbox crop. L2 norm at right stages. |
| Ignore-index in IoU | `dinov2-m2former-npgfss/src/util.py:315-337` | Clean. `valid_pixels = target != 255` masks intersection, output, and target. |
| Tier-2 η=8 box expansion | `openvgfss/tier2_refine.py:101-104` | Clean. All four bounds clipped with `max(0, ...)` and `min(H-1, ...)` / `min(W-1, ...)`. |

Two soft notes (not bugs):

1. Pin `mask_background=True` explicitly when `build_support_centroids` calls
   `encode_regions`, rather than relying on the default.
2. Tier-2 box upper bound uses `H-1` / `W-1`. If SAM treats box coords as
   exclusive, this loses 1 pixel of effective margin at the image edge.
   Cosmetic, not a correctness bug.

## 6. Key files

| Path | Purpose |
|---|---|
| `scripts/test_strict_gfss.py` | Main eval entrypoint, PASCAL and COCO. |
| `scripts/run_all_splits.sh` | 1-shot sweep wrapper. |
| `scripts/run_all_splits_5shot.sh` | 5-shot sweep wrapper. |
| `scripts/run_alpha_sweep.sh` | α ablation on split-0 (this plan, Week 1). |
| `scripts/run_tier1_backbone_ablation.sh` | Tier-1 backbone ablation (Week 2). |
| `scripts/run_tier2_ablation.sh` | Tier-2 ON/OFF ablation (Week 2). |
| `scripts/run_prompt_format_ablation.sh` | Prompt format ablation (Week 2). |
| `config/pascal_split{0..3}_1shot_sam3.yaml` | PASCAL 1-shot configs. |
| `config/pascal_split{0..3}_5shot_sam3.yaml` | PASCAL 5-shot configs. |
| `config/pascal_split0_1shot_sam2_baseline.yaml` | SAM2 baseline for Tier-1 ablation. |
| `config/coco_split0_5shot_sam3.yaml` | COCO split-0 config. |
| `openvgfss/pipeline.py` | Tier-1 SAM3-PCS + Tier-2 wrapper. |
| `openvgfss/clip_scoring.py` | CLIP region encoder, text scorer. |
| `openvgfss/tier2_refine.py` | Boundary-band SAM polish. |
| `openvgfss/support_utils.py` | K-shot CLIP centroid builder. |
| `openvgfss/dualstream_pipeline.py` | Negative-result code, kept for ablation. |
| `paper/main.tex` | Main paper, 13 pages, full-val numbers locked in. |
| `paper/openworldsam_summary.md` | OpenWorldSAM positioning notes. |
| `paper/sam_leakage_priorwork.md` | VRP-SAM + SAM-CLIP leakage-handling survey. |
| `Issues.md` | Full reviewer-anticipation issue list. |

## 7. Compute reality

Full-val 1-run is approximately 13 h per PASCAL split at SAM3 speed. Lightning
Studios kills long nohup processes. Two operating rules:

- Never trust nohup for runs >10 h. Use tmux. Logs under `logs/`, never
  `/tmp/` (which is wiped on studio restart).
- Run split-by-split, not all-splits-in-one-go. A killed loop loses the
  current split's logs even if earlier splits finished.

## 8. Open risks

1. **OpenWorldSAM head-to-head** may fail to run in time (torch / Detectron2
   conflict, isolated env not yet built). Fallback: cite their full PASCAL VOC
   98.0 zero-shot and frame as protocol mismatch.
2. **5-shot full sweep × 5 runs** is ~64 h per split. Four splits = ~10 days
   of wall time even with no studio interruptions. Backup plan: report 5-shot
   on split-0 only, defer 1 to 3 to camera-ready / extension.
3. **OpenWorldSAM strict GFSS protocol gap.** They report full-VOC
   zero-shot only. A direct PASCAL-5^i cell requires running their checkpoint
   on our protocol. Without it, the comparison stays in §5 prose, not in the
   main results table.

## 9. References

- `Issues.md` (this repo). The complete reviewer-anticipation issue list.
- `paper/openworldsam_summary.md`. Positioning against OpenWorldSAM.
- Hossain et al. CVPR 2024. Visual Prompting for GFSS, page 3.
- Sun et al. CVPR 2024. VRP-SAM.
- Xiao et al. NeurIPS 2025. OpenWorldSAM (arxiv 2507.05427).
- FSSAM, ICML 2025 (arxiv 2505.14100).
- FSS-SAM3 (arxiv 2604.05433).


am working on a paper on training-free open-vocabulary generalized few-shot semantic segmentation (GFSS) using frozen foundation models (SAM3 + CLIP). I want to move the paper from primarily “engineering integration” toward stronger scientific novelty and methodological contribution.

Help me explore the following four research directions in depth:
	1.	Elevate the Alignment Finding into a General Principle

Current contribution:
	•	We discovered that naive integration of foundation segmentation models into strict GFSS evaluators silently fails because of spatial misalignment between predictor and loader coordinate systems.

I want to push this beyond:
	•	“implementation bug”

toward:
	•	“evaluation-space incompatibility principle.”

Explore:
	•	Why foundation segmentation models are especially sensitive to coordinate-frame inconsistencies.
	•	Whether prompt-conditioned segmentation depends strongly on preserved geometric priors.
	•	Whether similar failures likely exist in other open-vocabulary or foundation-model pipelines.
	•	How to formalize this as a broader methodological insight rather than an implementation detail.
	•	Potential theoretical or empirical framing strategies.

Goal:
Turn the alignment finding into a scientifically meaningful contribution that changes how future evaluation pipelines are designed.

⸻

	2.	Make the Few-Shot Signal Scientifically Meaningful

Current problem:
	•	The support-centroid rerank only slightly improves performance because SAM3 already performs strongly on PASCAL categories.

I need experiments and mechanisms where the support set genuinely changes model behavior.

Explore:
	•	Harder categories,
	•	Fine-grained categories,
	•	Ambiguous concepts,
	•	Out-of-vocabulary concepts,
	•	Domain-shift scenarios,
	•	Rare-category adaptation,
	•	Semantic disambiguation.

Examples:
	•	“crane” (bird vs machine),
	•	“bat” (animal vs sports equipment),
	•	specialist industrial or medical concepts.

Goal:
Demonstrate that support examples dynamically steer or reshape segmentation behavior without training.

⸻

	3.	Introduce a Small but Genuine Novel Mechanism

I do not necessarily want a completely new architecture. Instead, I want a conceptually new inference mechanism that strengthens the scientific novelty of the paper.

Explore ideas such as:
	•	support-conditioned prompt rewriting,
	•	support-conditioned semantic arbitration,
	•	adaptive prompt decomposition,
	•	CLIP-space concept refinement,
	•	support-guided concept grounding,
	•	iterative support-conditioned segmentation,
	•	confidence-aware arbitration,
	•	semantic prompt adaptation.

Goal:
Add a lightweight but conceptually meaningful mechanism that is more than simply combining SAM3 + CLIP.

⸻

	4.	Reframe the Paper Conceptually

Current framing:
	•	“SAM3 + CLIP training-free GFSS pipeline.”

Potential stronger framing:
	•	“training-free concept-grounded GFSS through open-vocabulary semantic arbitration.”

Explore:
	•	Better conceptual formulations of the task,
	•	Whether GFSS can be reframed as semantic arbitration rather than class adaptation,
	•	Whether open-vocabulary segmentation changes the definition of GFSS itself,
	•	Stronger terminology and framing language for the paper,
	•	More scientifically compelling narratives.

Goal:
Make the paper feel like a conceptual contribution rather than only a system integration paper.

---

## 10. Pickup notes (2026-05-18)

State at handoff:

- No background runs in flight. ADE-OW α-sweep finished cleanly; split-2
  5-shot eval finished cleanly.
- Paper compiles: `paper/main.pdf` 16 pages, `paper/supplementary.pdf`
  2 pages.

**Next item:** PASCAL split-3 5-shot full-val × 5 runs (~64 h on L4).
This closes out the 5-shot cross-fold cell in `tab:main`. Once landed,
amend the §5 "Shot count" paragraph from "splits 0-2" to "cross-fold."
Reuse the standard wrapper:

```bash
# (Verify command before running; do not copy-paste blind.)
bash scripts/run_all_splits_5shot.sh 3
```

Paper state at handoff:

- Abstract leads with two-component recipe + spatial alignment as the
  load-bearing diagnostic. Centroid sentence softened.
- §1 contribution (2) is the alignment diagnostic; contribution (3)
  names the two negative-style ablations; contribution (5) is the new
  quantitative + qualitative ADE-OW result.
- §3.3 Tier-2 closing paragraph frames Tier-2 as "safe-but-marginal."
- §4 ablations: α-sweep PASCAL (tab:alpha), α-sweep ADE-OW
  (tab:alpha_ade_ow), Tier-2 (tab:tier2), Tier-1 backbone filled.
- §5 limitations: Hossain leakage acknowledgement + ADE-OW citation.
- Supplementary: §A per-class ADE-OW IoU table.
- 16 main + 2 supp pages, compiles clean.

Open follow-ups not yet started:

- §4 Prompt format TODO (still in the ablations block).
- Related Work TODO at `main.tex:163-165`.
- Cross-table consistency note for `tab:alignment_principle` vs
  `tab:alpha` row difference (queued item 1).
- ACCV 2026 supplementary policy: confirm against the current
  call-for-papers before submission (one-sentence answer expected
  in the author kit).

/tmp/coco_split0_1shot_1k.log
nohup python scripts/test_strict_gfss.py --config config/coco_split0_1shot_sam3.yaml --opts DATA.image_size 1024 OPENVGFSS.max_episodes 1000 OPENVGFSS.n_runs_override 1 OPENVGFSS.gfss_method sam3_pcs > /tmp/coco_split0_1shot_1k.log 2>&1 &

python scripts/test_strict_gfss.py --config config/coco_split0_1shot_sam3.yaml --opts DATA.image_size 1024 OPENVGFSS.max_episodes -1 OPENVGFSS.n_runs_override 5 OPENVGFSS.gfss_method sam3_pcs 2>&1 | tee logs/eval_coco_split0_1shot.log


● Here's the full split-0 1-shot command, following your rules (log under
  openvgfss/logs/, never /tmp/; tmux for >10 h runs). It matches the documented
  "paper floor" — full val × 1 run, the same scope you used for PASCAL before
  the 5-run repeats:

  # from /teamspace/studios/this_studio/VisualPromptGFSS/openvgfss

  # 1) Start tmux session
  tmux new -s coco_split0_1shot

  # 2) Inside tmux, launch full val × 1 run, log to openvgfss/logs/
  python scripts/test_strict_gfss.py \
      --config config/coco_split0_1shot_sam3.yaml \
      --opts \
          DATA.image_size 1024 \
          OPENVGFSS.max_episodes -1 \
          OPENVGFSS.n_runs_override 1 \
          OPENVGFSS.gfss_method sam3_pcs \
      2>&1 | tee logs/eval_coco_split0_1shot.log

  # 3) Detach with Ctrl-b d  (re-attach later: tmux attach -t coco_split0_1shot)

  Settings already baked into the config (verified
  config/coco_split0_1shot_sam3.yaml):
  - sam_version: sam3, tier1_mode: sam3_pcs
  - sam3_score_floor: 0.20, sam3_support_alpha: 0.5 (matches PASCAL paper
  recipe)
  - tier2_enabled: True, tier2_box_margin: 8
  - 60 base / 20 novel / multi-way True (strict GFSS, single forward pass)

  Compute estimate (per run_all_splits_coco.sh:9 comment, divided by 4 splits):
  ~3 days = ~72 h wall time on L4 for one split full val × 1 run. After it lands
   you can decide whether to add 5-run repeats for variance, or move to split-1
  first.

  Why this exact form (not the wrapper): run_all_splits_coco.sh writes to
  /tmp/eval_coco_split{N}.log and iterates all 4 splits. Both conflict with what
   you want — split-by-split, and never /tmp/ (your prior COCO log was lost that
   way). The invocation above is exactly what the wrapper would emit for split-0
   if you patched the log path.

  Once split-0 finishes, append the result row to PLAN.md and we move to split-1
   with the same template.

✻ Worked for 51s

❯ what does this do --tmux new -s coco_split0_1shot ?                           

● tmux new -s coco_split0_1shot creates a new tmux session named
  coco_split0_1shot.

  What tmux is: a terminal multiplexer. It runs a shell inside a persistent
  session that survives even if you close the SSH connection or your studio
  disconnects. Without tmux, closing the terminal kills your Python process;
  with tmux, the process keeps running.

  Why we need it for this run:
  - The COCO eval takes ~72 hours. You can't keep a terminal open that long.
  - Lightning Studios can disconnect at any time. PLAN.md §7 explicitly says:
  "Never trust nohup for runs >10 h. Use tmux."
  - The earlier COCO run that wrote to /tmp/ was likely launched with nohup,
  which is part of why the log was lost.

  Breaking down the command:
  - tmux — invoke tmux
  - new — create a new session (shorthand for new-session)
  - -s coco_split0_1shot — name the session coco_split0_1shot so you can find it
   later

  Lifecycle:
  tmux new -s coco_split0_1shot     # creates and attaches
  # ... run python command inside ...
  Ctrl-b then d                      # detach (process keeps running)
  tmux ls                            # list active sessions
  tmux attach -t coco_split0_1shot   # reattach later to check progress
  tmux kill-session -t coco_split0_1shot  # end the session

  If you've never used tmux before, the only keystroke you really need is Ctrl-b
   then d to detach. Everything else (scrolling, splitting panes) is optional
  polish.

✻ Cooked for 10s

❯ Okay its running let me now read the paper thoroughly, I will need to redo    
  the architecture draw it out well and add the qualitative images we did       
  also.Cool let me get to it                                                    

● Sounds good. While you're reading, a few pointers so you don't have to hunt:

  Where things live for the figures pass:
❯ Okay its running let me now read the paper thoroughly, I will need to redo    
  the architecture draw it out well and add the qualitative images we did       
  also.Cool let me get to it                                                    

● Sounds good. While you're reading, a few pointers so you don't have to hunt:

  Where things live for the figures pass:
  - Architecture/pipeline figure source: paper/main.tex around the TikZ block — search for "Support set Query image" (appeared on PDF p6/p7). The PLAN.md notes it was
  already resized to 0.7\columnwidth, so any rework will want to relax that.
  - Qualitative scripts that already exist: scripts/make_qualitative_pascal.py and scripts/make_qualitative_ade_ow.py.
  - Figure outputs land in: paper/figs/.

  Two things worth flagging as you re-read:
  1. The Related Work paragraph I added (§2, "Training-Free Few-Shot Methods") is the longest single block and is the natural ACCV trim target later. Fine for arXiv
  as-is per your call.
  2. The §4 ablations intro now has a cross-table consistency caveat about the 72.92 vs 76.55 single-run drift — worth verifying it reads well in context.

  While COCO split-0 runs: the tmux session is coco_split0_1shot, log at logs/eval_coco_split0_1shot.log. Re-attach with tmux attach -t coco_split0_1shot, or just tail
  -f logs/eval_coco_split0_1shot.log from anywhere. Don't Ctrl-c inside the tmux window unless you mean to kill it.

  Ping me when you want to start the figure rework or have questions on any section.