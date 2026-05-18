# SAM-based segmentation papers: pretraining-leakage handling

Survey of two foundational papers using SAM for segmentation, focused on
how they address (or do not address) the concern that SAM's pretraining
corpus (SA-1B, 11M images, 1.1B masks) may overlap with PASCAL/COCO classes
and thereby give SAM-based methods an unfair edge over trained-from-scratch
baselines.

## VRP-SAM (Sun et al., CVPR 2024)

**SAM usage.** SAM is the **frozen** segmenter. Both image encoder and mask
decoder are frozen (Figure 3, blue snowflake icons). VRP-SAM adds a
trainable Visual Reference Prompt encoder (1.6M params), which converts
annotated reference images into prompt embeddings that the SAM mask decoder
consumes in place of geometric prompts.

**Evaluation protocol.** PASCAL-5^i and COCO-20^i, all 4 folds, 1-shot,
mask annotation. "VRP-SAM is trained and tested separately in each fold,
ensuring no overlap in classes between the training and test sets"
(Section 5.1). Baselines span both classical FSS methods (PFENet, HSNet,
CyCTR, BAM, HDMNet, etc.) and other SAM-based methods (Painter, SegGPT,
PerSAM, PerSAM-F, Matcher).

**Leakage handling: implicit only.** The paper does NOT mention SAM's
SA-1B pretraining as a potential confound. The phrase "fair comparison"
appears twice but in both cases refers to FSS fold separation (no
class overlap between train/test in the FSS protocol), not to SAM's
pretraining overlap with the benchmark.

The protective mechanisms VRP-SAM uses, in order of explicitness:

1. **Table 1 sub-table grouping with explicit SAM marker.** The Table 1
   caption reads: "**Results of one-shot semantic segmentation on COCO-20^i.
   Gray indicates the model is trained by in-domain datasets. † indicates
   the method using SAM.**" This separates SAM-based methods from non-SAM
   peers and additionally flags any in-domain training. Painter, SegGPT,
   PerSAM-F, Matcher, and VRP-SAM all carry the † marker.

2. **Table 2 direct comparison without segregation.** PASCAL-5^i and
   COCO-20^i results are reported in the same table against
   PFENet/HSNet/BAM/CyCTR/etc., with VRP-SAM rows highlighted. No leakage
   caveat. This is the standard SAM-FSS reporting pattern.

3. **Cross-domain eval (Table 4).** COCO-20^i trained, PASCAL-5^i tested.
   Framed as "domain shift" and generalization, NOT as a leakage control.

**No acknowledgment** that SA-1B may contain PASCAL/COCO concepts. No
held-out benchmark. No non-SAM ablation framed as a leakage control.

## SAM-CLIP (Wang et al., Apple, 2024)

**SAM usage.** SAM (ViT-B/16) is the base VFM, merged with CLIP via
multi-task distillation. The merged encoder `Enc_SAM-CLIP` is **trainable**;
the CLIP teacher and SAM mask decoder are frozen. This is a model merging
paper, not an FSS paper, so the SAM-FSS leakage question maps imperfectly
onto it.

**Evaluation protocol.** Zero-shot semantic segmentation on PASCAL VOC,
Pascal Context, ADE20K, COCO-Stuff, COCO-Panoptic (Tables 2 and 5). NO
PASCAL-5^i or COCO-20^i splits, no few-shot evaluation, no GFSS HM.
Baselines: GroupViT, ViewCo, ViL-Seg, OVS, CLIPpy, TCL, SegCLIP.

**Leakage handling: one explicit per-baseline callout, no SAM-pretraining
callout.** Table 2 footnote reads: "**SegCLIP is trained on COCO data, so
it is not zero-shot transferred to COCO-Stuff.**" This is the only
training-data leakage statement in the paper, and it concerns a competing
baseline, not SAM-CLIP itself.

Training data is reported transparently (Section 4.1, "Dataset Preparation"):
40.6M unlabeled images from CC3M, CC12M, YFCC-15M, and ImageNet-21k for the
CLIP distillation arm, plus 1% of SA-1B (1.1M images, 11M masks) for the SAM
self-distillation arm. The paper notes the data composition but does not
discuss whether PASCAL/COCO classes likely appear in these corpora.

**No acknowledgment** that SAM's SA-1B pretraining may include
PASCAL/COCO-overlapping concepts. No held-out benchmark. The closest the
paper comes to a leakage discussion is the SegCLIP-on-COCO footnote, which
is a class-overlap callout for a baseline, not a SAM-pretraining callout.

## Synthesis

Across VRP-SAM and SAM-CLIP, the consensus norm for SAM-pretraining-leakage
handling is the same as the broader SAM-FSS lineage surveyed earlier
(FSSAM, OpenWorldSAM, FSS-SAM3): **ignore the concern in the body text;
optionally use sub-table grouping or per-baseline footnotes to mark
training-data conditions**.

What to copy for OpenV-GFSS:

1. **VRP-SAM Table 1 pattern.** Group "Foundation-based FSS" in a sub-block
   with an explicit marker (we can use † to match VRP-SAM's convention).
   This is the most established precedent for separating SAM-based rows
   from trained-from-scratch rows.

2. **SAM-CLIP Table 2 footnote pattern.** Where a baseline's training
   conditions differ from ours (e.g. trained on the in-domain dataset),
   call it out in a table footnote rather than in prose.

3. **Hossain CVPR 2024 page 3 as the limitations citation.** This remains
   the only direct acknowledgment of SAM-pretraining-overlap in the GFSS
   lineage. VRP-SAM and SAM-CLIP do not provide additional language for
   our §5 paragraph. The Hossain quote stands alone as the principled
   citation.

4. **Do NOT build a held-out benchmark.** Neither VRP-SAM nor SAM-CLIP
   does this. Reviewers in this lineage do not expect it.

5. **Do NOT segregate ourselves from non-SAM baselines.** Both papers
   report SAM-based and non-SAM rows in the same table. We do the same,
   with the † marker for transparency.

## References

- Sun et al., **VRP-SAM**, CVPR 2024, pp. 23565-23574. Sections 5.1, 5.4,
  Tables 1, 2, 4.
- Wang et al., **SAM-CLIP**, arxiv 2310.15308v4, 2024. Section 4.1, Tables 2, 5.
- Hossain et al., **Visual Prompting for GFSS**, CVPR 2024, page 3,
  "Concurrent Work" paragraph. The only direct acknowledgment of
  SAM-pretraining leakage in the GFSS lineage.
