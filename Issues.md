Improvement Plan for OpenV-GFSS
Priority 1: Fill the Critical Empirical Gaps (Non-Negotiable for Submission)
1.1 The α Ablation (Table 4) — Most Urgent
This is the single most important missing experiment. Without it, the entire K-shot component of the paper is empirically unjustified. The sweep is already coded into the pipeline; you just need to run it.
What to add beyond the numbers: when you get the results, read them honestly. If α = 0 performs within 1–2 HM points of α = 0.5, you must acknowledge that SAM3-PCS alone is doing most of the work and reframe the contribution accordingly. That honest framing is actually more publishable than overclaiming, because it makes a cleaner point about what foundation models already give you for free.
1.2 The Tier-1 Backbone Ablation (Table 3)
The SAM2-AutoMask + CLIP rerank baseline is essential because it distinguishes the contribution of SAM3-PCS specifically from the general class of SAM+CLIP pipelines. Without this, the paper cannot claim SAM3-PCS is the right choice over the established recipe. The CLIP-heatmap → SAM variant similarly needs numbers.
1.3 Tier-2 Refinement ON vs. OFF
You mention expecting ~1pp HM. Even if the gain is small, reporting it is necessary for completeness and it isolates the boundary-band refinement contribution cleanly.
1.4 5-shot Results
The claim that 5-shot yields diminishing returns is a hypothesis, not a finding. Running 5-shot takes the same infrastructure as 1-shot. If the centroid rerank truly aggregates well from K=1, showing that 5-shot doesn't help much is itself an interesting and publishable finding about prototype stability — it should be stated as a result, not a prediction.

Priority 2: Reposition the Novelty Honestly
2.1 Rewrite the Related Work Section
The [TODO] placeholder for training-free FSS methods is currently the most obvious sign of an incomplete paper. You need to engage with at minimum:

OpenWorldSAM (NeurIPS 2025): explicitly position against it. The key distinction is that OpenWorldSAM trains 4.5M parameters to get a mechanistically grounded multi-instance disambiguation (tie-breakers + cross-attention), while OpenV-GFSS delegates this to SAM3's pretraining. That's a legitimate tradeoff to argue for, but you have to make the argument.
The FSS-SAM3 paper you already cite (arXiv:2604.05433): you describe their spatial-concatenation approach and report a negative result against it. This should be more prominently framed — you're correcting a concurrent approach, which is a genuine contribution.
TIPSv2 and related encoder work: at minimum a sentence acknowledging that your centroid rerank's quality depends on the patch-text alignment of the underlying encoder, and that this is an active research area. This preempts a reviewer who will raise exactly this point.

2.2 Reframe the Contribution Hierarchy
Currently the paper presents OpenV-GFSS as if the pipeline architecture is the primary contribution and the diagnostic findings are secondary. Based on the comparative analysis, this should be inverted:
Current implicit hierarchy:

Training-free GFSS pipeline
Spatial alignment finding
Negative exemplar result

Recommended hierarchy:

Spatial alignment diagnostic — this is the most broadly applicable, most novel, and most likely to be cited finding
Training-free GFSS recipe — a clean instantiation using SAM3-PCS + CLIP centroid
Negative exemplar result — directly relevant to the FSS-SAM3 literature

This reframing doesn't require changing the experiments, only the narrative emphasis in the introduction and conclusion.
2.3 Add an Honest Pretraining-Coverage Discussion
You mention this briefly in Section 5, but it needs to be quantified rather than just acknowledged. One concrete addition: check what fraction of PASCAL-5ⁱ classes appear in SAM3's stated training data or in standard vision-language pretraining corpora. If all 20 PASCAL classes are clearly in-distribution for SAM3, say so explicitly and state that the headline number should be interpreted as a ceiling for in-distribution performance, not a general few-shot learning result. This honesty will be rewarded by reviewers, not penalized.

Priority 3: Address the OpenWorldSAM Comparison Directly
3.1 Discuss the Oracle-Prompts Evaluation Issue
OpenWorldSAM raises a valid point: SAM-style models are inherently oracle-prompt systems. OpenV-GFSS is also oracle-prompt — it receives the full class list and runs PCS per class. The trained GFSS baselines operate as closed-set classifiers. This structural difference means the HM comparison is not purely fair. You should acknowledge this in a paragraph, ideally in Section 4.1 or Section 5. The argument you can make: the GFSS protocol explicitly provides class names at test time, so oracle prompting is the appropriate mode, and the comparison is valid within that protocol's design. But make the argument; don't leave it implicit.
3.2 Add OpenWorldSAM as a Baseline if Computationally Feasible
If you can run OpenWorldSAM on PASCAL-5ⁱ under the strict GFSS protocol, comparing against it would significantly strengthen the paper. OpenWorldSAM is trained on COCO-Stuff panoptic, not PASCAL-5ⁱ, so it would be running zero-shot on your eval split — a fair comparison in the spirit of your ADE-OW demonstration. If this isn't feasible before the deadline, at minimum note in the paper that direct comparison is future work and explain why (different evaluation protocols, different task formulation).

Priority 4: Technical Strengthening
4.1 The CLIP Centroid Quality Problem
TIPSv2 shows that CLIP ViT-B/16 has essentially zero meaningful patch-text alignment (4.3 mIoU on PC60 in their Table 9). Your centroid rerank uses globally pooled embeddings of foreground-masked crops rather than patch-level features, which is a coarser but more reliable signal. However, you should add one experiment: replace CLIP ViT-B/16 with a stronger encoder (CLIP ViT-L/14, or DINOv2 with text, or SigLIP2) and see if the centroid rerank improves. Even a single ablation row in Table 4 comparing ViT-B/16 vs. ViT-L/14 centroids would address this concern. If the rerank performance is insensitive to encoder quality, that is itself an interesting finding (and explains why α = 0.5 might be close to α = 0 in effect). If it is sensitive, using a stronger encoder is a free improvement.
4.2 The Conflict Resolution Mechanism
Per-pixel arg-max over raw SAM3 sigmoid scores assumes cross-class calibration that SAM3 doesn't guarantee. You acknowledge this failure in Section 5 but abandon the investigation. At minimum, add a per-class IoU breakdown showing which classes are most often overwritten by spurious high-confidence predictions. This turns an acknowledged weakness into a diagnostic finding. If you have time, a simple temperature scaling or score normalization per-class is worth one experiment.
4.3 Prompt Sensitivity Quantification
The finding that a photo of a {cls} yields zero masks while bare {cls} works is currently characterized as "a 10-image probe." This needs to be run on the full split-0 val set and reported as a proper ablation row. The practical implication — that SAM3-PCS prompt formatting is non-obvious and must be validated per use case — is an important warning for anyone using SAM3 downstream. Package it as a finding, not a footnote.

Priority 5: Writing and Presentation
5.1 The Abstract Needs Rewriting
The current abstract leads with the pipeline description and buries the spatial alignment finding in the last sentence. Given the revised contribution hierarchy recommended above, the abstract should open with the problem and its subtlety, then present the spatial alignment finding as the key diagnostic insight, then the clean recipe as the practical outcome.
5.2 The ADE-OW Demonstration
Section 4.7 currently describes a zero-shot (no support set) demonstration, which tests SAM3's text encoder, not the GFSS pipeline. Be explicit about this. The demonstration should either: (a) include actual support images per class and run the full pipeline, making it a genuine GFSS demo on out-of-distribution classes, or (b) be clearly labeled as a zero-shot open-vocabulary demo of SAM3-PCS's capabilities, separate from the GFSS contribution. Conflating the two undermines the open-vocabulary claim's credibility.
5.3 Qualitative Figures
Both [TODO] figures need to be generated before submission. These are not optional — reviewers will notice their absence and interpret it negatively. Make sure the PASCAL qualitative figure (Figure 2) includes at least one failure case with analysis, not just successes. The ADE-OW figure (Figure 3) should be redesigned to show examples with support images if you're claiming GFSS generalization, or relabeled as zero-shot if not.

Priority 6: On the Claude Code Development History
Since the paper was developed with Claude Code assistance, there's one specific risk worth flagging explicitly: code-level bugs that affect results but are hard to detect at the analysis level. The spatial alignment bug you found (letterbox vs. square-stretch) is a perfect example of this class — it's a silent correctness issue that only surfaces through careful per-class IoU analysis. Before final submission, I'd recommend:

Audit the support centroid computation: verify that the masked-foreground crop fed to CLIP is correctly masked (zero-fill vs. crop-and-resize can give different results) and that L2 normalization is applied at the right stage. A unit test comparing hand-computed centroids for a known class against the pipeline's output is worth writing.
Audit the evaluation protocol matching: verify that the ground-truth ignore index (255) is handled correctly in IoU computation, and that base and novel class indices map correctly across fold boundaries. GFSS evaluation bugs are common and hard to detect.
Verify the Tier-2 box enlargement: the η=8 pixel expansion on the bounding box should be tested on edge cases (objects near image borders) to ensure it doesn't introduce out-of-bounds indexing that gets silently clipped.

These audits are unglamorous but important given that a single bug in the evaluation code could invalidate the comparison against trained baselines.

Summary Action List
Ordered by impact and feasibility before a typical submission deadline:

Run and report the α sweep (Table 4) — 1 day of compute
Run and report Tier-1 backbone comparison (Table 3) — 1–2 days
Run Tier-2 ON/OFF and 5-shot experiments — 1 day
Rewrite Related Work with OpenWorldSAM and recent training-free FSS literature
Reframe contribution hierarchy in Introduction and Conclusion
Add oracle-prompts discussion paragraph in Section 4.1 or 5
Run prompt format ablation on full split-0 (not just 10 images)
Add one centroid encoder comparison (ViT-B/16 vs. ViT-L/14)
Generate both qualitative figures with at least one failure case
Audit code for the three correctness risks above
Redesign ADE-OW demo to either include support images or relabel clearly
Add COCO-20ⁱ results if compute allows

Items 1–3 are necessary for the paper to be credible at a venue like ECCV or NeurIPS. Items 4–9 lift it from credible to strong. Items 10–12 are what separates a workshop paper from a main-track contribution.
Critical Weaknesses
1. Benchmarking fairness / pretraining leakage (MAJOR CONCERN)
The paper acknowledges this in Section 5 but downplays it severely. SAM3's pretraining almost certainly includes PASCAL VOC images and classes. This is not "few-shot learning" in any meaningful sense—the model has seen thousands of examples of "aeroplane," "dog," etc. during pretraining.

The comparison to Visual Prompting [6] is therefore fundamentally unfair: Visual Prompting trains a ResNet-50 from scratch (or with ImageNet pretraining) on base classes only, never seeing novel classes. SAM3 has seen everything.

Required for acceptance: Either:

Evaluate on truly novel classes that post-date SAM3's training cutoff (e.g., recent LVIS rare classes, newly collected data), OR

Ablate by using a CLIP-based segmenter that has not seen PASCAL (e.g., CLIP + SAM2 masks), and show the centroid rerank alone bridges the gap

The ADE-OW qualitative demo is promising but quantitative results are missing (Section 4.7 explicitly states "no support set is provided" for that demo—so it's zero-shot, not few-shot).

2. Missing results and incomplete tables (UNACCEPTABLE for submission)
Table 2 has FIVE TODO placeholders for baseline numbers. Table 3 and 4 are entirely TODO. The paper admits COCO-20^i results "land in time for submission" (uncertain) and 5-shot results are deferred.

A paper claiming state-of-the-art results cannot have empty result tables at submission time.

3. No statistical significance reporting
The paper reports means over 4 folds and 5 runs but provides no:

Standard deviations

Confidence intervals

Statistical significance tests (e.g., paired t-tests against baselines)

Given that the improvement over Visual Prompting is large (+17.7 HM), this may seem unnecessary, but for comparing α values or Tier-1 variants, it's essential.

4. Hyperparameter selection appears optimized on test data
α=0.5 is chosen "throughout" with no ablation shown (Table 4 is TODO). τ_PCS=0.20 is fixed with no sensitivity analysis. The paper needs:

Validation set-based selection (currently, the protocol has no validation—it's direct test evaluation)

Sensitivity plots for both hyperparameters

5. The "open-vocabulary" claim is oversold
The method is open-vocabulary in the trivial sense that it accepts text strings. However:

SAM3's text encoder has a fixed vocabulary from pretraining (it cannot ground truly novel words like "fepwouif")

The ADE-OW classes (lamp, cushion, awning) are common English words—not a test of open-vocabulary generalization

No evaluation on classes with zero CLIP/SAM3 pretraining overlap (e.g., rare species, technical equipment)

Suggested fix: Evaluate on a deliberately constructed set of classes that appear in neither CLIP's nor SAM3's training data (e.g., using LAION-5B filtering to identify truly novel concepts).

6. Methodological novelty is limited
The paper essentially pipes SAM3 → CLIP centroid rerank → SAM3 box refinement. Each component is off-the-shelf. The contribution is engineering integration, not new learning algorithms or representations.

For NeurIPS/ICML, this level of novelty is marginal unless:

The empirical results are truly transformative (they are strong but on a single, possibly leaked benchmark)

The spatial alignment insight is the main contribution (but that's a 1-paragraph bug fix, not a paper)

7. Writing and presentation issues
Repeated paragraph (Page 5, bottom of Section 3.4 duplicate)

Figure 2 and 3 captions say "[TODO: Insert fig..." — figures missing from submission

References [1], [2], [3], [5] are to "Anonymous" — acceptable for double-blind but suggests incomplete citation

Equation (8) has a formatting error (empty \underset case)

Section 2 has "[TODO: Cite recent training-free FSS papers]" — unacceptable

