
\documentclass{article} % For LaTeX2e
\usepackage[submission]{colm2026_conference}

\usepackage{microtype}
\usepackage{hyperref}
\usepackage{url}
\usepackage{booktabs}
\usepackage[utf8]{inputenc}
\usepackage{textgreek}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{booktabs}
\usepackage{tabularx}
\usepackage{multirow}
% NOTE: including geometry package
% The geometery package modifies some page properties when used. This can dramatically change the page margins, leading to severe template violation, and potential desk rejection. If the package is required, it can be used with the "pass" flag to skip the default page modifications, as in the following line:
% \usepackage[pass]{geometry}

\usepackage{lineno}

\definecolor{darkblue}{rgb}{0, 0, 0.5}
\hypersetup{colorlinks=true, citecolor=darkblue, linkcolor=darkblue, urlcolor=darkblue}


\title{Semantic Arbitration as Interpretability:\\ Decomposing Foundation-Model Hallucination in Training-Free Generalised Few-Shot Segmentation}

% Authors must not appear in the submitted version. This should be be taken care of automatically as long as you are using the "submission" option for the colm2026_conference package. But it's on the authors to verify. Non-anonymous submissions will be rejected without review.

\author{Antiquus S.~Hippocampus, Natalia Cerebro \& Amelie P. Amygdale \thanks{ Use footnote for providing further information
about author (webpage, alternative address)---\emph{not} for acknowledging
funding agencies.  Funding acknowledgements go at the end of the paper.} \\
Department of Computer Science\\
Cranberry-Lemon University\\
Pittsburgh, PA 15213, USA \\
\texttt{\{hippo,brain,jen\}@cs.cranberry-lemon.edu} \\
\And
Ji Q. Ren \& Yevgeny LeNet \\
Department of Computational Neuroscience \\
University of the Witwatersrand \\
Joburg, South Africa \\
\texttt{\{robot,net\}@wits.ac.za} \\
\AND
Coauthor \\
Affiliation \\
Address \\
\texttt{email}
}

% The \author macro works with any number of authors. There are two commands
% used to separate the names and addresses of multiple authors: \And and \AND.
%
% Using \And between authors leaves it to \LaTeX{} to determine where to break
% the lines. Using \AND forces a linebreak at that point. So, if \LaTeX{}
% puts 3 of 4 authors names on the first line, and the last on the second
% line, try using \AND instead of \And before the third author name.

\newcommand{\fix}{\marginpar{FIX}}
\newcommand{\new}{\marginpar{NEW}}

\begin{document}

\ifcolmsubmission
\linenumbers
\fi

\maketitle

\begin{abstract}
Interpretability research on foundation models has largely focused on probing internal representations. We argue that *architectural transparency* offers a complementary lens: when a system is composed entirely of frozen, unmodified foundation models with no task-specific adaptation, every prediction becomes attributable to a specific, identifiable evidence source. We demonstrate this principle through Open-V, a training-free framework for Generalised Few-Shot Semantic Segmentation (GFSS) that coordinates SAM3’s Promptable Concept Segmentation and a K-shot CLIP support centroid through calibrated per-pixel semantic arbitration. Because Open-V introduces no trainable components, its single mixing parameter α functions as a continuous prior-attribution dial — making the relative contribution of each frozen evidence source directly measurable. Sweeping α across in-distribution and label-disjoint vocabularies reveals three distinct hallucination regimes (prior-dominant, ambiguity-resolving, and prior-conflicting), quantifies prior-coverage degradation without internal probing, and identifies when visual grounding corrects versus introduces semantic errors. We further show that a spatial-alignment confound silently corrupts the interpretability of foundation-model segmentation results across architectures, shifting harmonic-mean mIoU by over 37 percentage points, and provide a minimal diagnostic. Together these findings support a broader principle: training-free composition of frozen priors is a rigorous interpretability instrument, one that makes hallucination sources attributable and failure modes diagnostically transparent.
\end{abstract}

\section{Introduction}

Interpretability research on foundation models has largely focused on probing internal representations — identifying circuits, attention heads, and feature directions that explain model behaviour from within. We argue that *architectural transparency* offers a complementary lens: when a system is composed entirely of frozen, unmodified foundation models with no task-specific adaptation, every prediction becomes attributable to a specific, identifiable evidence source. Failures cannot be absorbed by learned parameters; they surface as geometric or calibration failures in the frozen prior itself.

We demonstrate this principle through **Open-V**, a training-free framework for Generalised Few-Shot Semantic Segmentation (GFSS) that coordinates two frozen foundation models — SAM3’s Promptable Concept Segmentation (PCS) and a K-shot CLIP support centroid — through calibrated per-pixel semantic arbitration. Open-V was designed as a segmentation system, but its frozen architecture makes it function as a controlled interpretability instrument: the relative contribution of each evidence source is continuously adjustable through a single parameter α, making prior attribution measurable without any internal probing.

Our analysis yields three findings of interpretability significance. **First**, the contribution of CLIP’s visual centroid relative to SAM3’s text prior scales directly with prior-coverage degradation: on label-disjoint vocabulary, the visual centroid’s influence widens by 6.6× relative to in-distribution classes, providing a quantitative, probe-free measure of text-prior hallucination. **Second**, per-class α-sensitivity reveals three distinct hallucination regimes — prior-dominant, ambiguity-resolving, and prior-conflicting — each with a qualitatively different relationship between visual grounding and segmentation quality. **Third**, we characterise a spatial-alignment confound that silently corrupts the interpretability of foundation-model segmentation results across architectures, shifting harmonic-mean mIoU by over 37 percentage points, and provide a minimal diagnostic that surfaces it.

Together these findings support a broader principle: **as foundation models grow stronger, the scarce resource in few-shot recognition shifts from learned representations to calibrated arbitration among frozen priors**. Designing and interpreting that arbitration is the key challenge — and training-free systems are the natural instrument for studying it.


\section{Open-V as an Interpretability Instrument}
\subsection{Framework Overview}
Open-V coordinates two frozen foundation models through calibrated per-pixel semantic arbitration. A query image is processed by SAM3’s Promptable Concept Segmentation (PCS), which accepts a bare class name and returns a set of instance masks with calibrated presence scores for every class in the joint base-plus-novel vocabulary. For novel classes only, each SAM3 instance is reranked by its cosine similarity to a K-shot CLIP support centroid — a single L2-normalised average of foreground-cropped support embeddings computed once per evaluation run. The reranked scores are fused with SAM3 confidence through a linear mixing weight α:

$$\tilde{s}*{c,j} = (1 - \alpha), s*{c,j} + \alpha, e_{c,j}^\top v_c, \quad \alpha \in [0, 1]$$

where $s_{c,j}$ is SAM3’s calibrated instance confidence, $e_{c,j}$ is the CLIP embedding of the query crop, and $v_c$ is the L2-normalised support centroid. After a presence floor $\tau_{\text{PCS}}$ filters low-confidence instances, class-level masks are resolved by per-pixel arg-max over calibrated class scores. Critically, Open-V introduces no trainable components at any stage. SAM3 and CLIP are frozen; the CLIP centroid is computed analytically from support embeddings; the arbitration rule is a fixed arg-max. Every design choice is calibration and combination, not model fitting.
\subsection{The Interpretability Properties of Frozen Composition}
Three properties follow directly from Open-V’s training-free design that would not hold for any trained system.

Full attribution. Every pixel prediction traces to exactly one of two frozen evidence sources, SAM3’s text-conditioned prior or the CLIP visual centroid — through the mixing weight $\alpha$. There are no learned residuals, adapter weights, or prompt vectors that absorb prediction error invisibly. When the system fails, the failure is geometrically localised: either the text prior produced a wrong mask, the visual centroid reranked it incorrectly, or the presence floor miscalibrated confidence.

Continuous prior dial. The parameter $\alpha \in [0, 1]$ continuously controls the relative contribution of each evidence source. At $\alpha = 0$ every novel-class prediction is fully attributable to SAM3’s text prior; at $\alpha = 1$ it is fully attributable to the CLIP visual centroid. Sweeping $\alpha$ therefore measures the information contribution of each source without probing internal representations — it is an external, architectural attribution instrument.

Vocabulary-as-input. Because the class vocabulary is an argument to the arbitration step rather than a property of model weights, Open-V can be evaluated on arbitrary class sets without retraining. This makes it possible to study how prior coverage varies across vocabularies — in-distribution classes, label-disjoint classes, concept-ambiguous classes — by simply changing the input class list and re-running inference.

These three properties make Open-V a natural instrument for the questions we pursue: what does the text prior actually encode, when does it hallucinate, and what does the visual centroid correct?

These three properties make Open-V a natural instrument for the questions we pursue: what does the text prior actually encode, when does it hallucinate, and what does the visual centroid correct?
\section{Three Hallucination Regimes Under Prior-Coverage Shift}
\subsection{The α-Sweep as a Prior-Attribution Instrument}
We operationalise prior attribution through a systematic sweep of α across two evaluation settings: PASCAL-5i (in-distribution vocabulary, classes within SAM3’s pretraining scope) and ADE-OW (label-disjoint vocabulary, 26 classes whose WordNet synsets share no lemma with PASCAL VOC, COCO-Stuff, or ImageNet-1K).

Table~\ref{tab:alpha_sensitivity} Effect of α on PASCAL-5i (split-0, 1-shot, 200-episode probe) and ADE-OW (K=5, 860 queries). The sweep span widens 6.6× on the label-disjoint vocabulary, tracking degradation of the foundation text prior.
\begin{table}[t]
\centering
\caption{Sensitivity analysis of $\alpha$ on PASCAL-5$^i$ HM and ADE-OW mIoU. The last column reports the performance difference relative to the PASCAL baseline ($\alpha=0.0$) on ADE-OW.}
\label{tab:alpha_sensitivity}
\begin{tabular}{lccc}
\toprule
$\alpha$ & PASCAL-5$^i$ HM (\%) & ADE-OW mIoU (\%) & $\Delta$ vs. PASCAL Baseline \\
\midrule
0.0 & 76.45 & 60.65 & --- \\
0.3 & 76.46 & 60.64 & --- \\
0.5 & 76.55 & 60.95 & +0.30 \\
0.7 & 76.11 & 61.62 & +0.97 \\
1.0 & 76.47 & 58.72 & $-1.93$ \\
\midrule
\textbf{Sweep Span} & \textbf{0.44} & \textbf{2.90} & \textbf{6.6$\times$ Wider} \\
\bottomrule
\end{tabular}
\end{table}
On PASCAL-5i, sweeping α from 0 to 1 moves HM within a 0.44 pp band — the text prior is already accurate, visual centroid adds marginal correction. On ADE-OW the band widens to 2.90 pp and the optimal α shifts from 0.5 to 0.7, indicating the visual centroid becomes proportionally more informative as text-prior coverage degrades.

We define the Prior Reliance Ratio (PRR) as the α value that maximises performance on a given benchmark. PRR = 0.5 on PASCAL (balanced text/visual), PRR = 0.7 on ADE-OW (visual-centroid dominant). PRR is a zero-cost diagnostic of text-prior coverage that requires only an α-sweep on a small held-out set — no internal probing, no architectural modification.

The 6.6× widening of sweep span from PASCAL to ADE-OW is a quantitative measure of text-prior hallucination rate: on in-distribution vocabulary, the text prior produces accurate masks and the visual centroid cannot improve substantially; on label-disjoint vocabulary, the text prior hallucinates more frequently and the visual centroid has greater corrective leverage.
\subsection{Three Hallucination Regimes from Per-Class α-Sensitivity}
The aggregate PRR masks qualitatively distinct per-class behaviour. Examining per-class IoU as a function of α on ADE-OW reveals three hallucination regimes:
Table~\ref{tab:regime_analysis} Per-class α-sensitivity on ADE-OW reveals three distinct hallucination regimes. Representative classes shown; n = query count.
\begin{table*}[t]
\centering
\small
\caption{Representative ADE-OW classes illustrating three arbitration regimes as the centroid weight $\alpha$ varies.}
\label{tab:regime_analysis}
\begin{tabularx}{\textwidth}{llcccccX}
\toprule
Regime & Class & $\alpha=0$ & $\alpha=0.5$ & $\alpha=0.7$ & $\alpha=1.0$ & $n$ & Interpretation \\
\midrule

\multirow{3}{*}{Prior-dominant}
& tower      & 93.0 & 93.0 & 93.0 & 92.8 & 9   & Text prior is already accurate; centroid information provides little additional benefit. \\
& flag       & 84.7 & 84.8 & 84.7 & 84.7 & 49  & \\
& stairway   & 80.7 & 80.7 & 80.7 & 80.7 & 44  & \\

\midrule

\multirow{3}{*}{Ambiguity-resolving}
& sconce      & 41.2 & 47.3 & 51.0 & 41.7 & 96  & Text prior is partially ambiguous; centroid information helps recover the correct semantic class. \\
& basket      & 54.3 & 59.3 & 59.1 & 55.1 & 63  & \\
& streetlight & 65.7 & 67.2 & 67.6 & 67.9 & 228 & \\

\midrule

\multirow{3}{*}{Prior-conflicting}
& chandelier & 73.5 & 70.3 & 68.7 & 44.6 & 51  & Text prior is accurate, while centroid evidence introduces semantic confusion. \\
& fan         & 83.8 & 82.6 & 72.6 & 73.3 & 35  & \\
& lamp        & 72.5 & 72.8 & 71.1 & 61.5 & 274 & \\

\bottomrule
\end{tabularx}
\end{table*}
The three regimes have distinct interpretability signatures:

Prior-dominant classes show flat IoU across α. The text prior is already well-grounded for these concepts — SAM3’s pretraining vocabulary covers them accurately, and the visual centroid provides no additional discriminative signal. Hallucination rate is near zero regardless of visual evidence weight.

Ambiguity-resolving classes show a clear IoU peak at an interior α value. The text prior partially hallucinates — SAM3 produces plausible but semantically imprecise masks for visually ambiguous concepts (sconce: a wall-mounted fixture whose text description is under-specified relative to its visual appearance). The visual centroid resolves this ambiguity by anchoring predictions to the specific visual appearance of the support examples, recovering up to 9.8 pp IoU (sconce: 41.2 → 51.0 at α=0.7). This is the regime where visual grounding provides genuine corrective value.

\paragraph{Prior-conflicting classes.}
Prior-conflicting classes exhibit substantial performance degradation as the centroid weight increases, particularly under pure visual reliance ($\alpha=1.0$). For these categories, the text prior is already accurate, whereas the visual centroid introduces semantic confusion. This behavior suggests that the CLIP embedding space is insufficiently discriminative for fine-grained visual concepts (e.g., \emph{chandelier} versus \emph{lamp}, or \emph{fan} versus other ceiling fixtures), causing predictions to be attracted toward visually similar but semantically distinct support examples. The most pronounced failure occurs for \emph{chandelier}, whose IoU drops from 73.5\% at $\alpha=0$ to 44.6\% at $\alpha=1.0$ ($\Delta=-28.9$ pp). This result indicates that the visual centroid itself can become a source of hallucination when CLIP's embedding geometry conflates closely related categories.

The practical implication is that the optimal evidence combination is class-dependent. A single global α cannot simultaneously serve all three regimes, and the convex combination over either extreme is empirically motivated by this asymmetry.

\subsection{Cross-Fold Variance as Prior-Coverage Signal}
The COCO-20$^i$ cross-fold results provide a complementary view of arbitration behavior at the vocabulary level. Split~1, whose novel classes consist largely of common object categories (e.g., \emph{bicycle}, \emph{bus}, \emph{bear}, and \emph{pizza}), achieves a novel mIoU of 66.49\%. In contrast, Splits~2 and~3 contain several semantically ambiguous or sparsely represented concepts, resulting in lower novel mIoU values of 55.16\% and 51.95\%, respectively. This corresponds to a cross-fold variation of 14.5 percentage points.

Notably, this variance does not appear to be driven solely by scene complexity or segmentation difficulty. Instead, it suggests heterogeneity in the quality of SAM3's text-prior representations across vocabulary items. The class \emph{mouse} is particularly illustrative, as its textual label is polysemous and may refer either to an animal or a computer input device. Despite the availability of visual support examples, the class achieves 0\% detection in both splits. This behavior indicates that ambiguity in the text representation can propagate through the prior-generation process, leading to systematic failures for certain concepts. Importantly, such failures can be identified through class-level performance patterns without requiring direct inspection of the model's internal representations.
\section{Spatial Alignment as a Prerequisite for Interpretability}
\subsection{The Confound}
Foundation-model segmentation pipelines often combine components that employ different image preprocessing conventions. SAM3 uses an aspect-ratio-preserving letterbox transformation, in which the longest image side is resized to a fixed resolution $S$ and the remaining area is zero-padded to produce an $S \times S$ input. In contrast, naïve integrations frequently apply a direct square resize to $S \times S$. These preprocessing schemes are equivalent only for square images; otherwise, they induce a mismatch between the prediction and evaluation coordinate frames.
This misalignment is not apparent from image resolution, mask resolution, or foreground pixel statistics. Instead, its effects emerge at the class level through degraded IoU on spatially localized objects. Because off-centre objects undergo a larger normalized displacement under inconsistent coordinate transforms, their predicted masks may be systematically shifted relative to the ground truth. For a representative PASCAL VOC image ($H=375$, $W=500$, $S=1024$), the resulting displacement can reach approximately $8\%$ of the normalized image extent. Such shifts are sufficient to substantially reduce IoU for small objects, whose overlap support is inherently limited along the displaced dimension.
\subsection{Quantitative Impact}
\begin{table}[t]
\centering
\small
\caption{Spatial-alignment diagnosis on PASCAL-5$^i$ split-0 (1-shot, 200-episode evaluation) under two predictor backbones. Square-stretch preprocessing ($\texttt{cv2.resize}$) induces a consistent performance collapse across architectures, highlighting the sensitivity of foundation-segmenter integration to coordinate misalignment.}
\label{tab:spatial_alignment}
\begin{tabular}{lcccc}
\toprule
Backbone & Preprocessing & mIoU-B & mIoU-N & HM \\
\midrule
SAM3-PCS    & letterbox   & 75.94 & 70.14 & 72.92 \\
SAM3-PCS    & cv2.resize  & 40.93 & 31.81 & 35.79 \\
SAM2 + CLIP & letterbox   & 26.19 & 31.51 & 28.61 \\
SAM2 + CLIP & cv2.resize  & 15.35 & 10.19 & 12.25 \\
\midrule
$\Delta$ (SAM3-PCS)    & lbox $\rightarrow$ sq & $-35.01$ & $-38.33$ & $\mathbf{-37.13}$ \\
$\Delta$ (SAM2 + CLIP) & lbox $\rightarrow$ sq & $-10.84$ & $-21.32$ & $\mathbf{-16.36}$ \\
\bottomrule
\end{tabular}
\end{table}

Switching from letterbox to square-stretch preprocessing reduces SAM3-PCS performance from 72.92 to 35.79 HM, corresponding to a 37.13 percentage-point drop induced solely by a preprocessing change. The same effect is observed for SAM2+CLIP, which degrades by 16.36 percentage points under the identical transformation. Despite differences in architecture and pretraining data, both foundation segmenters exhibit consistent failure under the square-stretch setting.

This cross-architecture replication suggests that the degradation is not model-specific, but instead arises from a systematic mismatch in preprocessing conventions within foundation-segmenter integration pipelines.
\subsection{Why This Is an Interpretability Failure}
The spatial-alignment confound is not merely a benchmarking artifact, but a failure mode for interpretability. Under misaligned evaluation, performance degradations may be incorrectly attributed to model components such as the support-conditioning mechanism, the novel-class head, or the few-shot adaptation pathway, when the true source is a coordinate-frame mismatch that is not captured by standard diagnostic checks. As a result, mechanistic analyses of foundation-model segmentation can draw incorrect attribution conclusions if preprocessing consistency is not enforced.

We therefore recommend a minimal diagnostic to detect such mismatches: compute the mean object-centroid displacement between the predictor transform $T_{\text{pred}}(I)$ and the evaluator transform $T_{\text{eval}}(I)$ over a small validation subset. A displacement exceeding a small fraction of the canvas (particularly for spatially compact objects) indicates potential incompatibility between preprocessing pipelines.
\begin{verbatim}
def centroid_displacement(I_shape, S, mask):
    H, W = I_shape
    ys, xs = np.where(mask)
    cy, cx = ys.mean(), xs.mean()

    r = S / max(H, W)
    py, px = (S - r * H) / 2, (S - r * W) / 2
    ly, lx = py + r * cy, px + r * cx      # letterbox
    sy, sx = (S / H) * cy, (S / W) * cx    # square-stretch

    return np.hypot(ly - sy, lx - sx) / S
\end{verbatim}
\section{Actionable Insights for the Interpretability Community}
\paragraph{Key takeaways.}
Our analysis yields three practical implications for foundation-model segmentation.

\textbf{PRR as a zero-cost prior-coverage diagnostic.}
Sweeping $\alpha$ on a small held-out set and computing the Prior Reliance Ratio (PRR) requires no architectural modification, internal probing, or additional training. This makes it suitable for rapid assessment of foundation-model coverage in downstream domains such as medical imaging, remote sensing, and legal document analysis. A PRR near 0.5 indicates balanced reliance on text and visual priors, whereas higher values suggest increased dependence on text priors and reduced effectiveness of visual grounding.

\textbf{Regime classification for predicting visual grounding utility.}
A small $\alpha$-sweep on a validation subset can be used to categorize classes into prior-dominant, ambiguity-resolving, and prior-conflicting regimes. This classification provides a simple predictive signal for when visual grounding is beneficial: prior-dominant classes require minimal visual correction, ambiguity-resolving classes benefit from it, and prior-conflicting classes may experience degradation under excessive visual weighting. Importantly, this procedure reuses the same computation as standard hyperparameter tuning.

\textbf{Alignment validation for interpretability.}
We further highlight spatial alignment between predictor and evaluator as a necessary prerequisite for interpretability in foundation-model segmentation. The centroid-displacement diagnostic reveals performance gaps (up to 37 percentage points HM in our experiments) that are not captured by standard evaluation checks. As such, without enforcing preprocessing consistency, mechanistic attributions to model components may reflect evaluation artifacts rather than model behavior.
\section{Conclusion}
We have argued that training-free composition of frozen foundation models can serve as an interpretability instrument. By eliminating task-specific adaptation, Open-V attributes each prediction to a set of frozen priors mediated by a continuously adjustable mixing parameter. Sweeping this parameter across vocabulary settings reveals three distinct regimes of behavior, enables measurement of prior-coverage variation without internal probing, and identifies cases where visual grounding either corrects or introduces semantic errors. In addition, the spatial-alignment confound, which induces up to a 37 percentage-point shift in HM across architectures, highlights the importance of controlling for evaluation-space consistency when drawing interpretability conclusions in foundation-model segmentation.

More broadly, these results suggest a methodological shift in few-shot recognition: as foundation models improve, performance becomes increasingly determined not only by learned representations, but also by how frozen priors are composed and calibrated. Training-free systems, by construction, expose this compositional structure, providing a transparent view into both the capabilities and failure modes of foundation models.

\bibliography{colm2026_conference}
\bibliographystyle{colm2026_conference}

\end{document}
