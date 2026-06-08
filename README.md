# Open-V: Training-Free Generalized Few-Shot Segmentation through Open-Vocabulary Semantic Arbitration

Open-V is a **strictly training-free** framework for Generalized Few-Shot
Semantic Segmentation (GFSS). Instead of adapting a segmenter to absorb new
classes, it reframes GFSS as **open-vocabulary semantic arbitration** over
frozen foundation-model priors: SAM3 Promptable Concept Segmentation (PCS)
supplies text-conditioned instance masks, a $K$-shot CLIP support centroid
supplies a few-shot visual anchor for novel classes, and a calibrated
per-pixel arg-max adjudicates between them. No component is trained or
fine-tuned, and the class vocabulary is a runtime argument.

> Gah, S. K. and Owusu, E. *Training-Free Generalized Few-Shot Segmentation
> through Open-Vocabulary Semantic Arbitration.* Preprint, 2026.

---

## Highlights

- **Training-free.** Frozen SAM3 ViT-L and CLIP ViT-B/16; zero parameter
  updates, no episodic training, no support-set augmentation.
- **Open vocabulary at inference.** The category list is passed in at test
  time; changing it requires no retraining.
- **State-of-the-art GFSS.** On PASCAL-5$_i$ (1-shot) Open-V reaches
  **77.9 harmonic-mean mIoU**, surpassing the strongest trained baseline by
  **+17.7 HM**, under the strict joint base+novel protocol.
- **A reproducibility finding.** We isolate a silent spatial-alignment
  confound between predictor and evaluator that can swing harmonic-mean mIoU
  by **>37 points**, and replicate it across two foundation backbones.

---

## Main results

### PASCAL-5$_i$ (strict GFSS, mean over 4 folds, full validation)

| Method | Trained | Open-vocab | mIoU$_b$ | mIoU$_n$ | HM |
|---|:---:|:---:|:---:|:---:|:---:|
| BCM | ✓ | | 75.0 | 47.0 | 57.8 |
| Visual Prompting | ✓ | | 74.9 | 50.3 | 60.2 |
| Open-V (no alignment fix) | | ✓ | 45.6 | 28.9 | 35.3 |
| Open-V (zero-shot, aligned)¹ | | ✓ | 76.0 | 76.9 | 76.5 |
| **Open-V (1-shot, α=0.5)** | | ✓ | **78.4** | **77.5** | **77.9** |
| Open-V (5-shot, α=0.5) | | ✓ | 78.5 | 76.9 | 77.6 |

<sub>¹ split-0 200-episode probe. Per-fold 1-shot HM: 77.49 / 78.89 / 78.84 / 76.20.</sub>

### COCO-20$^i$ (mean over 5 runs per fold)

| | mIoU$_b$ | mIoU$_n$ | HM (1-shot) | HM (5-shot) |
|---|:---:|:---:|:---:|:---:|
| Split-0 | 59.38 | 57.63 | 58.49 | 58.72 |
| Split-1 | 56.66 | 66.49 | 61.18 | 61.05 |
| Split-2 | 60.19 | 55.16 | 57.57 | 57.63 |
| Split-3 | 59.44 | 51.95 | 55.44 | 55.99 |
| **Mean** | **58.92** | **57.81** | **58.17** | **58.35** |

### Spatial-alignment diagnosis (PASCAL-5$_i$ split-0, 1-shot, 200-episode probe)

| Tier-1 backbone | Preprocess | mIoU$_b$ | mIoU$_n$ | HM |
|---|---|:---:|:---:|:---:|
| SAM3-PCS | letterbox | 75.94 | 70.14 | **72.92** |
| SAM3-PCS | square resize | 40.93 | 31.81 | 35.79 |
| SAM2 + CLIP | letterbox | 26.19 | 31.51 | 28.61 |
| SAM2 + CLIP | square resize | 15.35 | 10.19 | 12.25 |

Feeding the **same letterboxed frame** the GFSS loader produces directly into
the predictor (rather than re-reading the disk image with a square resize) is
the single change responsible for the +37.1 HM swing on SAM3-PCS.

---

## Method

```
Query image ──► SAM3 backbone (encoded once, cached)
                   │
   per class c ────┼──► SAM3-PCS decoder ──► instance masks + presence scores
                   │                              │
   novel c only ───┘                              ▼
   K-shot CLIP support centroid v_c ──► rerank instances by cosine sim
                                                  │
                          presence floor τ_PCS ───┤
                                                  ▼
                            class union + class score σ_c
                                                  │
                          (optional) boundary-band refinement
                                                  ▼
                       per-pixel arg-max over σ_c ──► label map
```

The reranked instance score linearly fuses the two evidence sources,
`s̃ = (1−α)·s_PCS + α·cos(e, v_c)`, with **α = 0.5** the only continuous
hyperparameter (applied to novel classes only; base classes are text-only).

---

## Installation

```bash
conda create -n openvgfss python=3.10 -y
conda activate openvgfss

# torch is PINNED — do not bump (MSDeformAttn breaks on newer builds)
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
pip install transformers opencv-python pyyaml scipy scikit-learn matplotlib pycocotools
```

SAM3 weights (`facebook/sam3`) are gated on Hugging Face; provide an access
token (`huggingface-cli login`) before running. CLIP (`openai/clip-vit-base-patch16`)
downloads automatically.

## Data

Open-V evaluates on three benchmarks; paths are set per config under `config/`.

- **PASCAL-5$_i$** — PASCAL VOC 2012 + SBD augmented masks.
- **COCO-20$^i$** — COCO 2017.
- **ADE-OW** — a 26-class subset of ADE-20K, label-disjoint from PASCAL VOC,
  COCO-Stuff, and ImageNet-1K. The construction script and class list live
  under `benchmarks/ade_ow/` (see `build_ade_ow.py`).

## Usage

Single split, strict-GFSS evaluation:

```bash
# COCO split-0, 5-shot, 1000 episodes × 5 runs
python scripts/test_strict_gfss.py \
    --config config/coco_split0_5shot_sam3.yaml \
    --opts DATA.image_size 1024 \
           OPENVGFSS.max_episodes 1000 \
           OPENVGFSS.n_runs_override 5 \
           OPENVGFSS.gfss_method sam3_pcs \
    2>&1 | tee logs/eval_coco_split0_5shot.log
```

```bash
# PASCAL split-0, 1-shot
python scripts/test_strict_gfss.py --config config/pascal_split0_1shot_sam3.yaml
```

All folds / both shots, and the ablations, are driven by the helper scripts:

```bash
bash scripts/run_all_splits.sh          # PASCAL, 1-shot, folds 0-3
bash scripts/run_all_splits_5shot.sh    # PASCAL, 5-shot
bash scripts/run_all_splits_coco.sh     # COCO-20^i
bash scripts/run_alpha_sweep.sh         # α ablation (PASCAL)
bash scripts/run_alpha_sweep_ade_ow.sh  # α ablation (ADE-OW)
bash scripts/run_alignment_principle.sh # spatial-alignment diagnosis
```

## Repository layout

```
openvgfss/
├── scripts/
│   ├── test_strict_gfss.py          # main strict-GFSS evaluation entry point
│   ├── run_all_splits*.sh           # PASCAL / COCO fold runners
│   ├── run_alpha_sweep*.sh          # α ablations
│   ├── run_alignment_principle.sh   # spatial-alignment diagnosis
│   └── eval_ade_ow_alpha_sweep.py   # ADE-OW α sweep
├── config/                          # per-benchmark / per-split YAMLs
├── benchmarks/ade_ow/               # ADE-OW construction + class list
└── openvgfss/                       # core package (PCS, centroid, arbitration)
```

## Citation

```bibtex
@article{gah2026openv,
  title  = {Training-Free Generalized Few-Shot Segmentation through
            Open-Vocabulary Semantic Arbitration},
  author = {Gah, Silas Kwabla and Owusu, Ebenezer},
  year   = {2026},
  note   = {Preprint}
}
```

## Acknowledgements

Built on frozen [SAM3](https://huggingface.co/facebook/sam3),
[SAM2](https://github.com/facebookresearch/sam2), and
[CLIP](https://github.com/openai/CLIP). Evaluation follows the strict GFSS
protocol of BCM and Visual Prompting for GFSS.
