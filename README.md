# openvgfss — Training-Free Open-Vocabulary GFSS

Paper-3 codebase. Sibling of `dinov2-m2former-npgfss/`. Independent of the
BMVC paper (frozen) and of the deleted `agenticgfss/`.

## Idea (one paragraph)

Existing GFSS is either fine-tuned and closed-vocabulary, or open-vocabulary
but not GFSS-protocol-compliant (OpenWorldSAM ignores simultaneous base+novel
evaluation). We propose a strictly training-free, open-vocabulary GFSS
pipeline that combines a vision-language model (LLaVA-1.5-7B) for semantic
grounding with SAM for geometry, and CLIP for patch-level refinement. The
two-tier prompting separates *what* is in the image (VLM) from *where* it is
precisely (SAM + CLIP). Strict-GFSS evaluation: 15 base + 5 novel classes
predicted simultaneously.

## Status

See `PHASE_LOG.md` for the running log.

## Layout

```
openvgfss/
├── README.md
├── PHASE_LOG.md
├── data -> ../dinov2-m2former/data        # symlink
├── exp  -> ../dinov2-m2former/exp         # symlink (SAM1 weights live here)
├── src/
│   ├── _torch_compat.py    # SAM3 / torch-2.1 compat shim
│   ├── vlm_grounding.py    # LLaVA-1.5-7B wrapper (Tier-1)
│   ├── sam_backend.py      # SAM1 (and optional SAM3) wrapper
│   ├── tier1_semantic.py   # VLM → SAM prompt → coarse mask
│   ├── tier2_geometric.py  # CLIP patch scoring → refinement
│   ├── pipeline.py         # combined inference
│   └── test_ovgfss.py      # entry point
├── config/
│   └── pascal_split0_ovgfss.yaml
├── phase0/                 # feasibility checks
└── logs/
```

## Running

```bash
# (Phase 0 already done — see PHASE_LOG.md)

# Phase 1+: end-to-end inference (PASCAL split 0, 1-shot)
python -m src.test_ovgfss --config config/pascal_split0_ovgfss.yaml
```

## Constraints

- torch 2.1.2+cu121 — pinned; do not bump (MSDeformAttn breaks).
- Tesla T4, 15 GB — LLaVA must be staged separately from CLIP+SAM.
- SAM3 is gated on HF — disabled unless an HF token with access is provided.
