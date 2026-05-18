#!/usr/bin/env bash
# Run strict GFSS eval on all 4 COCO-20^i splits, 1-shot.
#
# Usage:
#   bash scripts/run_all_splits_coco.sh <max_episodes> <n_runs>
#
# Examples:
#   bash scripts/run_all_splits_coco.sh 50 5      # quick variance probe
#   bash scripts/run_all_splits_coco.sh -1 1      # full val × 1 run  (PAPER FLOOR; ~12 days sequential on L4)
#   bash scripts/run_all_splits_coco.sh -1 5      # full val × 5 runs (~60 days — not realistic on one GPU)
#
# Each split's full log goes to /tmp/eval_coco_split{N}.log; the per-run
# summary lines (base / novel / harmonic) are extracted and printed at the
# end.
#
# This mirrors run_all_splits.sh exactly except for:
#   - config: coco_split{N}_1shot_sam3.yaml  (instead of pascal_split{N}_...)
#   - log:    /tmp/eval_coco_split{N}.log    (avoid clobbering pascal logs)
#   - OPENVGFSS.gfss_method sam3_pcs override — same line as the PASCAL
#     wrapper. Required: the YAML default of "dualstream" is a documented
#     negative result; the paper-grade method is sam3_pcs.

set -e
cd "$(dirname "$0")/.."

MAX_EP=${1:-50}
N_RUNS=${2:-5}

echo "==========================================================="
echo "Strict GFSS sweep (COCO) — max_episodes=${MAX_EP}  n_runs=${N_RUNS}"
echo "==========================================================="

for split in 0 1 2 3; do
    cfg="config/coco_split${split}_1shot_sam3.yaml"
    log="/tmp/eval_coco_split${split}.log"
    echo
    echo "--- COCO split ${split} → ${log} ---"
    python scripts/test_strict_gfss.py \
        --config "${cfg}" \
        --opts \
            DATA.image_size 1024 \
            OPENVGFSS.max_episodes "${MAX_EP}" \
            OPENVGFSS.n_runs_override "${N_RUNS}" \
            OPENVGFSS.gfss_method sam3_pcs \
        2>&1 | tee "${log}"
done

echo
echo "==========================================================="
echo "FINAL SUMMARY (COCO, per split)"
echo "==========================================================="
for split in 0 1 2 3; do
    log="/tmp/eval_coco_split${split}.log"
    echo
    echo "--- COCO split ${split} ---"
    grep -E "Average (base|novel) mIoU|Harmonic mean" "${log}" || echo "(no summary found in ${log})"
done
