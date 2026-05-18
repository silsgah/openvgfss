#!/usr/bin/env bash
# Run strict GFSS eval on all 4 PASCAL-5^i splits.
#
# Usage:
#   bash scripts/run_all_splits.sh <max_episodes> <n_runs>
#
# Examples:
#   bash scripts/run_all_splits.sh 50 5      # quick variance probe (~2 h total)
#   bash scripts/run_all_splits.sh -1 1      # full val, 1 run    (~13 h total)
#   bash scripts/run_all_splits.sh -1 5      # paper-quality      (~64 h total)
#
# Each split's full log goes to /tmp/eval_split{N}.log; the per-run summary
# lines (base / novel / harmonic) are extracted and printed at the end.

set -e
cd "$(dirname "$0")/.."

MAX_EP=${1:-50}
N_RUNS=${2:-5}

echo "==========================================================="
echo "Strict GFSS sweep — max_episodes=${MAX_EP}  n_runs=${N_RUNS}"
echo "==========================================================="

for split in 0 1 2 3; do
    cfg="config/pascal_split${split}_1shot_sam3.yaml"
    log="/tmp/eval_split${split}.log"
    echo
    echo "--- split ${split} → ${log} ---"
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
echo "FINAL SUMMARY (per split)"
echo "==========================================================="
for split in 0 1 2 3; do
    log="/tmp/eval_split${split}.log"
    echo
    echo "--- split ${split} ---"
    grep -E "Average (base|novel) mIoU|Harmonic mean" "${log}" || echo "(no summary found in ${log})"
done
