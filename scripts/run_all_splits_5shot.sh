#!/usr/bin/env bash
# Run strict GFSS eval on all 4 PASCAL-5^i splits, 5-shot.
#
# Mirrors run_all_splits.sh but points at the *_5shot_sam3.yaml configs.
# 5-shot adds K=5 support encodings per run (cheap — one-time per run);
# per-query cost is dominated by SAM3 PCS over 20 classes and is unchanged.
# Expected total time at full val × 5 runs is therefore similar to 1-shot
# (~64 h).
#
# Usage:
#   bash scripts/run_all_splits_5shot.sh <max_episodes> <n_runs>
#
# Examples:
#   bash scripts/run_all_splits_5shot.sh 50 5      # variance probe (~2 h)
#   bash scripts/run_all_splits_5shot.sh -1 1      # full val, 1 run (~13 h)
#   bash scripts/run_all_splits_5shot.sh -1 5      # paper-quality   (~64 h)
#
# Per-split logs go to /tmp/eval_split{N}_5shot.log; the summary is
# extracted and printed at the end.

set -e
cd "$(dirname "$0")/.."

MAX_EP=${1:-50}
N_RUNS=${2:-5}

echo "==========================================================="
echo "Strict GFSS 5-shot sweep — max_episodes=${MAX_EP}  n_runs=${N_RUNS}"
echo "==========================================================="

for split in 0 1 2 3; do
    cfg="config/pascal_split${split}_5shot_sam3.yaml"
    log="/tmp/eval_split${split}_5shot.log"
    echo
    echo "--- split ${split} (5-shot) → ${log} ---"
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
echo "FINAL SUMMARY — 5-shot (per split)"
echo "==========================================================="
for split in 0 1 2 3; do
    log="/tmp/eval_split${split}_5shot.log"
    echo
    echo "--- split ${split} (5-shot) ---"
    grep -E "Average (base|novel) mIoU|Harmonic mean" "${log}" || echo "(no summary found in ${log})"
done
