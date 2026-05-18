#!/usr/bin/env bash
# Ablation: sweep the CLIP-centroid fusion weight alpha on PASCAL split-0.
#
# Fills Table 4 of the paper (Issues.md §1.1). For each alpha in
# {0.0, 0.3, 0.5, 0.7, 1.0} we run a fixed-budget eval on split-0 and
# extract base / novel mIoU + harmonic mean from the per-run summary.
#
# Notes on the two alpha knobs:
#   - OPENVGFSS.tier1_support_alpha gates whether support centroids are
#     built (test_strict_gfss.py:351 checks > 0).
#   - OPENVGFSS.sam3_support_alpha is the fusion weight actually applied
#     inside the SAM3-PCS pipeline.
# We override BOTH to the same value so alpha=0 cleanly disables the
# CLIP-centroid arm and alpha>0 builds and fuses with the same weight.
#
# Usage:
#   bash scripts/run_alpha_sweep.sh [max_episodes] [n_runs]
#
# Defaults: max_episodes=200, n_runs=1.
# Compute: ~2h per alpha on split-0 at max_episodes=200 (full val ~13h).
#
# Per-alpha logs go to logs/alpha_sweep/alpha_${a}.log. Final table is
# printed to stdout and appended to logs/alpha_sweep/SUMMARY.md.

set -e
cd "$(dirname "$0")/.."

MAX_EP=${1:-200}
N_RUNS=${2:-1}

LOG_DIR="logs/alpha_sweep"
mkdir -p "${LOG_DIR}"

ALPHAS=(0.0 0.3 0.5 0.7 1.0)

echo "==========================================================="
echo "Alpha sweep on PASCAL split-0"
echo "  max_episodes=${MAX_EP}  n_runs=${N_RUNS}"
echo "  alphas=${ALPHAS[*]}"
echo "  logs   =${LOG_DIR}/"
echo "==========================================================="

for alpha in "${ALPHAS[@]}"; do
    log="${LOG_DIR}/alpha_${alpha}.log"
    echo
    echo "--- alpha=${alpha} -> ${log} ---"
    python scripts/test_strict_gfss.py \
        --config config/pascal_split0_1shot_sam3.yaml \
        --opts \
            DATA.image_size 1024 \
            OPENVGFSS.max_episodes "${MAX_EP}" \
            OPENVGFSS.n_runs_override "${N_RUNS}" \
            OPENVGFSS.gfss_method sam3_pcs \
            OPENVGFSS.tier1_support_alpha "${alpha}" \
            OPENVGFSS.sam3_support_alpha "${alpha}" \
        2>&1 | tee "${log}"
done

# Aggregate. Each log ends with the "OPENV-GFSS FINAL" block; we grep the
# three reportable lines plus the alpha tag for a one-row-per-alpha table.
SUMMARY="${LOG_DIR}/SUMMARY.md"
{
    echo
    echo "# Alpha sweep summary (PASCAL split-0)"
    echo
    echo "max_episodes=${MAX_EP}  n_runs=${N_RUNS}  date=$(date -Iseconds)"
    echo
    echo "| alpha | base mIoU | novel mIoU | harmonic |"
    echo "|------:|----------:|-----------:|---------:|"
    for alpha in "${ALPHAS[@]}"; do
        log="${LOG_DIR}/alpha_${alpha}.log"
        base=$(grep "Average base mIoU"  "${log}" | tail -1 | awk -F': ' '{print $2}')
        novel=$(grep "Average novel mIoU" "${log}" | tail -1 | awk -F': ' '{print $2}')
        hm=$(grep "Harmonic mean"         "${log}" | tail -1 | awk -F': ' '{print $2}')
        printf "| %s | %s | %s | %s |\n" "${alpha}" "${base:-NA}" "${novel:-NA}" "${hm:-NA}"
    done
} | tee -a "${SUMMARY}"

echo
echo "Summary appended to ${SUMMARY}"
