#!/usr/bin/env bash
# Tier-2 ON/OFF ablation on PASCAL split-0.
#
# Tier-2 is the boundary-band SAM refinement (see openvgfss/tier2_refine.py).
# It takes Tier-1's coarse per-class mask, computes a ±δ band around the
# contour, runs SAM with point + box prompts inside the band, and updates
# ONLY the band region. Interior pixels are locked, so Tier-2 cannot wipe
# out a well-localised Tier-1 prediction.
#
# The ablation isolates how much HM comes from boundary refinement vs from
# Tier-1 alone (Issues.md §1.3). Both rows use the same Tier-1 (SAM3-PCS),
# same dataset, same support sampling, same α; only `tier2_enabled` differs.
#
# Compute: ~26 h total at full val 1-run on split-0
#   - Tier-2 ON  (default):  ~13 h
#   - Tier-2 OFF:            ~10 h (no SAM refinement step per class)
#
# Usage:
#   bash scripts/run_tier2_ablation.sh [max_episodes] [n_runs]
#
# Defaults: max_episodes=200, n_runs=1 (variance probe).
# Per-row logs: logs/tier2_ablation/{on,off}.log
# Summary:      logs/tier2_ablation/SUMMARY.md

set -e
cd "$(dirname "$0")/.."

MAX_EP=${1:-200}
N_RUNS=${2:-1}

LOG_DIR="logs/tier2_ablation"
mkdir -p "${LOG_DIR}"

echo "==========================================================="
echo "Tier-2 ON/OFF ablation on PASCAL split-0"
echo "  max_episodes=${MAX_EP}  n_runs=${N_RUNS}"
echo "  logs   =${LOG_DIR}/"
echo "==========================================================="

# Row A: Tier-2 ON (default, our recipe).
log_on="${LOG_DIR}/on.log"
echo
echo "--- A: Tier-2 ON -> ${log_on} ---"
python scripts/test_strict_gfss.py \
    --config config/pascal_split0_1shot_sam3.yaml \
    --opts \
        DATA.image_size 1024 \
        OPENVGFSS.max_episodes "${MAX_EP}" \
        OPENVGFSS.n_runs_override "${N_RUNS}" \
        OPENVGFSS.gfss_method sam3_pcs \
        OPENVGFSS.tier2_enabled True \
    2>&1 | tee "${log_on}"

# Row B: Tier-2 OFF (Tier-1 only).
log_off="${LOG_DIR}/off.log"
echo
echo "--- B: Tier-2 OFF -> ${log_off} ---"
python scripts/test_strict_gfss.py \
    --config config/pascal_split0_1shot_sam3.yaml \
    --opts \
        DATA.image_size 1024 \
        OPENVGFSS.max_episodes "${MAX_EP}" \
        OPENVGFSS.n_runs_override "${N_RUNS}" \
        OPENVGFSS.gfss_method sam3_pcs \
        OPENVGFSS.tier2_enabled False \
    2>&1 | tee "${log_off}"

# Aggregate.
SUMMARY="${LOG_DIR}/SUMMARY.md"
{
    echo
    echo "# Tier-2 ON/OFF ablation (PASCAL split-0)"
    echo
    echo "max_episodes=${MAX_EP}  n_runs=${N_RUNS}  date=$(date -Iseconds)"
    echo
    echo "| Tier-2 | base mIoU | novel mIoU | harmonic |"
    echo "|:---|----------:|-----------:|---------:|"
    for row in "on:Tier-2 ON (boundary-band SAM)" "off:Tier-2 OFF (Tier-1 only)"; do
        slug="${row%%:*}"
        label="${row#*:}"
        log="${LOG_DIR}/${slug}.log"
        base=$(grep "Average base mIoU"  "${log}" | tail -1 | awk -F': ' '{print $2}')
        novel=$(grep "Average novel mIoU" "${log}" | tail -1 | awk -F': ' '{print $2}')
        hm=$(grep "Harmonic mean"         "${log}" | tail -1 | awk -F': ' '{print $2}')
        printf "| %s | %s | %s | %s |\n" "${label}" "${base:-NA}" "${novel:-NA}" "${hm:-NA}"
    done
} | tee -a "${SUMMARY}"

echo
echo "Summary appended to ${SUMMARY}"
