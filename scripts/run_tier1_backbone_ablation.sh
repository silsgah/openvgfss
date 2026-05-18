#!/usr/bin/env bash
# Tier-1 backbone ablation: SAM2-AutoMask + CLIP rerank vs SAM3-PCS.
#
# Runs both Tier-1 backbones on PASCAL split-0 under matched conditions
# (same Tier-2, same CLIP centroid α, same dataset, same support sampling).
# Reports the two rows that go into Table 3 (Issues.md §1.2).
#
# Compute: ~26 h total at full val 1-run on split-0
#   - SAM3-PCS row:           ~13 h
#   - SAM2 AutoMask + CLIP:   ~13 h (probably faster — fewer proposals than
#                                    SAM3 PCS does internally — but expect
#                                    same ballpark)
#
# Usage:
#   bash scripts/run_tier1_backbone_ablation.sh [max_episodes] [n_runs]
#
# Defaults: max_episodes=200, n_runs=1 (variance-probe-sized — promote to
# -1 1 for the final table row once results stabilize).
#
# Per-row logs: logs/tier1_backbone/{sam3_pcs,sam2_baseline}.log
# Summary:      logs/tier1_backbone/SUMMARY.md

set -e
cd "$(dirname "$0")/.."

MAX_EP=${1:-200}
N_RUNS=${2:-1}

LOG_DIR="logs/tier1_backbone"
mkdir -p "${LOG_DIR}"

echo "==========================================================="
echo "Tier-1 backbone ablation on PASCAL split-0"
echo "  max_episodes=${MAX_EP}  n_runs=${N_RUNS}"
echo "  logs   =${LOG_DIR}/"
echo "==========================================================="

# Row A: SAM3-PCS (our recipe).
log_a="${LOG_DIR}/sam3_pcs.log"
echo
echo "--- A: SAM3-PCS -> ${log_a} ---"
python scripts/test_strict_gfss.py \
    --config config/pascal_split0_1shot_sam3.yaml \
    --opts \
        DATA.image_size 1024 \
        OPENVGFSS.max_episodes "${MAX_EP}" \
        OPENVGFSS.n_runs_override "${N_RUNS}" \
        OPENVGFSS.gfss_method sam3_pcs \
    2>&1 | tee "${log_a}"

# Row B: SAM2 AutoMask + CLIP rerank (the canonical SAM+CLIP recipe).
log_b="${LOG_DIR}/sam2_baseline.log"
echo
echo "--- B: SAM2 AutoMask + CLIP rerank -> ${log_b} ---"
python scripts/test_strict_gfss.py \
    --config config/pascal_split0_1shot_sam2_baseline.yaml \
    --opts \
        DATA.image_size 1024 \
        OPENVGFSS.max_episodes "${MAX_EP}" \
        OPENVGFSS.n_runs_override "${N_RUNS}" \
        OPENVGFSS.gfss_method sam3_pcs \
    2>&1 | tee "${log_b}"

# Aggregate.
SUMMARY="${LOG_DIR}/SUMMARY.md"
{
    echo
    echo "# Tier-1 backbone ablation (PASCAL split-0)"
    echo
    echo "max_episodes=${MAX_EP}  n_runs=${N_RUNS}  date=$(date -Iseconds)"
    echo
    echo "| Tier-1 backbone | base mIoU | novel mIoU | harmonic |"
    echo "|:---|----------:|-----------:|---------:|"
    for row in "sam3_pcs:SAM3-PCS" "sam2_baseline:SAM2 AutoMask + CLIP rerank"; do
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
