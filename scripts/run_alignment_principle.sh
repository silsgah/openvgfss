#!/usr/bin/env bash
# Alignment-principle probe: does the letterbox-vs-square-stretch failure
# mode transfer across foundation-segmenter backbones, or is it specific
# to SAM3-PCS?
#
# Tests four rows on PASCAL-5^i split-0 under matched conditions
# (same eval loader, same dataset, same support sampling, same Tier-2,
# same CLIP centroid alpha). Only two things vary across rows:
#   - Tier-1 backbone: SAM3-PCS vs SAM2-AutoMask + CLIP rerank.
#   - Predictor image source: loader-letterbox (the fix) vs disk-reload +
#     cv2.resize(I, (S, S)) (the buggy drop-in).
#
# A within-pipeline drop (letterbox >> square_stretch) for BOTH backbones
# is the evidence the alignment-principle paragraph (Direction 1 of
# PLAN.md tail) needs: the failure mode is a property of the class of
# pipelines, not a quirk of SAM3.
#
# Expected wall time at max_episodes=200, n_runs=1: ~8 h total
#   - SAM3-PCS letterbox:       ~2 h (cache-warm path, our headline recipe)
#   - SAM3-PCS square_stretch:  ~2 h (reproduces tab:alignment row 1)
#   - SAM2 letterbox:           ~2 h
#   - SAM2 square_stretch:      ~2 h
#
# Usage:
#   bash scripts/run_alignment_principle.sh [max_episodes] [n_runs]
#
# Defaults: max_episodes=200, n_runs=1 (variance probe). Promote to -1 1
# once the probe confirms the direction.
#
# Per-row logs: logs/alignment_principle/{sam3,sam2}_{letterbox,square}.log
# Summary:      logs/alignment_principle/SUMMARY.md

set -e
cd "$(dirname "$0")/.."

MAX_EP=${1:-200}
N_RUNS=${2:-1}

LOG_DIR="logs/alignment_principle"
mkdir -p "${LOG_DIR}"

echo "==========================================================="
echo "Alignment-principle probe on PASCAL split-0"
echo "  max_episodes=${MAX_EP}  n_runs=${N_RUNS}"
echo "  logs   =${LOG_DIR}/"
echo "==========================================================="

run_row () {
    local config=$1
    local align=$2
    local log=$3
    echo
    echo "--- ${log} (config=${config}, alignment_mode=${align}) ---"
    python scripts/test_strict_gfss.py \
        --config "${config}" \
        --opts \
            DATA.image_size 1024 \
            OPENVGFSS.max_episodes "${MAX_EP}" \
            OPENVGFSS.n_runs_override "${N_RUNS}" \
            OPENVGFSS.alignment_mode "${align}" \
        2>&1 | tee "${log}"
}

# Row A1: SAM3-PCS, letterbox (default, our recipe). Re-runs the headline
# number under the new probe flag so any framework change is also caught.
run_row config/pascal_split0_1shot_sam3.yaml         letterbox       "${LOG_DIR}/sam3_letterbox.log"

# Row A2: SAM3-PCS, square_stretch (the buggy drop-in).
run_row config/pascal_split0_1shot_sam3.yaml         square_stretch  "${LOG_DIR}/sam3_square.log"

# Row B1: SAM2-AutoMask + CLIP rerank, letterbox (uses the cache-fix from
# the SAM2-baseline config edit on 2026-05-16).
run_row config/pascal_split0_1shot_sam2_baseline.yaml letterbox      "${LOG_DIR}/sam2_letterbox.log"

# Row B2: SAM2-AutoMask + CLIP rerank, square_stretch.
run_row config/pascal_split0_1shot_sam2_baseline.yaml square_stretch "${LOG_DIR}/sam2_square.log"

# Aggregate.
SUMMARY="${LOG_DIR}/SUMMARY.md"
{
    echo
    echo "# Alignment-principle probe (PASCAL split-0)"
    echo
    echo "max_episodes=${MAX_EP}  n_runs=${N_RUNS}  date=$(date -Iseconds)"
    echo
    echo "| Tier-1 backbone | preprocessing | base | novel | HM |"
    echo "|:---|:---|----------:|-----------:|---------:|"
    for row in \
        "sam3_letterbox:SAM3-PCS:letterbox (fix)" \
        "sam3_square:SAM3-PCS:square_stretch (buggy)" \
        "sam2_letterbox:SAM2 + CLIP rerank:letterbox (fix)" \
        "sam2_square:SAM2 + CLIP rerank:square_stretch (buggy)"; do
        slug="${row%%:*}"
        rest="${row#*:}"
        backbone="${rest%%:*}"
        prep="${rest#*:}"
        log="${LOG_DIR}/${slug}.log"
        base=$(grep "Average base mIoU"  "${log}" | tail -1 | awk -F': ' '{print $2}')
        novel=$(grep "Average novel mIoU" "${log}" | tail -1 | awk -F': ' '{print $2}')
        hm=$(grep "Harmonic mean"         "${log}" | tail -1 | awk -F': ' '{print $2}')
        printf "| %s | %s | %s | %s | %s |\n" \
            "${backbone}" "${prep}" "${base:-NA}" "${novel:-NA}" "${hm:-NA}"
    done
    echo
    echo "Reading. A drop of >10 HM from letterbox to square_stretch in BOTH"
    echo "backbones is the alignment-principle evidence. A drop only on SAM3"
    echo "and not on SAM2 means the failure mode is SAM3-specific. A drop in"
    echo "neither means the principle does not transfer."
} | tee -a "${SUMMARY}"

echo
echo "Summary appended to ${SUMMARY}"
