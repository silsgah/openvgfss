#!/usr/bin/env bash
# Prompt-format ablation on PASCAL split-0.
#
# SAM3 PCS takes a text prompt per class. Two formats are common:
#   - Bare:       "cat", "aeroplane"            (current default in our pipeline)
#   - Templated:  "a photo of a cat", "a photo of a aeroplane"
#                                               (CLIP-style template, widely used)
#
# A 10-image probe earlier showed that "a photo of a {cls}" sometimes returns
# zero masks where bare "{cls}" works (sam_backend.py:189-191). Issues.md §4.3
# requires this run on the FULL split-0 val set so the finding is a proper
# ablation row, not a footnote. The practical implication for downstream SAM3
# users is non-trivial: prompt formatting matters and must be validated.
#
# Compute: ~26 h total at full val 1-run on split-0
#   - Bare prompt (default):   ~13 h
#   - Templated prompt:        ~13 h
#
# Usage:
#   bash scripts/run_prompt_format_ablation.sh [max_episodes] [n_runs]
#
# Defaults: max_episodes=200, n_runs=1 (variance probe).
# Per-row logs: logs/prompt_format/{bare,template}.log
# Summary:      logs/prompt_format/SUMMARY.md

set -e
cd "$(dirname "$0")/.."

MAX_EP=${1:-200}
N_RUNS=${2:-1}

LOG_DIR="logs/prompt_format"
mkdir -p "${LOG_DIR}"

echo "==========================================================="
echo "Prompt-format ablation on PASCAL split-0"
echo "  max_episodes=${MAX_EP}  n_runs=${N_RUNS}"
echo "  logs   =${LOG_DIR}/"
echo "==========================================================="

# Row A: Bare class name (default, current paper recipe).
log_bare="${LOG_DIR}/bare.log"
echo
echo "--- A: Bare '{cls}' -> ${log_bare} ---"
python scripts/test_strict_gfss.py \
    --config config/pascal_split0_1shot_sam3.yaml \
    --opts \
        DATA.image_size 1024 \
        OPENVGFSS.max_episodes "${MAX_EP}" \
        OPENVGFSS.n_runs_override "${N_RUNS}" \
        OPENVGFSS.gfss_method sam3_pcs \
        OPENVGFSS.sam3_use_template_prompt False \
    2>&1 | tee "${log_bare}"

# Row B: Templated "a photo of a {cls}".
log_tpl="${LOG_DIR}/template.log"
echo
echo "--- B: 'a photo of a {cls}' -> ${log_tpl} ---"
python scripts/test_strict_gfss.py \
    --config config/pascal_split0_1shot_sam3.yaml \
    --opts \
        DATA.image_size 1024 \
        OPENVGFSS.max_episodes "${MAX_EP}" \
        OPENVGFSS.n_runs_override "${N_RUNS}" \
        OPENVGFSS.gfss_method sam3_pcs \
        OPENVGFSS.sam3_use_template_prompt True \
        OPENVGFSS.prompt_template "a photo of a {}" \
    2>&1 | tee "${log_tpl}"

# Aggregate.
SUMMARY="${LOG_DIR}/SUMMARY.md"
{
    echo
    echo "# Prompt-format ablation (PASCAL split-0)"
    echo
    echo "max_episodes=${MAX_EP}  n_runs=${N_RUNS}  date=$(date -Iseconds)"
    echo
    echo "| Prompt | base mIoU | novel mIoU | harmonic |"
    echo "|:---|----------:|-----------:|---------:|"
    for row in "bare:Bare \`{cls}\`" "template:\`a photo of a {cls}\`"; do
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
