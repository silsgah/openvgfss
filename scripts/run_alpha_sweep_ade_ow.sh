#!/usr/bin/env bash
# Alpha-sweep on ADE-OW for the support-centroid Tier-1 rerank.
#
# Runs five alpha values sequentially (a single GPU session), then writes
# a SUMMARY.md with per-class IoU and the alpha span. Logs land at
# logs/alpha_sweep_ade_ow/alpha_{a}.json plus a sweep.log.
#
# Compute: ~13 h with --max-queries=-1 (full ~853-image query pool) at
# SAM3 throughput on one L4. Use MAX_QUERIES=100 for a same-day probe.
#
# Usage (from openvgfss/ root):
#   bash scripts/run_alpha_sweep_ade_ow.sh                      # full sweep
#   MAX_QUERIES=100 bash scripts/run_alpha_sweep_ade_ow.sh      # probe
#   SHOT=1 bash scripts/run_alpha_sweep_ade_ow.sh               # 1-shot
set -euo pipefail

cd "$(dirname "$0")/.."

OUTDIR=${OUTDIR:-logs/alpha_sweep_ade_ow}
SHOT=${SHOT:-5}
MAX_QUERIES=${MAX_QUERIES:--1}
ALPHAS=${ALPHAS:-"0.0 0.3 0.5 0.7 1.0"}
SEED=${SEED:-0}

mkdir -p "$OUTDIR"
LOG="$OUTDIR/sweep.log"
: > "$LOG"

echo "==> ADE-OW alpha-sweep"   | tee -a "$LOG"
echo "    outdir=$OUTDIR"        | tee -a "$LOG"
echo "    shot=$SHOT"            | tee -a "$LOG"
echo "    alphas=$ALPHAS"        | tee -a "$LOG"
echo "    max_queries=$MAX_QUERIES (seed=$SEED)"  | tee -a "$LOG"
echo                              | tee -a "$LOG"

for A in $ALPHAS; do
    echo "==> alpha=$A   $(date -Iseconds)" | tee -a "$LOG"
    python scripts/eval_ade_ow_alpha_sweep.py \
        --alpha "$A" \
        --shot "$SHOT" \
        --max-queries "$MAX_QUERIES" \
        --seed "$SEED" \
        --outdir "$OUTDIR" 2>&1 | tee -a "$LOG"
    echo "==> alpha=$A done $(date -Iseconds)"   | tee -a "$LOG"
    echo                                          | tee -a "$LOG"
done

# Aggregate SUMMARY.md from the per-alpha JSONs.
python - <<PY | tee "$OUTDIR/SUMMARY.md"
import json
from pathlib import Path

outdir = Path("$OUTDIR")
rows = []
for j in sorted(outdir.glob("alpha_*.json")):
    rec = json.loads(j.read_text())
    rows.append(rec)

print("# ADE-OW alpha-sweep")
print()
print(f"- shot:           {rows[0]['shot']}")
print(f"- queries:        {rows[0]['n_queries']}")
print(f"- support slots:  {rows[0]['n_support_total']}")
print(f"- tier2_enabled:  {rows[0]['tier2_enabled']}")
print(f"- sam3 floor:     {rows[0]['sam3_score_floor']}")
print(f"- skipped:        {rows[0]['skipped_no_centroid']}")
print()
print("## Sweep")
print()
print("| alpha | mean IoU (%) |")
print("|---|---|")
for r in rows:
    print(f"| {r['alpha']:.2f} | {r['mean_iou']*100:.2f} |")
print()
ious = [r["mean_iou"] for r in rows]
print(f"**span:** {(max(ious) - min(ious))*100:.2f} pp")
print()
print("## Per-class IoU (%)")
print()
header = "| class | " + " | ".join(f"a={r['alpha']:.2f}" for r in rows) + " | best |"
print(header)
print("|" + "---|" * (len(rows) + 2))
n = len(rows[0]["per_class"])
for i in range(n):
    name = rows[0]["per_class"][i]["class_name"]
    cells = []
    vals = []
    for r in rows:
        v = r["per_class"][i]["iou"]
        if v is None:
            cells.append("---")
        else:
            cells.append(f"{v*100:.1f}")
            vals.append(v)
    best = (max(vals)*100) if vals else None
    best_s = f"{best:.1f}" if best is not None else "---"
    print(f"| {name} | " + " | ".join(cells) + f" | {best_s} |")
PY

echo
echo "==> wrote $OUTDIR/SUMMARY.md"
