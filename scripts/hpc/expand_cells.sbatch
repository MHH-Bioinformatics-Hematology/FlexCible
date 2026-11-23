#!/usr/bin/env bash
#SBATCH --job-name=flex_expand
#SBATCH --partition=leinecpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00
#SBATCH --output=/project/ag-heidel/wolffjoa/flexcible_hpc/logs/expand_%A_%a.out
# One array task per cell of the manifest: download, convert, balance, O/E, bigWigs.
#   LABELS=$(python scripts/expand_cells.py --cells configs/expand/cells_encode_v1.csv --list | cut -d' ' -f1)
#   sbatch --array=0-$((N-1)) scripts/hpc/expand_cells.sbatch configs/expand/cells_encode_v1.csv configs/expand/bigwigs_encode_v1.csv
set -euo pipefail
CELLS="${1:?cells csv}"
BWS="${2:?bigwigs csv}"
ROOT=/project/ag-heidel/wolffjoa/flexcible_hpc
export FLEXCIBLE_HM="${FLEXCIBLE_HM:-$ROOT/data/hic-multiome}"
export FLEXCIBLE_BIN="${FLEXCIBLE_BIN:-$ROOT/env_flex/bin}"
export FLEXCIBLE_CODE="${FLEXCIBLE_CODE:-$ROOT/code_flex}"
export FLEXCIBLE_STAGE="${FLEXCIBLE_STAGE:-$ROOT/data/expand_stage/$SLURM_JOB_ID}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
cd "$FLEXCIBLE_CODE"
mapfile -t LABELS < <("$FLEXCIBLE_BIN/python" scripts/expand_cells.py --cells "$CELLS" --list | cut -d' ' -f1)
LABEL="${LABELS[${SLURM_ARRAY_TASK_ID:-0}]}"
echo "task ${SLURM_ARRAY_TASK_ID:-0}: $LABEL on $(hostname), stage $FLEXCIBLE_STAGE"
"$FLEXCIBLE_BIN/python" scripts/expand_cells.py --cells "$CELLS" --bigwigs "$BWS" --only "$LABEL" --streams "${STREAMS:-8}"
rm -rf "$FLEXCIBLE_STAGE"
