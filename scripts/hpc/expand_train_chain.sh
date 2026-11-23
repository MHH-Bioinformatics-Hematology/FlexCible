#!/usr/bin/env bash
# Submit the training chain of an expanded-cell run prepared by scripts/expand_train_setup.py:
#   consensus (CPU) -> precompute (CPU) -> stage (CPU) -> train (GPU, requeued with --resume
#   until it finishes) -> views (CPU)
# Every step is idempotent (existing outputs are skipped), so a rerun of this script after a
# failure continues where the chain stopped.
#
#   bash scripts/hpc/expand_train_chain.sh /project/ag-heidel/wolffjoa/flexcible_hpc/data/hic-multiome/runs/expand/allmax_v1 [TRAIN_ROUNDS]
#   GPU_GRES=gpu:b6000:2 GPU_PARTITION=leinegpu bash scripts/hpc/expand_train_chain.sh <run>
set -euo pipefail
RUN="${1:?run folder}"
ROUNDS="${2:-3}"
ROOT=/project/ag-heidel/wolffjoa/flexcible_hpc
LOGS=$ROOT/logs
NAME=$(basename "$RUN")
GPU_GRES="${GPU_GRES:-gpu:b6000:2}"
GPU_PARTITION="${GPU_PARTITION:-leinegpu}"
CPU_PARTITION="${CPU_PARTITION:-leinecpu}"
export FLEXCIBLE_BIN="${FLEXCIBLE_BIN:-$ROOT/env_flex/bin}"
export FLEXCIBLE_CODE="${FLEXCIBLE_CODE:-$ROOT/code_flex}"
COMMON=(--export=ALL --output="$LOGS/${NAME}_%x_%j.out")

cons=$(sbatch --parsable "${COMMON[@]}" --job-name=cons --partition="$CPU_PARTITION" --cpus-per-task=8 --mem=120G --time=1-00:00:00 \
       --wrap="bash $RUN/consensus.sh")
echo "consensus:  $cons"
pre=$(sbatch --parsable "${COMMON[@]}" --dependency=afterok:"$cons" --job-name=precompute --partition="$CPU_PARTITION" \
      --cpus-per-task=48 --mem=480G --time=2-00:00:00 --wrap="WORKERS=12 bash $RUN/precompute.sh")
echo "precompute: $pre (after $cons)"
stage=$(sbatch --parsable "${COMMON[@]}" --dependency=afterok:"$pre" --job-name=stage --partition="$CPU_PARTITION" \
        --cpus-per-task=16 --mem=240G --time=1-00:00:00 --wrap="bash $RUN/stage.sh")
echo "stage:      $stage (after $pre)"
dep="afterok:$stage"
for i in $(seq 1 "$ROUNDS"); do
    tr=$(sbatch --parsable "${COMMON[@]}" --dependency="$dep" --job-name="train$i" --partition="$GPU_PARTITION" \
         --gres="$GPU_GRES" --cpus-per-task=32 --mem=300G --time=2-00:00:00 \
         --wrap="OMP_NUM_THREADS=12 bash $RUN/train.sh")
    echo "train $i:    $tr ($dep)"
    dep="afterany:$tr"
done
views=$(sbatch --parsable "${COMMON[@]}" --dependency="$dep" --job-name=views --partition="$CPU_PARTITION" \
        --cpus-per-task=2 --mem=16G --time=01:00:00 --wrap="bash $RUN/views.sh")
echo "views:      $views ($dep)"
