#!/usr/bin/env bash
#SBATCH --job-name=patch_fov_cov
#SBATCH --partition=defq
#SBATCH --array=0-14
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=56G
#SBATCH --time=36:00:00
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail

ROOT=/isilon/datalake/cialab/scratch/cialab/Hao/work_record/Project4_ear/codes/otoscope_VFM_research
CONDA=/isilon/datalake/cialab/scratch/cialab/Hao/miniconda3/bin/conda

TARGETS=(0.20 0.50 0.70)
WEIGHTS=(0.05 0.10 0.20 0.50 1.00)

TARGET_INDEX=$((SLURM_ARRAY_TASK_ID / ${#WEIGHTS[@]}))
WEIGHT_INDEX=$((SLURM_ARRAY_TASK_ID % ${#WEIGHTS[@]}))
TARGET_VALID_COVERAGE=${TARGETS[$TARGET_INDEX]}
FOV_COVERAGE_WEIGHT=${WEIGHTS[$WEIGHT_INDEX]}

VALIDITY_LAYERS=${VALIDITY_LAYERS:-8}
RUN_NAME=${RUN_NAME:-with_final_l8}
INCLUDE_FINAL=${INCLUDE_FINAL:-1}
if [[ "$INCLUDE_FINAL" != "0" && "$INCLUDE_FINAL" != "1" ]]; then
  echo "INCLUDE_FINAL must be 0 or 1" >&2
  exit 2
fi

FINAL_ARG=()
if [[ "$INCLUDE_FINAL" == "1" ]]; then
  FINAL_ARG=(--include-final-in-validity)
fi

TARGET_NAME=${TARGET_VALID_COVERAGE/./p}
WEIGHT_NAME=${FOV_COVERAGE_WEIGHT/./p}
OUTPUT="results/patch_fov_coverage/${RUN_NAME}/target_${TARGET_NAME}_weight_${WEIGHT_NAME}"

cd "$ROOT"
mkdir -p logs "results/patch_fov_coverage/${RUN_NAME}"
echo "PATCH_FOV_COVERAGE_START $(date --iso-8601=seconds) RUN=$RUN_NAME LAYERS=$VALIDITY_LAYERS TARGET=$TARGET_VALID_COVERAGE FOV_COVERAGE_WEIGHT=$FOV_COVERAGE_WEIGHT NODE=$SLURMD_NODENAME"
"$CONDA" run --no-capture-output -n OtoClassification python train_patch_model.py \
  --mode patch_validity \
  --cls-loss-weight 0 \
  --coverage-loss-weight 0 \
  --binary-loss-weight 0.05 \
  --smooth-loss-weight 0.01 \
  --position-loss-weight 0.001 \
  --validity-layers "$VALIDITY_LAYERS" \
  "${FINAL_ARG[@]}" \
  --fov-mask-variant black_bright \
  --fov-loss-weight 0.2 \
  --fov-coverage-loss-weight "$FOV_COVERAGE_WEIGHT" \
  --target-valid-coverage "$TARGET_VALID_COVERAGE" \
  --output-dir "$OUTPUT"
echo "PATCH_FOV_COVERAGE_END $(date --iso-8601=seconds)"
