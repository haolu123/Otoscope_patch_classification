#!/usr/bin/env bash
#SBATCH --job-name=unk_v3_refine_f01
#SBATCH --partition=defq
#SBATCH --array=0-24
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=56G
#SBATCH --time=36:00:00
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail

ROOT=/isilon/datalake/cialab/scratch/cialab/Hao/work_record/Project4_ear/codes/otoscope_VFM_research/VFM_models
CONDA=/isilon/datalake/cialab/scratch/cialab/Hao/miniconda3/bin/conda
TASK_ID=${SLURM_ARRAY_TASK_ID}
FOLD_NAME=fold_01
DATA_ROOT="datasets/10fold_seed42/${FOLD_NAME}"
RESULT_ROOT="results/patch_unknown_v3_budget_fold01_refine_l0p80_new_preprocess/with_final_l8_t0p20_w0p20"

RANGES=(
  "0.75 0.90 l0p75_u0p90"
  "0.78 0.90 l0p78_u0p90"
  "0.80 0.90 l0p80_u0p90"
  "0.82 0.90 l0p82_u0p90"
  "0.80 0.88 l0p80_u0p88"
)
WEIGHTS=(
  "0.5 bw0p5"
  "0.75 bw0p75"
  "1.0 bw1p0"
  "1.25 bw1p25"
  "1.5 bw1p5"
)

RANGE_INDEX=$((TASK_ID / ${#WEIGHTS[@]}))
WEIGHT_INDEX=$((TASK_ID % ${#WEIGHTS[@]}))
read -r LOWER UPPER RANGE_TAG <<< "${RANGES[$RANGE_INDEX]}"
read -r BUDGET_WEIGHT WEIGHT_TAG <<< "${WEIGHTS[$WEIGHT_INDEX]}"
RUN_NAME="${FOLD_NAME}_${RANGE_TAG}_${WEIGHT_TAG}_a0p85_w0p85"
OUTPUT="${RESULT_ROOT}/${RUN_NAME}"

cd "$ROOT"
mkdir -p logs "$RESULT_ROOT"

echo "UNKNOWN_V3_BUDGET_REFINE_FOLD01_START $(date --iso-8601=seconds) TASK=${TASK_ID} RANGE=${LOWER}-${UPPER} BUDGET_WEIGHT=${BUDGET_WEIGHT} NODE=${SLURMD_NODENAME}"
"$CONDA" run --no-capture-output -n OtoClassification python train_patch_model.py \
  --mode patch_validity \
  --train-json "${DATA_ROOT}/train_dataset_7_class.json" \
  --test-json "${DATA_ROOT}/test_dataset_7_class.json" \
  --split-json "${DATA_ROOT}/splits/train_validation_seed42.json" \
  --cls-loss-weight 0 \
  --coverage-loss-weight 0 \
  --binary-loss-weight 0.05 \
  --smooth-loss-weight 0.01 \
  --position-loss-weight 0.001 \
  --validity-layers 8 \
  --include-final-in-validity \
  --fov-mask-variant black_bright \
  --fov-loss-weight 0.2 \
  --fov-coverage-loss-weight 0.2 \
  --target-valid-coverage 0.2 \
  --use-unknown-class \
  --patch-relaxed-loss-weight 0.85 \
  --patch-relaxed-alpha 0.85 \
  --patch-relaxed-importance-mode validity \
  --patch-relaxed-mode relaxed_only \
  --unknown-budget-loss-weight "${BUDGET_WEIGHT}" \
  --unknown-budget-lower "${LOWER}" \
  --unknown-budget-upper "${UPPER}" \
  --output-dir "$OUTPUT" \
  --evaluate-test

echo "UNKNOWN_V3_BUDGET_REFINE_FOLD01_END $(date --iso-8601=seconds) TASK=${TASK_ID} RUN=${RUN_NAME}"
