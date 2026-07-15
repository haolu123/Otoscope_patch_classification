#!/usr/bin/env bash
#SBATCH --job-name=unk_v3_top3_10f
#SBATCH --partition=defq
#SBATCH --array=0-29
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
FOLD_INDEX=$((TASK_ID % 10))
MODEL_INDEX=$((TASK_ID / 10))
FOLD_NAME=$(printf "fold_%02d" "$FOLD_INDEX")
DATA_ROOT="datasets/10fold_seed42/${FOLD_NAME}"
RESULT_ROOT="results/patch_unknown_v3_budget_top3_outer10fold_new_preprocess/with_final_l8_t0p20_w0p20"

CONFIGS=(
  "l0p80_u0p88_bw1p25 0.80 0.88 1.25"
  "l0p80_u0p88_bw0p75 0.80 0.88 0.75"
  "l0p80_u0p90_bw0p5 0.80 0.90 0.5"
)
read -r MODEL_TAG LOWER UPPER BUDGET_WEIGHT <<< "${CONFIGS[$MODEL_INDEX]}"
RUN_NAME="${MODEL_TAG}_a0p85_w0p85/${FOLD_NAME}"
OUTPUT="${RESULT_ROOT}/${RUN_NAME}"

cd "$ROOT"
mkdir -p logs "$(dirname "$OUTPUT")"

echo "UNKNOWN_V3_TOP3_OUTER10FOLD_START $(date --iso-8601=seconds) TASK=${TASK_ID} MODEL=${MODEL_TAG} FOLD=${FOLD_NAME} RANGE=${LOWER}-${UPPER} BUDGET_WEIGHT=${BUDGET_WEIGHT} NODE=${SLURMD_NODENAME}"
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

echo "UNKNOWN_V3_TOP3_OUTER10FOLD_END $(date --iso-8601=seconds) TASK=${TASK_ID} MODEL=${MODEL_TAG} FOLD=${FOLD_NAME}"
