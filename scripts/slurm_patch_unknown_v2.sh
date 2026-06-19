#!/usr/bin/env bash
#SBATCH --job-name=patch_unk_v2
#SBATCH --partition=defq
#SBATCH --array=0-21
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

RELAXED_ALPHAS=(0.50 0.75 1.00)
RELAXED_WEIGHTS=(0.05 0.10 0.20 0.50 1.00)
HINT_WEIGHTS=(0.005 0.01 0.10 0.20 0.50 1.00)

TASK=$SLURM_ARRAY_TASK_ID
PATCH_MODE=relaxed_only
PATCH_ALPHA=0.50
PATCH_WEIGHT=0.00
RUN_NAME=baseline

if (( TASK < 15 )); then
  ALPHA_INDEX=$((TASK / ${#RELAXED_WEIGHTS[@]}))
  WEIGHT_INDEX=$((TASK % ${#RELAXED_WEIGHTS[@]}))
  PATCH_MODE=relaxed_only
  PATCH_ALPHA=${RELAXED_ALPHAS[$ALPHA_INDEX]}
  PATCH_WEIGHT=${RELAXED_WEIGHTS[$WEIGHT_INDEX]}
  ALPHA_NAME=${PATCH_ALPHA/./p}
  WEIGHT_NAME=${PATCH_WEIGHT/./p}
  RUN_NAME="relaxed_only_alpha_${ALPHA_NAME}_weight_${WEIGHT_NAME}"
elif (( TASK < 21 )); then
  INDEX=$((TASK - 15))
  PATCH_MODE=unknown_hint
  PATCH_ALPHA=1.00
  PATCH_WEIGHT=${HINT_WEIGHTS[$INDEX]}
  WEIGHT_NAME=${PATCH_WEIGHT/./p}
  RUN_NAME="unknown_hint_weight_${WEIGHT_NAME}"
else
  PATCH_MODE=relaxed_only
  PATCH_ALPHA=0.50
  PATCH_WEIGHT=0.00
  RUN_NAME="baseline_weight_0"
fi

OUTPUT="results/patch_unknown_v2/with_final_l8_t0p20_w0p20/${RUN_NAME}"

cd "$ROOT"
mkdir -p logs results/patch_unknown_v2/with_final_l8_t0p20_w0p20
echo "PATCH_UNKNOWN_V2_START $(date --iso-8601=seconds) MODE=$PATCH_MODE ALPHA=$PATCH_ALPHA PATCH_WEIGHT=$PATCH_WEIGHT NODE=$SLURMD_NODENAME"
"$CONDA" run --no-capture-output -n OtoClassification python train_patch_model.py \
  --mode patch_validity \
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
  --patch-relaxed-loss-weight "$PATCH_WEIGHT" \
  --patch-relaxed-alpha "$PATCH_ALPHA" \
  --patch-relaxed-importance-mode validity \
  --patch-relaxed-mode "$PATCH_MODE" \
  --output-dir "$OUTPUT"
echo "PATCH_UNKNOWN_V2_END $(date --iso-8601=seconds)"
