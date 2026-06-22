#!/usr/bin/env bash
#SBATCH --job-name=unk_v2_dense
#SBATCH --partition=defq
#SBATCH --array=0-19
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

RELAXED_ALPHAS=(0.85 0.90 0.95 1.00)
RELAXED_WEIGHTS=(0.50 0.70 0.85 1.00 1.25)

TASK=$SLURM_ARRAY_TASK_ID
ALPHA_INDEX=$((TASK / ${#RELAXED_WEIGHTS[@]}))
WEIGHT_INDEX=$((TASK % ${#RELAXED_WEIGHTS[@]}))
PATCH_ALPHA=${RELAXED_ALPHAS[$ALPHA_INDEX]}
PATCH_WEIGHT=${RELAXED_WEIGHTS[$WEIGHT_INDEX]}
ALPHA_NAME=${PATCH_ALPHA/./p}
WEIGHT_NAME=${PATCH_WEIGHT/./p}
RUN_NAME="relaxed_only_alpha_${ALPHA_NAME}_weight_${WEIGHT_NAME}"
OUTPUT="results/patch_unknown_v2_dense/with_final_l8_t0p20_w0p20/${RUN_NAME}"

cd "$ROOT"
mkdir -p logs results/patch_unknown_v2_dense/with_final_l8_t0p20_w0p20
echo "PATCH_UNKNOWN_V2_DENSE_START $(date --iso-8601=seconds) MODE=relaxed_only ALPHA=$PATCH_ALPHA PATCH_WEIGHT=$PATCH_WEIGHT NODE=$SLURMD_NODENAME"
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
  --patch-relaxed-mode relaxed_only \
  --output-dir "$OUTPUT"
echo "PATCH_UNKNOWN_V2_DENSE_END $(date --iso-8601=seconds)"
