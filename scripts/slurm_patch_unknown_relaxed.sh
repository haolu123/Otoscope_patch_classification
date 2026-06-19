#!/usr/bin/env bash
#SBATCH --job-name=patch_unknown
#SBATCH --partition=defq
#SBATCH --array=0-13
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

IMPORTANCE_MODES=(
  effective_weight effective_weight effective_weight effective_weight effective_weight effective_weight
  validity validity validity validity validity validity
  none none
)
ALPHAS=(
  0.20 0.20 0.20 0.50 0.50 0.50
  0.20 0.20 0.20 0.50 0.50 0.50
  0.20 0.50
)
WEIGHTS=(
  0.05 0.10 0.20 0.05 0.10 0.20
  0.05 0.10 0.20 0.05 0.10 0.20
  0.00 0.00
)

IMPORTANCE_MODE=${IMPORTANCE_MODES[$SLURM_ARRAY_TASK_ID]}
PATCH_ALPHA=${ALPHAS[$SLURM_ARRAY_TASK_ID]}
PATCH_WEIGHT=${WEIGHTS[$SLURM_ARRAY_TASK_ID]}

OUTPUT_MODE=$IMPORTANCE_MODE
if [[ "$PATCH_WEIGHT" == "0.00" ]]; then
  OUTPUT_MODE=none
  IMPORTANCE_MODE=effective_weight
fi

ALPHA_NAME=${PATCH_ALPHA/./p}
WEIGHT_NAME=${PATCH_WEIGHT/./p}
OUTPUT="results/patch_unknown_relaxed/with_final_l8_t0p20_w0p20/${OUTPUT_MODE}_alpha_${ALPHA_NAME}_weight_${WEIGHT_NAME}"

cd "$ROOT"
mkdir -p logs results/patch_unknown_relaxed/with_final_l8_t0p20_w0p20
echo "PATCH_UNKNOWN_RELAXED_START $(date --iso-8601=seconds) MODE=$OUTPUT_MODE IMPORTANCE=$IMPORTANCE_MODE ALPHA=$PATCH_ALPHA PATCH_WEIGHT=$PATCH_WEIGHT NODE=$SLURMD_NODENAME"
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
  --patch-relaxed-importance-mode "$IMPORTANCE_MODE" \
  --output-dir "$OUTPUT"
echo "PATCH_UNKNOWN_RELAXED_END $(date --iso-8601=seconds)"
