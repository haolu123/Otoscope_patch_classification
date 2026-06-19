#!/usr/bin/env bash
#SBATCH --job-name=patch_fov
#SBATCH --partition=defq
#SBATCH --array=0-5
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=36:00:00
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail

ROOT=/isilon/datalake/cialab/scratch/cialab/Hao/work_record/Project4_ear/codes/otoscope_VFM_research
CONDA=/isilon/datalake/cialab/scratch/cialab/Hao/miniconda3/bin/conda
VARIANTS=(black_only black_only black_only black_bright black_bright black_bright)
WEIGHTS=(0.05 0.1 0.2 0.05 0.1 0.2)
VARIANT=${VARIANTS[$SLURM_ARRAY_TASK_ID]}
WEIGHT=${WEIGHTS[$SLURM_ARRAY_TASK_ID]}
OUTPUT="results/patch_fov_prior/${VARIANT}_${WEIGHT}"

cd "$ROOT"
mkdir -p logs results/patch_fov_prior
echo "PATCH_FOV_START $(date --iso-8601=seconds) VARIANT=$VARIANT WEIGHT=$WEIGHT NODE=$SLURMD_NODENAME"
"$CONDA" run --no-capture-output -n OtoClassification python train_patch_model.py \
  --mode patch_validity \
  --cls-loss-weight 0 \
  --coverage-loss-weight 0.1 \
  --fov-mask-variant "$VARIANT" \
  --fov-loss-weight "$WEIGHT" \
  --output-dir "$OUTPUT"
echo "PATCH_FOV_END $(date --iso-8601=seconds)"
