#!/usr/bin/env bash
#SBATCH --job-name=patch_stage2
#SBATCH --partition=defq
#SBATCH --array=0-3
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
: "${STAGE:?Export STAGE as binary, smooth, position, or patch}"

case "$STAGE" in
  binary) VALUES=(0.001 0.01 0.05 0.1) ;;
  smooth) VALUES=(0.001 0.01 0.05) ;;
  position) VALUES=(0.001 0.01 0.05) ;;
  patch) VALUES=(0.01 0.05 0.1) ;;
  *) echo "Unknown STAGE=$STAGE"; exit 2 ;;
esac

if (( SLURM_ARRAY_TASK_ID >= ${#VALUES[@]} )); then
  echo "No candidate for array task $SLURM_ARRAY_TASK_ID in stage $STAGE"
  exit 0
fi

VALUE=${VALUES[$SLURM_ARRAY_TASK_ID]}
BINARY_WEIGHT=${BINARY_WEIGHT:-0}
SMOOTH_WEIGHT=${SMOOTH_WEIGHT:-0}
POSITION_WEIGHT=${POSITION_WEIGHT:-0}
PATCH_WEIGHT=${PATCH_WEIGHT:-0}
case "$STAGE" in
  binary) BINARY_WEIGHT=$VALUE ;;
  smooth) SMOOTH_WEIGHT=$VALUE ;;
  position) POSITION_WEIGHT=$VALUE ;;
  patch) PATCH_WEIGHT=$VALUE ;;
esac

cd "$ROOT"
mkdir -p logs results/patch_stage2
OUTPUT="results/patch_stage2/${STAGE}/b${BINARY_WEIGHT}_s${SMOOTH_WEIGHT}_p${POSITION_WEIGHT}_patch${PATCH_WEIGHT}"
echo "PATCH_STAGE2_START $(date --iso-8601=seconds) STAGE=$STAGE VALUE=$VALUE NODE=$SLURMD_NODENAME"
"$CONDA" run --no-capture-output -n OtoClassification python train_patch_model.py \
  --mode patch_validity \
  --cls-loss-weight 0 \
  --binary-loss-weight "$BINARY_WEIGHT" \
  --smooth-loss-weight "$SMOOTH_WEIGHT" \
  --position-loss-weight "$POSITION_WEIGHT" \
  --patch-loss-weight "$PATCH_WEIGHT" \
  --output-dir "$OUTPUT"
echo "PATCH_STAGE2_END $(date --iso-8601=seconds)"
