#!/usr/bin/env bash
#SBATCH --job-name=dino_freeze
#SBATCH --partition=defq
#SBATCH --array=0-12
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail

ROOT=/isilon/datalake/cialab/scratch/cialab/Hao/work_record/Project4_ear/codes/otoscope_VFM_research
CONDA=/isilon/datalake/cialab/scratch/cialab/Hao/miniconda3/bin/conda
FROZEN_BLOCKS=${SLURM_ARRAY_TASK_ID}

cd "$ROOT"
mkdir -p logs results/dinov2_freeze_scan
echo "FREEZE_SCAN_START $(date --iso-8601=seconds)"
echo "FROZEN_BLOCKS=$FROZEN_BLOCKS NODE=$SLURMD_NODENAME"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

"$CONDA" run --no-capture-output -n OtoClassification python train.py \
  --model dinov2_vitb14 \
  --initialization dinov2 \
  --lr 0.00001 \
  --epochs 100 \
  --batch-size 64 \
  --frames-per-video 32 \
  --workers 8 \
  --freeze-backbone-epochs 2 \
  --patience 20 \
  --minimum-epochs 30 \
  --warmup-epochs 5 \
  --minimum-lr-ratio 0.01 \
  --frozen-backbone-blocks "$FROZEN_BLOCKS" \
  --skip-test \
  --output-dir "results/dinov2_freeze_scan/freeze_${FROZEN_BLOCKS}"
echo "FREEZE_SCAN_END $(date --iso-8601=seconds)"

