#!/usr/bin/env bash
#SBATCH --job-name=oto_lr_sweep
#SBATCH --partition=ciaq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

ROOT=/isilon/datalake/cialab/scratch/cialab/Hao/work_record/Project4_ear/codes/otoscope_VFM_research
CONDA=/isilon/datalake/cialab/scratch/cialab/Hao/miniconda3/bin/conda
MODEL=${MODEL:?Set MODEL to resnet50, vit_b_16, or dinov2_vitb14}
INIT=${INIT:?Set INIT to scratch, imagenet, or dinov2}

cd "$ROOT"
mkdir -p logs results/lr_sweeps
"$CONDA" run -n OtoClassification python lr_sweep.py \
  --model "$MODEL" \
  --initialization "$INIT" \
  --output-dir "results/lr_sweeps/${MODEL}_${INIT}"

