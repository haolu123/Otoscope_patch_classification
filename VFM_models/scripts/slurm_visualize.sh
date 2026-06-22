#!/usr/bin/env bash
#SBATCH --job-name=oto_visualize
#SBATCH --partition=defq
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

ROOT=/isilon/datalake/cialab/scratch/cialab/Hao/work_record/Project4_ear/codes/otoscope_VFM_research
CONDA=/isilon/datalake/cialab/scratch/cialab/Hao/miniconda3/bin/conda
cd "$ROOT"
mkdir -p logs visualizations

"$CONDA" run --no-capture-output -n OtoClassification python visualize_models.py \
  --checkpoints \
    results/final/resnet50_scratch/best.pt \
    results/final/resnet50_imagenet/best.pt \
    results/final/vit_b_16_scratch/best.pt \
    results/final/vit_b_16_imagenet/best.pt \
    results/final/dinov2_vitb14_dinov2/best.pt \
  --reference-index 4 \
  --videos-per-group 1 \
  --output-dir visualizations/pretrained_comparison
