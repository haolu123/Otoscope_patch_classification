#!/usr/bin/env bash
#SBATCH --job-name=dino_semantics_smoke
#SBATCH --partition=defq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
ROOT=/isilon/datalake/cialab/scratch/cialab/Hao/work_record/Project4_ear/codes/otoscope_VFM_research
CONDA=/isilon/datalake/cialab/scratch/cialab/Hao/miniconda3/bin/conda
cd "$ROOT"
"$CONDA" run --no-capture-output -n OtoClassification python dino_semantic_visualization.py \
  --max-videos 1 \
  --output-dir visualizations/dinov2_semantics_smoke

