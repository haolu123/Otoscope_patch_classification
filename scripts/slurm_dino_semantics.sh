#!/usr/bin/env bash
#SBATCH --job-name=dino_semantics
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
mkdir -p logs visualizations/dinov2_semantics
"$CONDA" run --no-capture-output -n OtoClassification python dino_semantic_visualization.py

