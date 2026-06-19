#!/usr/bin/env bash
#SBATCH --job-name=oto_pipeline_smoke
#SBATCH --partition=ciaq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
ROOT=/isilon/datalake/cialab/scratch/cialab/Hao/work_record/Project4_ear/codes/otoscope_VFM_research
CONDA=/isilon/datalake/cialab/scratch/cialab/Hao/miniconda3/bin/conda
cd "$ROOT"
"$CONDA" run -n OtoClassification python lr_sweep.py \
  --model resnet50 \
  --initialization scratch \
  --lrs 0.001 \
  --epochs 1 \
  --batch-size 256 \
  --frames-per-video 1 \
  --workers 8 \
  --output-dir results/pipeline_smoke

