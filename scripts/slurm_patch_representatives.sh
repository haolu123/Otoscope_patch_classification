#!/usr/bin/env bash
#SBATCH --job-name=patch_repr
#SBATCH --partition=defq
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

ROOT=/isilon/datalake/cialab/scratch/cialab/Hao/work_record/Project4_ear/codes/otoscope_VFM_research
CONDA=/isilon/datalake/cialab/scratch/cialab/Hao/miniconda3/bin/conda

cd "$ROOT"
mkdir -p logs analysis
echo "PATCH_REPRESENTATIVES_START $(date --iso-8601=seconds) NODE=$SLURMD_NODENAME"
"$CONDA" run --no-capture-output -n OtoClassification python analyze_patch_representatives.py \
  --output-dir analysis/selected_video_patch_reports
echo "PATCH_REPRESENTATIVES_END $(date --iso-8601=seconds)"
