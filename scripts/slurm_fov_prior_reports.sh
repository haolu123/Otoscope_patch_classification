#!/usr/bin/env bash
#SBATCH --job-name=fov_reports
#SBATCH --partition=defq
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=56G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

ROOT=/isilon/datalake/cialab/scratch/cialab/Hao/work_record/Project4_ear/codes/otoscope_VFM_research
CONDA=/isilon/datalake/cialab/scratch/cialab/Hao/miniconda3/bin/conda

cd "$ROOT"
mkdir -p logs analysis
echo "FOV_PRIOR_REPORTS_START $(date --iso-8601=seconds) NODE=$SLURMD_NODENAME"
"$CONDA" run --no-capture-output -n OtoClassification python analyze_fov_prior_representatives.py \
  --output-dir analysis/fov_prior_reports
"$CONDA" run --no-capture-output -n OtoClassification python make_fov_prior_comparison_boards.py \
  --report-root analysis/fov_prior_reports \
  --output-dir analysis/fov_prior_reports/comparison_boards
echo "FOV_PRIOR_REPORTS_END $(date --iso-8601=seconds)"
