#!/usr/bin/env bash
#SBATCH --job-name=patch_ablation
#SBATCH --partition=defq
#SBATCH --array=0-4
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
MODES=(cls_baseline patch_uniform patch_position patch_validity patch_main)
MODE=${MODES[$SLURM_ARRAY_TASK_ID]}
cd "$ROOT"
mkdir -p logs results/patch_ablation
echo "PATCH_ABLATION_START $(date --iso-8601=seconds) MODE=$MODE NODE=$SLURMD_NODENAME"
"$CONDA" run --no-capture-output -n OtoClassification python train_patch_model.py \
  --mode "$MODE" \
  --output-dir "results/patch_ablation/$MODE"
echo "PATCH_ABLATION_END $(date --iso-8601=seconds)"
