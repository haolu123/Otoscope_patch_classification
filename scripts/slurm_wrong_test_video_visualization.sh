#!/usr/bin/env bash
#SBATCH --job-name=wrong_vid_viz
#SBATCH --partition=defq
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail

ROOT=/isilon/datalake/cialab/scratch/cialab/Hao/work_record/Project4_ear/codes/otoscope_VFM_research
CONDA=/isilon/datalake/cialab/scratch/cialab/Hao/miniconda3/bin/conda

cd "$ROOT"
mkdir -p logs analysis/test_wrong_videos_unknown_v2_dense_a0p85_w0p85
echo "WRONG_TEST_VIDEO_VIS_START $(date --iso-8601=seconds) TASK=$SLURM_ARRAY_TASK_ID NODE=$SLURMD_NODENAME"
"$CONDA" run --no-capture-output -n OtoClassification python visualize_wrong_test_videos.py render-video \
  --task-index "$SLURM_ARRAY_TASK_ID"
echo "WRONG_TEST_VIDEO_VIS_END $(date --iso-8601=seconds) TASK=$SLURM_ARRAY_TASK_ID"
