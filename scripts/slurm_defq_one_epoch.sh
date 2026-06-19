#!/usr/bin/env bash
#SBATCH --job-name=oto_defq_1ep
#SBATCH --partition=defq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

ROOT=/isilon/datalake/cialab/scratch/cialab/Hao/work_record/Project4_ear/codes/otoscope_VFM_research
CONDA=/isilon/datalake/cialab/scratch/cialab/Hao/miniconda3/bin/conda
MODEL=${MODEL:?Set MODEL to resnet50 or vit_b_16}
INIT=${INIT:-imagenet}

cd "$ROOT"
mkdir -p logs results/defq_one_epoch
SECONDS=0
finish() {
  status=$?
  echo "JOB_END $(date --iso-8601=seconds)"
  echo "TOTAL_SECONDS=$SECONDS"
  exit "$status"
}
trap finish EXIT
echo "JOB_START $(date --iso-8601=seconds)"
echo "MODEL=$MODEL INIT=$INIT BATCH_SIZE=64 FRAMES_PER_VIDEO=32"
nvidia-smi
"$CONDA" run --no-capture-output -n OtoClassification python train.py \
  --model "$MODEL" \
  --initialization "$INIT" \
  --lr 0.0001 \
  --epochs 1 \
  --batch-size 64 \
  --frames-per-video 32 \
  --workers 8 \
  --freeze-backbone-epochs 0 \
  --patience 1 \
  --minimum-epochs 0 \
  --warmup-epochs 0 \
  --minimum-lr-ratio 0 \
  --output-dir "results/defq_one_epoch/${MODEL}_${SLURM_JOB_ID}"
