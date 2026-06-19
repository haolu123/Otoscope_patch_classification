#!/usr/bin/env bash
#SBATCH --job-name=oto_train
#SBATCH --partition=defq
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

ROOT=/isilon/datalake/cialab/scratch/cialab/Hao/work_record/Project4_ear/codes/otoscope_VFM_research
CONDA=/isilon/datalake/cialab/scratch/cialab/Hao/miniconda3/bin/conda
MODEL=${MODEL:?Set MODEL to resnet50, vit_b_16, or dinov2_vitb14}
INIT=${INIT:?Set INIT to scratch, imagenet, or dinov2}
LR=${LR:?Set LR to the selected learning rate}

cd "$ROOT"
mkdir -p logs results/final
echo "TRAIN_START $(date --iso-8601=seconds)"
echo "MODEL=$MODEL INIT=$INIT LR=$LR NODE=$SLURMD_NODENAME"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$CONDA" run --no-capture-output -n OtoClassification python train.py \
  --model "$MODEL" \
  --initialization "$INIT" \
  --lr "$LR" \
  --epochs 100 \
  --frames-per-video 32 \
  --patience 20 \
  --minimum-epochs 30 \
  --warmup-epochs 5 \
  --minimum-lr-ratio 0.01 \
  --freeze-backbone-epochs 2 \
  --output-dir "results/final/${MODEL}_${INIT}"
echo "TRAIN_END $(date --iso-8601=seconds)"
