#!/usr/bin/env bash
#SBATCH --job-name=oto_sweep
#SBATCH --partition=defq
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

ROOT=/isilon/datalake/cialab/scratch/cialab/Hao/work_record/Project4_ear/codes/otoscope_VFM_research
CONDA=/isilon/datalake/cialab/scratch/cialab/Hao/miniconda3/bin/conda
MODEL=${MODEL:?Set MODEL to resnet50, vit_b_16, or dinov2_vitb14}
INIT=${INIT:?Set INIT to scratch, imagenet, or dinov2}

cd "$ROOT"
mkdir -p logs results/lr_sweeps
echo "SWEEP_START $(date --iso-8601=seconds)"
echo "MODEL=$MODEL INIT=$INIT NODE=$SLURMD_NODENAME"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

LRS=(1e-6 3e-6 1e-5 3e-5 1e-4 3e-4 1e-3)
if [[ "$INIT" == "scratch" ]]; then
  LRS+=(3e-3)
fi

SECONDS=0
"$CONDA" run --no-capture-output -n OtoClassification python lr_sweep.py \
  --model "$MODEL" \
  --initialization "$INIT" \
  --lrs "${LRS[@]}" \
  --epochs 10 \
  --batch-size 64 \
  --frames-per-video 32 \
  --workers 8 \
  --output-dir "results/lr_sweeps/${MODEL}_${INIT}"
echo "SWEEP_END $(date --iso-8601=seconds)"
echo "TOTAL_SECONDS=$SECONDS"

