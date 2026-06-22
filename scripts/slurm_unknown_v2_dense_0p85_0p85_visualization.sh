#!/usr/bin/env bash
#SBATCH --job-name=unk_v2d_viz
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

MODEL_NAME=unknown_v2_dense_relaxed_only_a0p85_w0p85
CHECKPOINT=results/patch_unknown_v2_dense/with_final_l8_t0p20_w0p20/relaxed_only_alpha_0p85_weight_0p85/best.pt
OUTPUT_DIR=analysis/unknown_v2_dense_relaxed_only_alpha_0p85_weight_0p85
TITLE="Unknown v2 dense: relaxed_only alpha=0.85, lambda=0.85"

cd "$ROOT"
mkdir -p logs analysis
echo "UNKNOWN_V2_DENSE_VISUALIZATION_START $(date --iso-8601=seconds) MODEL=$MODEL_NAME NODE=$SLURMD_NODENAME"

"$CONDA" run --no-capture-output -n OtoClassification python analyze_single_patch_model_representatives.py \
  --checkpoint "$CHECKPOINT" \
  --model-name "$MODEL_NAME" \
  --output-dir "$OUTPUT_DIR" \
  --fov-mask-variant black_bright

"$CONDA" run --no-capture-output -n OtoClassification python make_single_patch_model_boards.py \
  --report-root "$OUTPUT_DIR" \
  --output-dir "$OUTPUT_DIR/comparison_boards" \
  --title "$TITLE"

echo "UNKNOWN_V2_DENSE_VISUALIZATION_END $(date --iso-8601=seconds) MODEL=$MODEL_NAME"
