#!/usr/bin/env bash
#SBATCH --job-name=unknown_viz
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
MODEL_NAME=unknown_relaxed_validity_a0p50_w0p10
CHECKPOINT=results/patch_unknown_relaxed/with_final_l8_t0p20_w0p20/validity_alpha_0p50_weight_0p10/best.pt
OUTPUT_DIR=analysis/unknown_relaxed_validity_alpha_0p50_weight_0p10

cd "$ROOT"
mkdir -p logs analysis
echo "UNKNOWN_RELAXED_VISUALIZATION_START $(date --iso-8601=seconds) NODE=$SLURMD_NODENAME"
"$CONDA" run --no-capture-output -n OtoClassification python analyze_single_patch_model_representatives.py \
  --checkpoint "$CHECKPOINT" \
  --model-name "$MODEL_NAME" \
  --output-dir "$OUTPUT_DIR" \
  --fov-mask-variant black_bright
"$CONDA" run --no-capture-output -n OtoClassification python make_single_patch_model_boards.py \
  --report-root "$OUTPUT_DIR" \
  --output-dir "$OUTPUT_DIR/comparison_boards" \
  --title "Unknown relaxed: validity importance, alpha=0.50, lambda=0.10; patch class map includes unknown"
echo "UNKNOWN_RELAXED_VISUALIZATION_END $(date --iso-8601=seconds)"
