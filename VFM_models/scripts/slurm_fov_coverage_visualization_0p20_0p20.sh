#!/usr/bin/env bash
#SBATCH --job-name=fov_cov_viz020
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
MODEL_NAME=fov_cov_t0p20_w0p20
CHECKPOINT=results/patch_fov_coverage/with_final_l8/target_0p20_weight_0p20/best.pt
OUTPUT_DIR=analysis/fov_coverage_target_0p20_weight_0p20

cd "$ROOT"
mkdir -p logs analysis
echo "FOV_COVERAGE_VISUALIZATION_START $(date --iso-8601=seconds) NODE=$SLURMD_NODENAME"
"$CONDA" run --no-capture-output -n OtoClassification python analyze_single_patch_model_representatives.py \
  --checkpoint "$CHECKPOINT" \
  --model-name "$MODEL_NAME" \
  --output-dir "$OUTPUT_DIR" \
  --fov-mask-variant black_bright
"$CONDA" run --no-capture-output -n OtoClassification python make_single_patch_model_boards.py \
  --report-root "$OUTPUT_DIR" \
  --output-dir "$OUTPUT_DIR/comparison_boards" \
  --title "FoV coverage target=0.20, lambda=0.20; rows show model-selected representative frames"
echo "FOV_COVERAGE_VISUALIZATION_END $(date --iso-8601=seconds)"
