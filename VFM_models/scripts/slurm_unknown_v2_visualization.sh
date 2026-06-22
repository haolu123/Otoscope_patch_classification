#!/usr/bin/env bash
#SBATCH --job-name=unk_v2_viz
#SBATCH --partition=defq
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=56G
#SBATCH --time=08:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail

ROOT=/isilon/datalake/cialab/scratch/cialab/Hao/work_record/Project4_ear/codes/otoscope_VFM_research
CONDA=/isilon/datalake/cialab/scratch/cialab/Hao/miniconda3/bin/conda
BASE=results/patch_unknown_v2/with_final_l8_t0p20_w0p20

MODEL_NAMES=(
  "unknown_v2_relaxed_only_a1p00_w1p00"
  "unknown_v2_unknown_hint_w0p10"
  "unknown_v2_relaxed_only_a0p50_w0p20"
)

CHECKPOINTS=(
  "$BASE/relaxed_only_alpha_1p00_weight_1p00/best.pt"
  "$BASE/unknown_hint_weight_0p10/best.pt"
  "$BASE/relaxed_only_alpha_0p50_weight_0p20/best.pt"
)

OUTPUT_DIRS=(
  "analysis/unknown_v2_relaxed_only_alpha_1p00_weight_1p00"
  "analysis/unknown_v2_unknown_hint_weight_0p10"
  "analysis/unknown_v2_relaxed_only_alpha_0p50_weight_0p20"
)

TITLES=(
  "Unknown v2: relaxed_only alpha=1.00, lambda=1.00"
  "Unknown v2: unknown_hint lambda=0.10"
  "Unknown v2: relaxed_only alpha=0.50, lambda=0.20"
)

MODEL_NAME=${MODEL_NAMES[$SLURM_ARRAY_TASK_ID]}
CHECKPOINT=${CHECKPOINTS[$SLURM_ARRAY_TASK_ID]}
OUTPUT_DIR=${OUTPUT_DIRS[$SLURM_ARRAY_TASK_ID]}
TITLE=${TITLES[$SLURM_ARRAY_TASK_ID]}

cd "$ROOT"
mkdir -p logs analysis
echo "UNKNOWN_V2_VISUALIZATION_START $(date --iso-8601=seconds) TASK=$SLURM_ARRAY_TASK_ID MODEL=$MODEL_NAME NODE=$SLURMD_NODENAME"

"$CONDA" run --no-capture-output -n OtoClassification python analyze_single_patch_model_representatives.py \
  --checkpoint "$CHECKPOINT" \
  --model-name "$MODEL_NAME" \
  --output-dir "$OUTPUT_DIR" \
  --fov-mask-variant black_bright

"$CONDA" run --no-capture-output -n OtoClassification python make_single_patch_model_boards.py \
  --report-root "$OUTPUT_DIR" \
  --output-dir "$OUTPUT_DIR/comparison_boards" \
  --title "$TITLE"

echo "UNKNOWN_V2_VISUALIZATION_END $(date --iso-8601=seconds) TASK=$SLURM_ARRAY_TASK_ID MODEL=$MODEL_NAME"
