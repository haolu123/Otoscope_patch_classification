#!/usr/bin/env bash
#SBATCH --job-name=patch_gate_fov
#SBATCH --partition=defq
#SBATCH --array=0-10
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=56G
#SBATCH --time=36:00:00
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail

ROOT=/isilon/datalake/cialab/scratch/cialab/Hao/work_record/Project4_ear/codes/otoscope_VFM_research
CONDA=/isilon/datalake/cialab/scratch/cialab/Hao/miniconda3/bin/conda
COMBOS=("2" "4" "6" "8" "2,4" "2,6" "2,8" "4,6" "4,8" "6,8" "2,4,6,8")
NAMES=("l2" "l4" "l6" "l8" "l2_l4" "l2_l6" "l2_l8" "l4_l6" "l4_l8" "l6_l8" "l2_l4_l6_l8")

INCLUDE_FINAL=${INCLUDE_FINAL:-1}
if [[ "$INCLUDE_FINAL" != "0" && "$INCLUDE_FINAL" != "1" ]]; then
  echo "INCLUDE_FINAL must be 0 or 1" >&2
  exit 2
fi

LAYERS=${COMBOS[$SLURM_ARRAY_TASK_ID]}
NAME=${NAMES[$SLURM_ARRAY_TASK_ID]}
GROUP=without_final
FINAL_ARG=()
if [[ "$INCLUDE_FINAL" == "1" ]]; then
  GROUP=with_final
  FINAL_ARG=(--include-final-in-validity)
fi
OUTPUT="results/patch_gate_layers_fov/${GROUP}/${NAME}"

cd "$ROOT"
mkdir -p logs "results/patch_gate_layers_fov/${GROUP}"
echo "PATCH_GATE_FOV_START $(date --iso-8601=seconds) GROUP=$GROUP LAYERS=$LAYERS NODE=$SLURMD_NODENAME"
"$CONDA" run --no-capture-output -n OtoClassification python train_patch_model.py \
  --mode patch_validity \
  --cls-loss-weight 0 \
  --coverage-loss-weight 0.1 \
  --validity-layers "$LAYERS" \
  "${FINAL_ARG[@]}" \
  --fov-mask-variant black_bright \
  --fov-loss-weight 0.2 \
  --output-dir "$OUTPUT"
echo "PATCH_GATE_FOV_END $(date --iso-8601=seconds)"
