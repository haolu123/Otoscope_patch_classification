#!/usr/bin/env bash
#SBATCH --job-name=unk_v2_10fold
#SBATCH --partition=defq
#SBATCH --array=0-9
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=56G
#SBATCH --time=36:00:00
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail

ROOT=/isilon/datalake/cialab/scratch/cialab/Hao/work_record/Project4_ear/codes/otoscope_VFM_research/VFM_models
CONDA=/isilon/datalake/cialab/scratch/cialab/Hao/miniconda3/bin/conda
FOLD_INDEX=${SLURM_ARRAY_TASK_ID}
FOLD_NAME=$(printf "fold_%02d" "$FOLD_INDEX")
DATA_ROOT="datasets/10fold_seed42/${FOLD_NAME}"
RUN_NAME="relaxed_only_alpha_0p85_weight_0p85/${FOLD_NAME}"
OUTPUT="results/patch_unknown_v2_dense_outer10fold_new_preprocess/with_final_l8_t0p20_w0p20/${RUN_NAME}"

cd "$ROOT"
mkdir -p logs "$(dirname "$OUTPUT")"

echo "PATCH_UNKNOWN_V2_DENSE_OUTER10FOLD_START $(date --iso-8601=seconds) FOLD=${FOLD_NAME} NODE=${SLURMD_NODENAME}"
"$CONDA" run --no-capture-output -n OtoClassification python train_patch_model.py   --mode patch_validity   --train-json "${DATA_ROOT}/train_dataset_7_class.json"   --test-json "${DATA_ROOT}/test_dataset_7_class.json"   --split-json "${DATA_ROOT}/splits/train_validation_seed42.json"   --cls-loss-weight 0   --coverage-loss-weight 0   --binary-loss-weight 0.05   --smooth-loss-weight 0.01   --position-loss-weight 0.001   --validity-layers 8   --include-final-in-validity   --fov-mask-variant black_bright   --fov-loss-weight 0.2   --fov-coverage-loss-weight 0.2   --target-valid-coverage 0.2   --use-unknown-class   --patch-relaxed-loss-weight 0.85   --patch-relaxed-alpha 0.85   --patch-relaxed-importance-mode validity   --patch-relaxed-mode relaxed_only   --output-dir "$OUTPUT"   --evaluate-test

echo "PATCH_UNKNOWN_V2_DENSE_OUTER10FOLD_END $(date --iso-8601=seconds) FOLD=${FOLD_NAME}"
