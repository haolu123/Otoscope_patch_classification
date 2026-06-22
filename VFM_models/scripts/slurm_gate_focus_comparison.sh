#!/usr/bin/env bash
#SBATCH --job-name=gate_focus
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

cd "$ROOT"
mkdir -p logs analysis
echo "GATE_FOCUS_COMPARISON_START $(date --iso-8601=seconds) NODE=$SLURMD_NODENAME"
"$CONDA" run --no-capture-output -n OtoClassification python analyze_gate_focus_comparison.py \
  --output-dir analysis/gate_focus_comparison
"$CONDA" run --no-capture-output -n OtoClassification python make_gate_focus_comparison_boards.py \
  --report-root analysis/gate_focus_comparison \
  --output-dir analysis/gate_focus_comparison/comparison_boards
echo "GATE_FOCUS_COMPARISON_END $(date --iso-8601=seconds)"
