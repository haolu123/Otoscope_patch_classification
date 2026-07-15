#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
python -u videos/05_split_dataset_for_vfm.py