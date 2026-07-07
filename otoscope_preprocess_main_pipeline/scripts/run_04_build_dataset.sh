#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
python -u videos/04_build_dataset_new_route.py
