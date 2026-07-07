#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
python -u videos/03_compute_frame_scores.py
