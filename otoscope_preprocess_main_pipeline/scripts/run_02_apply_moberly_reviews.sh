#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
python -u labels/02_apply_moberly_reviews.py
