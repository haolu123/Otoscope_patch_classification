#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
python -u labels/01_build_base_annotations.py
