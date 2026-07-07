import os
import runpy
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from config import LABEL_OUTPUT_DIR, ensure_output_dirs


def main():
    ensure_output_dirs()
    script = Path(__file__).with_name("build_base_annotations_legacy.py")
    old_cwd = os.getcwd()
    try:
        os.chdir(LABEL_OUTPUT_DIR)
        runpy.run_path(str(script), run_name="__main__")
    finally:
        os.chdir(old_cwd)


if __name__ == "__main__":
    main()
