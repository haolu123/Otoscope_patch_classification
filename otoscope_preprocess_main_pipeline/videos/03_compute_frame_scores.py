import importlib.util
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from config import (
    LOGISTIC_MODEL_PATH,
    MODEL_WEIGHTS,
    OUTPUT_FRAMES_ROOT,
    UPDATED_ANNOTATIONS_MOBERLY_JSON,
    UPDATED_ANNOTATIONS_WITH_FRAMES_JSON,
    ensure_output_dirs,
)


def load_legacy_module():
    script = Path(__file__).with_name("compute_frame_scores_legacy.py")
    spec = importlib.util.spec_from_file_location("compute_frame_scores_legacy", script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main():
    ensure_output_dirs()
    legacy = load_legacy_module()
    legacy.ANNOTATIONS_IN = str(UPDATED_ANNOTATIONS_MOBERLY_JSON)
    legacy.ANNOTATIONS_OUT = str(UPDATED_ANNOTATIONS_WITH_FRAMES_JSON)
    legacy.OUTPUT_FRAMES_ROOT = str(OUTPUT_FRAMES_ROOT)
    legacy.MODEL_WEIGHTS = str(MODEL_WEIGHTS)
    legacy.LOGISTIC_MODEL_PATH = str(LOGISTIC_MODEL_PATH)
    legacy.main()


if __name__ == "__main__":
    main()
