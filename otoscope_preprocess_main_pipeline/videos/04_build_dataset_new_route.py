import importlib.util
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from config import (
    EARDRUM_THRESHOLD,
    KEEP_ALL_FRAMES,
    LABEL_LIST,
    MIN_CONSECUTIVE_FRAMES,
    ML_DATASET_ALL_FRAME_JSON,
    UPDATED_ANNOTATIONS_WITH_FRAMES_JSON,
    ensure_output_dirs,
)


def load_legacy_module():
    script = Path(__file__).with_name("build_dataset_new_route_legacy.py")
    spec = importlib.util.spec_from_file_location("build_dataset_new_route_legacy", script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main():
    ensure_output_dirs()
    legacy = load_legacy_module()
    legacy.INPUT_JSON = str(UPDATED_ANNOTATIONS_WITH_FRAMES_JSON)
    legacy.OUTPUT_JSON = str(ML_DATASET_ALL_FRAME_JSON)
    legacy.LABEL_LIST = LABEL_LIST
    legacy.EARDRUM_THRESHOLD = EARDRUM_THRESHOLD
    legacy.MIN_CONSECUTIVE_FRAMES = MIN_CONSECUTIVE_FRAMES
    legacy.KEEP_ALL_FRAMES = KEEP_ALL_FRAMES
    legacy.main()


if __name__ == "__main__":
    main()
