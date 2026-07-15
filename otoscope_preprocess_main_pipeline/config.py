from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parent

# Raw data roots on DEMON/Isilon. Update these if the source data moves.
RAW_DATA_ROOT = Path("/isilon/datalake/gurcan_rsch/original/otoscope/Autoscope/otoscope_videos")
EXCEL_2019_2021 = RAW_DATA_ROOT / "Gabriella_ReCategorized_Label" / "Re-Categorized Data 2019-2021.xlsx"
VIDEO_2019_2021_ROOT = RAW_DATA_ROOT / "2019_2021"
EXCEL_2023_2024 = RAW_DATA_ROOT / "2023_2024" / "Data collection form Prospective_video_collection 10.8.24.xlsx"
VIDEO_2023_2024_ROOT = RAW_DATA_ROOT / "2023_2024"
BASE_2024_2025_ROOT = RAW_DATA_ROOT / "2024_2025"
REVIEWS_ROOT = BASE_2024_2025_ROOT

# Pipeline outputs.
OUTPUTS_ROOT = PIPELINE_ROOT / "outputs"
LABEL_OUTPUT_DIR = OUTPUTS_ROOT / "labels"
ANNOTATION_OUTPUT_DIR = OUTPUTS_ROOT / "annotations"
DATASET_OUTPUT_DIR = OUTPUTS_ROOT / "datasets"

UPDATED_ANNOTATIONS_JSON = LABEL_OUTPUT_DIR / "updated_annotations.json"
UNMATCHED_LABELS_CSV = LABEL_OUTPUT_DIR / "unmatched_labels.csv"
UPDATED_ANNOTATIONS_MOBERLY_JSON = LABEL_OUTPUT_DIR / "updated_annotations_moberly.json"
MOBERLY_UPDATE_LOG_CSV = LABEL_OUTPUT_DIR / "moberly_update_log.csv"

UPDATED_ANNOTATIONS_WITH_FRAMES_JSON = ANNOTATION_OUTPUT_DIR / "updated_annotations_with_frames.json"
ML_DATASET_ALL_FRAME_JSON = DATASET_OUTPUT_DIR / "ml_dataset_all_frame.json"
LEGACY_ML_DATASET_JSON = DATASET_OUTPUT_DIR / "ml_dataset.json"
VFM_TRAIN_DATASET_JSON = DATASET_OUTPUT_DIR / "train_dataset_7_class.json"
VFM_TEST_DATASET_JSON = DATASET_OUTPUT_DIR / "test_dataset_7_class.json"

# Extracted frames can be very large, so keep the original shared location by default.
OUTPUT_FRAMES_ROOT = Path("/isilon/datalake/gurcan_rsch/scratch/otoscope/Hao/frame_224_from_video")

MODEL_DIR = PIPELINE_ROOT / "models"
MODEL_WEIGHTS = MODEL_DIR / "best_resnet50_eardrum.pth"
LOGISTIC_MODEL_PATH = MODEL_DIR / "logistic_regression_model.pkl"

LABEL_LIST = [
    "aom",
    "cerumen",
    "effusion",
    "normal",
    "perforation",
    "retraction",
    "tube",
    "tympanosclerosis",
]

EARDRUM_THRESHOLD = 0.9
MIN_CONSECUTIVE_FRAMES = 7
KEEP_ALL_FRAMES = True
VFM_SPLIT_TEST_SIZE = 0.30
VFM_SPLIT_SEED = 42
VFM_EXCLUDE_LABEL_NAMES = {"cerumen"}


def ensure_output_dirs():
    for path in [LABEL_OUTPUT_DIR, ANNOTATION_OUTPUT_DIR, DATASET_OUTPUT_DIR]:
        path.mkdir(parents=True, exist_ok=True)
