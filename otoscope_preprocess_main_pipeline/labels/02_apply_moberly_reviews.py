import importlib.util
import json
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from config import (
    MOBERLY_UPDATE_LOG_CSV,
    REVIEWS_ROOT,
    UPDATED_ANNOTATIONS_JSON,
    UPDATED_ANNOTATIONS_MOBERLY_JSON,
    ensure_output_dirs,
)


def load_legacy_module():
    script = Path(__file__).with_name("apply_moberly_reviews_legacy.py")
    spec = importlib.util.spec_from_file_location("apply_moberly_reviews_legacy", script)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def fixed_parse_agreement(value) -> str:
    text = ("" if value is None else str(value)).strip().lower()
    if not text:
        return "unknown"
    if text in ["n/a", "na"]:
        return "na"
    if "disagree" in text:
        return "disagree"
    if "agree" in text:
        return "agree"
    return "unknown"


def fixed_map_to_group_or_none(raw_diag: str, keyword_to_group: dict):
    text = legacy_clean_text(raw_diag)
    if not text:
        return None
    return keyword_to_group.get(text)


def legacy_clean_text(value):
    # Assigned from the loaded legacy module in main().
    raise RuntimeError("legacy_clean_text was not initialized")


def main():
    ensure_output_dirs()
    legacy = load_legacy_module()
    legacy.parse_agreement = fixed_parse_agreement
    global legacy_clean_text
    legacy_clean_text = legacy.clean_text
    legacy.map_to_group_or_none = fixed_map_to_group_or_none

    with open(UPDATED_ANNOTATIONS_JSON, "r") as f:
        annotations = json.load(f)

    reviews_df = legacy.load_reviews(str(REVIEWS_ROOT))
    updated, log_df = legacy.update_json_with_moberly_reviews(
        annotations=annotations,
        reviews_df=reviews_df,
        only_for_training=False,
        enforce_d2_na_clear=False,
    )

    with open(UPDATED_ANNOTATIONS_MOBERLY_JSON, "w") as f:
        json.dump(updated, f, indent=2)
    log_df.to_csv(MOBERLY_UPDATE_LOG_CSV, index=False)

    print("Done")
    print(f"  Input videos:  {len(annotations)}")
    print(f"  Output videos: {len(updated)}")
    print(f"  Output JSON:   {UPDATED_ANNOTATIONS_MOBERLY_JSON}")
    print(f"  Log CSV:       {MOBERLY_UPDATE_LOG_CSV}")
    if not log_df.empty and "action" in log_df.columns:
        print("  Actions summary:")
        print(log_df["action"].value_counts().to_string())


if __name__ == "__main__":
    main()
