# %%
import os
import json
from typing import List, Dict, Any

# ============================================================
# CONFIG
# ============================================================

INPUT_JSON = "./annotations/updated_annotations_with_frames.json"
OUTPUT_JSON = "./ml_dataset_all_frame.json"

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

# ============================================================
# UTILS
# ============================================================

def make_one_hot(label: str, label_list: List[str]) -> List[int]:
    return [1 if x == label else 0 for x in label_list]


def is_valid_frame(frame: Dict[str, Any], threshold: float) -> bool:
    score = frame.get("eardrum_score", -1)
    img_path = frame.get("img_path", "")
    if score is None:
        return False
    if not isinstance(score, (int, float)):
        return False
    if score <= threshold:
        return False
    if not img_path:
        return False
    return True

def collect_all_frames(frames: List[Dict[str, Any]]) -> List[str]:
    """
    Keep ALL frames regardless of quality.
    """
    paths = []
    for f in frames:
        img_path = f.get("img_path", "")
        if img_path:
            paths.append(img_path)
    return paths


def collect_consecutive_hq_paths(
    frames: List[Dict[str, Any]],
    threshold: float = 0.9,
    min_len: int = 7,
) -> List[str]:
    """
    Keep only frames that belong to consecutive runs of length >= min_len
    where eardrum_score > threshold.

    Returns a flat list of img_path in original order.
    """
    kept_paths = []
    current_run = []

    for frame in frames:
        if is_valid_frame(frame, threshold):
            current_run.append(frame)
        else:
            if len(current_run) >= min_len:
                kept_paths.extend([x["img_path"] for x in current_run])
            current_run = []

    # Handle tail run
    if len(current_run) >= min_len:
        kept_paths.extend([x["img_path"] for x in current_run])

    return kept_paths


# ============================================================
# MAIN
# ============================================================

def main():
    if not os.path.exists(INPUT_JSON):
        raise FileNotFoundError(f"Input JSON not found: {INPUT_JSON}")

    with open(INPUT_JSON, "r") as f:
        annotations = json.load(f)

    samples = []

    total_videos = 0
    kept_videos = 0
    skipped_bad_label = 0
    skipped_no_hq = 0

    for entry in annotations:
        total_videos += 1

        label1 = str(entry.get("label1", "")).strip().lower()

        # 1. Keep only videos with label1 in LABEL_LIST
        if label1 not in LABEL_LIST:
            skipped_bad_label += 1
            continue

        frames = entry.get("frames", [])
        if not isinstance(frames, list) or len(frames) == 0:
            skipped_no_hq += 1
            continue

        # 2. Keep only consecutive runs >= 7 frames with eardrum_score > 0.9
        if KEEP_ALL_FRAMES:

            hq_img_paths = collect_all_frames(frames)

        else:
            hq_img_paths = collect_consecutive_hq_paths(
                frames=frames,
                threshold=EARDRUM_THRESHOLD,
                min_len=MIN_CONSECUTIVE_FRAMES,
            )

        # 3. Remove video if no valid run
        if len(hq_img_paths) == 0:
            skipped_no_hq += 1
            continue

        sample = {
            "video_ID": entry.get("video_ID", ""),
            "hq_img_paths": hq_img_paths,
            "labels": make_one_hot(label1, LABEL_LIST),
            "age": entry.get("age", None),
            "gender": entry.get("gender", ""),
            "ethnicity": entry.get("ethnicity", ""),
            "center": entry.get("center", ""),
        }

        samples.append(sample)
        kept_videos += 1

    output = {
        "label_list": LABEL_LIST,
        "samples": samples,
    }

    out_dir = os.path.dirname(OUTPUT_JSON)
    if out_dir.strip() != "":
        os.makedirs(out_dir, exist_ok=True)

    with open(OUTPUT_JSON, "w") as f:
        json.dump(output, f, indent=2)

    print("=" * 70)
    print(f"[INFO] Input file: {INPUT_JSON}")
    print(f"[INFO] Output file: {OUTPUT_JSON}")
    print(f"[INFO] Total videos: {total_videos}")
    print(f"[INFO] Kept videos: {kept_videos}")
    print(f"[INFO] Skipped (label1 not in label_list): {skipped_bad_label}")
    print(f"[INFO] Skipped (no consecutive >= {MIN_CONSECUTIVE_FRAMES} HQ frames): {skipped_no_hq}")
    print("=" * 70)


if __name__ == "__main__":
    main()
# %%