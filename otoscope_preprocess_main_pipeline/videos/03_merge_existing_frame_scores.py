import json
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from config import (
    UPDATED_ANNOTATIONS_MOBERLY_JSON,
    UPDATED_ANNOTATIONS_WITH_FRAMES_JSON,
    ensure_output_dirs,
)


EXISTING_FRAME_SCORE_JSON = Path(
    "/isilon/datalake/gurcan_rsch/scratch/otoscope/Hao/"
    "otoscope_process_pipeline/preprocess_videos/annotations/"
    "updated_annotations_with_frames.json"
)


def main():
    ensure_output_dirs()

    with open(UPDATED_ANNOTATIONS_MOBERLY_JSON, "r") as f:
        new_annotations = json.load(f)

    with open(EXISTING_FRAME_SCORE_JSON, "r") as f:
        existing_annotations = json.load(f)

    existing_by_id = {
        str(x.get("video_ID", "")).strip(): x
        for x in existing_annotations
        if str(x.get("video_ID", "")).strip()
    }

    merged = []
    with_frames = 0
    without_frames = []

    for entry in new_annotations:
        video_id = str(entry.get("video_ID", "")).strip()
        merged_entry = dict(entry)
        existing = existing_by_id.get(video_id)
        frames = existing.get("frames") if existing else None
        if isinstance(frames, list) and frames:
            merged_entry["frames"] = frames
            with_frames += 1
        else:
            without_frames.append(video_id)
        merged.append(merged_entry)

    out_path = UPDATED_ANNOTATIONS_WITH_FRAMES_JSON
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(merged, f, indent=2)

    print(f"new_annotations={len(new_annotations)}")
    print(f"existing_frame_annotations={len(existing_annotations)}")
    print(f"merged_annotations={len(merged)}")
    print(f"videos_with_reused_frames={with_frames}")
    print(f"videos_without_frames={len(without_frames)}")
    if without_frames:
        print("sample_videos_without_frames=" + ",".join(without_frames[:30]))
    print(f"output_json={out_path}")


if __name__ == "__main__":
    main()
