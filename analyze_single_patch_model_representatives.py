from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_fov_prior_representatives import (
    evaluate_model,
    load_json,
    load_model,
    patch_report_for_frame,
    samples_for_ids,
    select_anchor_frames,
    select_anchor_videos,
    write_csv,
)


def safe_name(value: str) -> str:
    return "".join(character if character.isalnum() or character in ("-", "_", ".") else "_" for character in value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze one patch model on its own representative validation frames.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--train-json", default="train_dataset_7_class.json")
    parser.add_argument("--split-json", default="splits/train_validation_seed42.json")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--fov-mask-variant", choices=["black_only", "black_bright"], default="black_bright")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--videos-per-group", type=int, default=3)
    args = parser.parse_args()

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    data = load_json(args.train_json)
    split = load_json(args.split_json)
    dataset_labels = data["label_list"]
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    labels = checkpoint.get("labels", dataset_labels)
    samples = samples_for_ids(data, split["validation_video_ids"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(json.dumps({"event": "model_eval_start", "model": args.model_name}), flush=True)
    model = load_model(args.checkpoint, len(labels), device)
    frame_rows, video_rows, metrics_rows = evaluate_model(
        model, args.model_name, samples, labels, device, args.batch_size, args.workers
    )
    frame_probs = np.asarray([row["probabilities"] for row in frame_rows])
    video_probs = np.asarray([row["probabilities"] for row in video_rows])
    overall_rows = [
        {
            "model": args.model_name,
            "checkpoint": args.checkpoint,
            "frame_accuracy": float((frame_probs.argmax(axis=1) == np.asarray([row["target"] for row in frame_rows])).mean()),
            "video_accuracy": float((video_probs.argmax(axis=1) == np.asarray([row["target"] for row in video_rows])).mean()),
        }
    ]
    print(json.dumps({"event": "model_eval_done", "model": args.model_name}), flush=True)

    anchor_videos = select_anchor_videos(video_rows, labels, args.videos_per_group)
    anchor_frames = []
    for video in anchor_videos:
        anchor_frames.extend(select_anchor_frames(frame_rows, video))

    summary_rows = []
    for frame in anchor_frames:
        class_name = safe_name(frame["selection_class_name"])
        outcome = frame["selection_outcome"]
        rank = str(frame["selection_rank"])
        frame_type = frame["frame_type"]
        frame_dir = output_root / args.model_name / "frames" / class_name / outcome / rank / frame_type
        summary = patch_report_for_frame(
            model,
            args.model_name,
            args.fov_mask_variant,
            frame,
            labels,
            device,
            frame_dir,
        )
        summary_rows.append(
            {
                "model": args.model_name,
                "checkpoint": args.checkpoint,
                "fov_visual_mask_variant": args.fov_mask_variant,
                "selection_class_name": frame["selection_class_name"],
                "selection_outcome": outcome,
                "selection_rank": rank,
                "frame_type": frame_type,
                "video_id": frame["video_id"],
                "frame_path": frame["path"],
                "true_class": frame["target_class"],
                "anchor_video_prediction": frame["anchor_video_prediction_class"],
                "anchor_video_prediction_confidence": frame["anchor_video_prediction_confidence"],
                "anchor_frame_confidence_for_video_prediction": frame[
                    "anchor_frame_confidence_for_video_prediction"
                ],
                "report_dir": str(frame_dir),
                **summary,
            }
        )

    summary_dir = output_root / "summary"
    write_csv(summary_dir / "overall_metrics.csv", overall_rows)
    write_csv(summary_dir / "per_class_metrics.csv", metrics_rows)
    write_csv(summary_dir / "anchor_selected_videos.csv", [{**row, "probabilities": json.dumps(row["probabilities"])} for row in anchor_videos])
    write_csv(summary_dir / "anchor_selected_frames.csv", anchor_frames)
    write_csv(summary_dir / "frame_model_summaries.csv", summary_rows)
    print(json.dumps({"event": "analysis_done", "output_dir": str(output_root), "frames": len(anchor_frames)}), flush=True)


if __name__ == "__main__":
    main()
