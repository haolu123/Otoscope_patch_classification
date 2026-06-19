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
    aggregate_video_rows,
    evaluate_model,
    load_json,
    load_model,
    patch_report_for_frame,
    per_class_metrics,
    safe_name,
    samples_for_ids,
    select_anchor_frames,
    select_anchor_videos,
    write_csv,
)


MODEL_SPECS = [
    {
        "model": "gate_only_with_final_l2_l8",
        "checkpoint_path": "results/patch_gate_layers/with_final/l2_l8/best.pt",
        "group": "gate_only",
        "validity_layers": "2,8",
        "include_final_in_validity": True,
        "fov_prior": False,
        "display_name": "Gate only | with_final/l2_l8",
    },
    {
        "model": "gate_fov_with_final_l8",
        "checkpoint_path": "results/patch_gate_layers_fov/with_final/l8/best.pt",
        "group": "gate_fov",
        "validity_layers": "8",
        "include_final_in_validity": True,
        "fov_prior": True,
        "display_name": "Gate + FoV | with_final/l8",
    },
]
ANCHOR_MODEL = "gate_only_with_final_l2_l8"
FOV_VISUAL_MASK_VARIANT = "black_bright"


def model_meta(model_name: str) -> dict:
    for spec in MODEL_SPECS:
        if spec["model"] == model_name:
            return spec
    raise KeyError(model_name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze two selected gate-layer models on common representative frames.")
    parser.add_argument("--train-json", default="train_dataset_7_class.json")
    parser.add_argument("--split-json", default="splits/train_validation_seed42.json")
    parser.add_argument("--output-dir", default="analysis/gate_focus_comparison")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--videos-per-group", type=int, default=3)
    args = parser.parse_args()

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    data = load_json(args.train_json)
    split = load_json(args.split_json)
    labels = data["label_list"]
    samples = samples_for_ids(data, split["validation_video_ids"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    frame_rows_by_model: dict[str, list[dict]] = {}
    video_rows_by_model: dict[str, list[dict]] = {}
    models = {}
    combined_metrics = []
    overall_rows = []

    for spec in MODEL_SPECS:
        model_name = spec["model"]
        print(json.dumps({"event": "model_eval_start", "model": model_name}), flush=True)
        model = load_model(spec["checkpoint_path"], len(labels), device)
        models[model_name] = model
        frame_rows, video_rows, metrics_rows = evaluate_model(
            model, model_name, samples, labels, device, args.batch_size, args.workers
        )
        frame_rows_by_model[model_name] = frame_rows
        video_rows_by_model[model_name] = video_rows
        for row in metrics_rows:
            combined_metrics.append({**spec, **row})
        frame_probs = np.asarray([row["probabilities"] for row in frame_rows])
        video_probs = np.asarray([row["probabilities"] for row in video_rows])
        overall_rows.append(
            {
                **spec,
                "frame_accuracy": float((frame_probs.argmax(axis=1) == np.asarray([row["target"] for row in frame_rows])).mean()),
                "video_accuracy": float((video_probs.argmax(axis=1) == np.asarray([row["target"] for row in video_rows])).mean()),
            }
        )
        print(json.dumps({"event": "model_eval_done", "model": model_name}), flush=True)

    anchor_videos = select_anchor_videos(video_rows_by_model[ANCHOR_MODEL], labels, args.videos_per_group)
    anchor_frames = []
    for video in anchor_videos:
        anchor_frames.extend(select_anchor_frames(frame_rows_by_model[ANCHOR_MODEL], video))

    summary_rows = []
    for frame in anchor_frames:
        class_name = safe_name(frame["selection_class_name"])
        outcome = frame["selection_outcome"]
        rank = str(frame["selection_rank"])
        frame_type = frame["frame_type"]
        for spec in MODEL_SPECS:
            model_name = spec["model"]
            frame_dir = output_root / model_name / "frames" / class_name / outcome / rank / frame_type
            summary = patch_report_for_frame(
                models[model_name],
                model_name,
                FOV_VISUAL_MASK_VARIANT,
                frame,
                labels,
                device,
                frame_dir,
            )
            summary_rows.append(
                {
                    **spec,
                    "fov_visual_mask_variant": FOV_VISUAL_MASK_VARIANT,
                    "selection_class_name": frame["selection_class_name"],
                    "selection_outcome": outcome,
                    "selection_rank": rank,
                    "frame_type": frame_type,
                    "video_id": frame["video_id"],
                    "frame_path": frame["path"],
                    "true_class": frame["target_class"],
                    "anchor_model": ANCHOR_MODEL,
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
    write_csv(summary_dir / "gate_focus_overall_metrics.csv", overall_rows)
    write_csv(summary_dir / "gate_focus_per_class_metrics.csv", combined_metrics)
    write_csv(summary_dir / "anchor_selected_videos.csv", [{**row, "probabilities": json.dumps(row["probabilities"])} for row in anchor_videos])
    write_csv(summary_dir / "anchor_selected_frames.csv", anchor_frames)
    write_csv(summary_dir / "frame_model_summaries.csv", summary_rows)
    print(json.dumps({"event": "analysis_done", "output_dir": str(output_root), "frames": len(anchor_frames)}), flush=True)


if __name__ == "__main__":
    main()
