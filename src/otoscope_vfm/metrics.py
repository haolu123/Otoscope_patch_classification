from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score


def classification_metrics(targets: list[int], predictions: list[int]) -> dict:
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(targets, predictions).tolist(),
    }


def aggregate_predictions(
    targets: list[int],
    probabilities: list[list[float]],
    video_ids: list[str],
) -> tuple[dict, list[dict]]:
    frame_predictions = np.asarray(probabilities).argmax(axis=1).tolist()
    frame_metrics = classification_metrics(targets, frame_predictions)
    grouped: dict[str, list[tuple[int, list[float]]]] = defaultdict(list)
    for target, probability, video_id in zip(targets, probabilities, video_ids):
        grouped[video_id].append((target, probability))
    rows = []
    for video_id, entries in sorted(grouped.items()):
        target = entries[0][0]
        mean_probability = np.asarray([entry[1] for entry in entries]).mean(axis=0)
        rows.append(
            {
                "video_id": video_id,
                "target": target,
                "prediction": int(mean_probability.argmax()),
                "num_frames": len(entries),
                "probabilities": mean_probability.tolist(),
            }
        )
    video_metrics = classification_metrics(
        [row["target"] for row in rows],
        [row["prediction"] for row in rows],
    )
    return {"frame": frame_metrics, "video": video_metrics}, rows


def save_evaluation(output_dir: str | Path, split: str, metrics: dict, rows: list[dict]) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / f"{split}_metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
        handle.write("\n")
    with open(output_dir / f"{split}_video_predictions.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["video_id", "target", "prediction", "num_frames", "probabilities"])
        for row in rows:
            writer.writerow(
                [
                    row["video_id"],
                    row["target"],
                    row["prediction"],
                    row["num_frames"],
                    json.dumps(row["probabilities"]),
                ]
            )

