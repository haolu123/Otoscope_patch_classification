from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def known_labels(targets: list[int], probabilities: list[list[float]] | None = None) -> list[int]:
    if probabilities is None:
        return list(range(max(targets) + 1))
    probability_columns = np.asarray(probabilities).shape[1]
    target_count = max(targets) + 1
    if probability_columns > target_count and (probability_columns - 1) not in targets:
        return list(range(probability_columns - 1))
    return list(range(probability_columns))


def classification_metrics(
    targets: list[int],
    predictions: list[int],
    probabilities: list[list[float]] | None = None,
) -> dict:
    labels = known_labels(targets, probabilities)
    metrics = {
        "accuracy": float(accuracy_score(targets, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "macro_precision": float(
            precision_score(targets, predictions, labels=labels, average="macro", zero_division=0)
        ),
        "macro_recall": float(recall_score(targets, predictions, labels=labels, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(targets, predictions, labels=labels, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(targets, predictions).tolist(),
    }
    if probabilities is not None:
        known_probabilities = np.asarray(probabilities, dtype=float)[:, : len(labels)]
        row_sums = known_probabilities.sum(axis=1, keepdims=True)
        known_probabilities = np.divide(
            known_probabilities,
            row_sums,
            out=np.zeros_like(known_probabilities),
            where=row_sums > 0,
        )
        try:
            metrics["macro_roc_auc"] = float(
                roc_auc_score(targets, known_probabilities, labels=labels, multi_class="ovr", average="macro")
            )
        except ValueError:
            metrics["macro_roc_auc"] = None
    return metrics


def aggregate_predictions(
    targets: list[int],
    probabilities: list[list[float]],
    video_ids: list[str],
) -> tuple[dict, list[dict]]:
    frame_predictions = np.asarray(probabilities).argmax(axis=1).tolist()
    frame_metrics = classification_metrics(targets, frame_predictions, probabilities)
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
        [row["probabilities"] for row in rows],
    )
    return {"frame": frame_metrics, "video": video_metrics}, rows


def save_evaluation(output_dir: str | Path, split: str, metrics: dict, rows: list[dict]) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / f"{split}_metrics.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
        handle.write(chr(10))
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
