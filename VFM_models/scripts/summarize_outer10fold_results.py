from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from sklearn.metrics import roc_auc_score

DEFAULT_RESULTS_ROOT = Path(
    "results/patch_unknown_v2_dense_outer10fold_new_preprocess/with_final_l8_t0p20_w0p20/relaxed_only_alpha_0p85_weight_0p85"
)
DEFAULT_OUTPUT_PREFIX = DEFAULT_RESULTS_ROOT / "outer10fold_summary"

METRIC_KEYS = [
    "accuracy",
    "balanced_accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "macro_roc_auc",
]


def get_metric(metrics: dict, split: str, level: str, key: str):
    return metrics.get(split, {}).get(level, {}).get(key)


def compute_video_macro_roc_auc(prediction_csv: Path, num_classes: int = 7):
    if not prediction_csv.exists():
        return None
    targets = []
    probabilities = []
    with open(prediction_csv, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            targets.append(int(row["target"]))
            values = json.loads(row["probabilities"])
            known = np.asarray(values[:num_classes], dtype=float)
            total = known.sum()
            if total > 0:
                known = known / total
            probabilities.append(known.tolist())
    labels = list(range(num_classes))
    try:
        return float(roc_auc_score(targets, probabilities, labels=labels, multi_class="ovr", average="macro"))
    except ValueError:
        return None


def flatten_fold(fold: str, fold_dir: Path, summary: dict) -> dict:
    row = {
        "fold": fold,
        "best_epoch": summary.get("best_epoch"),
        "best_validation_video_macro_f1": summary.get("best_validation_video_macro_f1"),
    }
    for split in ["validation", "test"]:
        for level in ["video", "frame"]:
            for key in METRIC_KEYS:
                row[f"{split}_{level}_{key}"] = get_metric(summary, split, level, key)
        if row.get(f"{split}_video_macro_roc_auc") is None:
            row[f"{split}_video_macro_roc_auc"] = compute_video_macro_roc_auc(
                fold_dir / f"{split}_video_predictions.csv"
            )
    return row


def numeric_values(rows: list[dict], key: str) -> list[float]:
    values = []
    for row in rows:
        value = row.get(key)
        if value is None or value == "":
            continue
        values.append(float(value))
    return values


def summarize(rows: list[dict]) -> dict:
    summary = {"num_completed_folds": len(rows), "metrics": {}}
    metric_columns = [key for key in rows[0].keys() if key != "fold"] if rows else []
    for key in metric_columns:
        values = numeric_values(rows, key)
        if not values:
            continue
        summary["metrics"][key] = {
            "mean": mean(values),
            "std": stdev(values) if len(values) > 1 else 0.0,
            "min": min(values),
            "max": max(values),
        }
    summary["primary_test_video_metrics"] = {
        key: summary["metrics"].get(f"test_video_{key}") for key in METRIC_KEYS
    }
    summary["reference_validation_video_metrics"] = {
        key: summary["metrics"].get(f"validation_video_{key}") for key in METRIC_KEYS
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize outer 10-fold VFM results.")
    parser.add_argument("--results-root", default=str(DEFAULT_RESULTS_ROOT))
    parser.add_argument("--output-prefix", default=str(DEFAULT_OUTPUT_PREFIX))
    parser.add_argument("--num-folds", type=int, default=10)
    args = parser.parse_args()

    results_root = Path(args.results_root)
    rows = []
    missing = []
    for index in range(args.num_folds):
        fold = f"fold_{index:02d}"
        fold_dir = results_root / fold
        summary_path = fold_dir / "summary.json"
        if not summary_path.exists():
            missing.append(fold)
            continue
        with open(summary_path, "r", encoding="utf-8") as handle:
            rows.append(flatten_fold(fold, fold_dir, json.load(handle)))

    output_prefix = Path(args.output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        fieldnames = list(rows[0].keys())
        with open(output_prefix.with_suffix(".csv"), "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    payload = {
        "results_root": str(results_root),
        "missing_folds": missing,
        "folds": rows,
        "summary": summarize(rows) if rows else {"num_completed_folds": 0, "metrics": {}},
    }
    with open(output_prefix.with_suffix(".json"), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write(chr(10))
    print(f"completed_folds={len(rows)} missing_folds={missing}")
    if rows:
        primary = payload["summary"]["primary_test_video_metrics"]
        for key in METRIC_KEYS:
            item = primary.get(key)
            if item:
                print(f"test_video_{key}: mean={item['mean']:.6f} std={item['std']:.6f}")


if __name__ == "__main__":
    main()
