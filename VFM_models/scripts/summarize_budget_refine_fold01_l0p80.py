from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

DEFAULT_RESULTS_ROOT = Path("results/patch_unknown_v3_budget_fold01_refine_l0p80_new_preprocess/with_final_l8_t0p20_w0p20")
DEFAULT_OUTPUT_PREFIX = DEFAULT_RESULTS_ROOT / "fold01_budget_refine_l0p80_summary"

METRIC_KEYS = [
    "accuracy",
    "balanced_accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "macro_roc_auc",
]
MODEL_STAT_KEYS = [
    "unknown_budget",
    "unknown_budget_rate",
    "unknown_budget_rate_loss",
    "patch_unknown_probability_mean",
    "patch_unknown_on_high_importance",
    "patch_unknown_on_low_importance",
    "frame_unknown_probability_mean",
    "frame_unknown_argmax_rate",
    "validity_mean",
]


def compute_video_macro_roc_auc(prediction_csv: Path, num_classes: int = 7):
    if not prediction_csv.exists():
        return None
    targets = []
    probabilities = []
    with open(prediction_csv, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            targets.append(int(row["target"]))
            values = json.loads(row["probabilities"])
            known = np.asarray(values[:num_classes], dtype=float)
            total = known.sum()
            probabilities.append((known / total).tolist() if total > 0 else known.tolist())
    try:
        return float(roc_auc_score(targets, probabilities, labels=list(range(num_classes)), multi_class="ovr", average="macro"))
    except ValueError:
        return None


def metric(summary: dict, split: str, level: str, key: str):
    return summary.get(split, {}).get(level, {}).get(key)


def parse_run_name(name: str) -> dict:
    parts = name.split("_")
    return {
        "run_name": name,
        "fold": "_".join(parts[:2]) if len(parts) >= 2 else "",
        "budget_range": "_".join(parts[2:4]) if len(parts) >= 4 else "",
        "budget_weight_tag": parts[4] if len(parts) >= 5 else "",
    }


def flatten(run_dir: Path) -> dict:
    with open(run_dir / "summary.json", "r", encoding="utf-8") as handle:
        summary = json.load(handle)
    row = parse_run_name(run_dir.name)
    config_path = run_dir / "config.json"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as handle:
            config = json.load(handle)
        row.update({
            "unknown_budget_lower": config.get("unknown_budget_lower"),
            "unknown_budget_upper": config.get("unknown_budget_upper"),
            "unknown_budget_loss_weight": config.get("unknown_budget_loss_weight"),
            "patch_relaxed_alpha": config.get("patch_relaxed_alpha"),
            "patch_relaxed_loss_weight": config.get("patch_relaxed_loss_weight"),
        })
    row["best_epoch"] = summary.get("best_epoch")
    row["best_validation_video_macro_f1"] = summary.get("best_validation_video_macro_f1")
    for split in ["validation", "test"]:
        for level in ["video", "frame"]:
            for key in METRIC_KEYS:
                row[f"{split}_{level}_{key}"] = metric(summary, split, level, key)
        if row.get(f"{split}_video_macro_roc_auc") is None:
            row[f"{split}_video_macro_roc_auc"] = compute_video_macro_roc_auc(run_dir / f"{split}_video_predictions.csv")
        stats = summary.get(f"{split}_model_statistics", {})
        for key in MODEL_STAT_KEYS:
            row[f"{split}_{key}"] = stats.get(key)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize fold_01 l0p80-centered unknown budget refine results.")
    parser.add_argument("--results-root", default=str(DEFAULT_RESULTS_ROOT))
    parser.add_argument("--output-prefix", default=str(DEFAULT_OUTPUT_PREFIX))
    args = parser.parse_args()

    root = Path(args.results_root)
    rows = []
    missing_summary = []
    for run_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        if (run_dir / "summary.json").exists():
            rows.append(flatten(run_dir))
        else:
            missing_summary.append(run_dir.name)

    output_prefix = Path(args.output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        fieldnames = sorted({key for row in rows for key in row.keys()})
        preferred = [
            "run_name", "fold", "unknown_budget_lower", "unknown_budget_upper", "unknown_budget_loss_weight",
            "best_epoch", "best_validation_video_macro_f1", "validation_video_macro_f1", "test_video_macro_f1",
            "test_video_accuracy", "test_video_macro_precision", "test_video_macro_recall", "test_video_macro_roc_auc",
            "validation_unknown_budget_rate_loss", "test_unknown_budget_rate_loss", "test_patch_unknown_on_low_importance",
            "test_patch_unknown_on_high_importance", "test_frame_unknown_probability_mean", "test_frame_unknown_argmax_rate",
        ]
        fieldnames = preferred + [key for key in fieldnames if key not in preferred]
        with open(output_prefix.with_suffix(".csv"), "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    payload = {
        "results_root": str(root),
        "num_completed_runs": len(rows),
        "missing_summary": missing_summary,
        "runs": rows,
    }
    with open(output_prefix.with_suffix(".json"), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    print(f"completed_runs={len(rows)} missing_summary={missing_summary}")


if __name__ == "__main__":
    main()
