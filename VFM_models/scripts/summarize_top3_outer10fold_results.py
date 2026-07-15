from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from sklearn.metrics import roc_auc_score

DEFAULT_RESULTS_ROOT = Path("results/patch_unknown_v3_budget_top3_outer10fold_new_preprocess/with_final_l8_t0p20_w0p20")
DEFAULT_OUTPUT_PREFIX = DEFAULT_RESULTS_ROOT / "top3_outer10fold_summary"
MODEL_TAGS = [
    "l0p80_u0p88_bw1p25_a0p85_w0p85",
    "l0p80_u0p88_bw0p75_a0p85_w0p85",
    "l0p80_u0p90_bw0p5_a0p85_w0p85",
]
METRIC_KEYS = ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_roc_auc"]
MODEL_STAT_KEYS = [
    "unknown_budget_loss",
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


def get_metric(summary: dict, split: str, level: str, key: str):
    return summary.get(split, {}).get(level, {}).get(key)


def flatten(model_tag: str, fold: str, fold_dir: Path, summary: dict) -> dict:
    row = {
        "model_tag": model_tag,
        "fold": fold,
        "best_epoch": summary.get("best_epoch"),
        "best_validation_video_macro_f1": summary.get("best_validation_video_macro_f1"),
    }
    config_path = fold_dir / "config.json"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as handle:
            config = json.load(handle)
        for key in [
            "unknown_budget_lower",
            "unknown_budget_upper",
            "unknown_budget_loss_weight",
            "patch_relaxed_alpha",
            "patch_relaxed_loss_weight",
        ]:
            row[key] = config.get(key)
    for split in ["validation", "test"]:
        for level in ["video", "frame"]:
            for key in METRIC_KEYS:
                row[f"{split}_{level}_{key}"] = get_metric(summary, split, level, key)
        if row.get(f"{split}_video_macro_roc_auc") is None:
            row[f"{split}_video_macro_roc_auc"] = compute_video_macro_roc_auc(fold_dir / f"{split}_video_predictions.csv")
        stats = summary.get(f"{split}_model_statistics", {})
        for key in MODEL_STAT_KEYS:
            row[f"{split}_{key}"] = stats.get(key)
    return row


def numeric_values(rows: list[dict], key: str) -> list[float]:
    values = []
    for row in rows:
        value = row.get(key)
        if value in (None, ""):
            continue
        values.append(float(value))
    return values


def summarize_model(rows: list[dict]) -> dict:
    summary = {"num_completed_folds": len(rows), "metrics": {}}
    keys = sorted({key for row in rows for key in row.keys() if key not in {"model_tag", "fold"}})
    for key in keys:
        values = numeric_values(rows, key)
        if values:
            summary["metrics"][key] = {
                "mean": mean(values),
                "std": stdev(values) if len(values) > 1 else 0.0,
                "min": min(values),
                "max": max(values),
            }
    summary["primary_test_video_metrics"] = {
        key: summary["metrics"].get(f"test_video_{key}") for key in METRIC_KEYS
    }
    summary["unknown_behavior"] = {
        key: summary["metrics"].get(f"test_{key}") for key in MODEL_STAT_KEYS
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize top-3 unknown budget outer 10-fold results.")
    parser.add_argument("--results-root", default=str(DEFAULT_RESULTS_ROOT))
    parser.add_argument("--output-prefix", default=str(DEFAULT_OUTPUT_PREFIX))
    parser.add_argument("--num-folds", type=int, default=10)
    args = parser.parse_args()

    root = Path(args.results_root)
    rows = []
    missing = []
    for model_tag in MODEL_TAGS:
        for index in range(args.num_folds):
            fold = f"fold_{index:02d}"
            fold_dir = root / model_tag / fold
            summary_path = fold_dir / "summary.json"
            if not summary_path.exists():
                missing.append({"model_tag": model_tag, "fold": fold})
                continue
            with open(summary_path, "r", encoding="utf-8") as handle:
                rows.append(flatten(model_tag, fold, fold_dir, json.load(handle)))

    output_prefix = Path(args.output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        fieldnames = sorted({key for row in rows for key in row.keys()})
        preferred = [
            "model_tag", "fold", "unknown_budget_lower", "unknown_budget_upper", "unknown_budget_loss_weight",
            "best_epoch", "best_validation_video_macro_f1", "test_video_macro_f1", "test_video_accuracy",
            "test_video_macro_precision", "test_video_macro_recall", "test_video_macro_roc_auc",
            "test_unknown_budget_rate_loss", "test_patch_unknown_on_low_importance",
            "test_patch_unknown_on_high_importance", "test_frame_unknown_probability_mean",
        ]
        fieldnames = preferred + [key for key in fieldnames if key not in preferred]
        with open(output_prefix.with_suffix(".csv"), "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    by_model = {model_tag: [row for row in rows if row["model_tag"] == model_tag] for model_tag in MODEL_TAGS}
    payload = {
        "results_root": str(root),
        "missing": missing,
        "num_completed_runs": len(rows),
        "models": {model_tag: summarize_model(model_rows) for model_tag, model_rows in by_model.items()},
        "folds": rows,
    }
    with open(output_prefix.with_suffix(".json"), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    print(f"completed_runs={len(rows)} missing={len(missing)}")
    for model_tag, model_summary in payload["models"].items():
        metrics = model_summary["primary_test_video_metrics"]
        f1 = metrics.get("macro_f1") or {}
        auc = metrics.get("macro_roc_auc") or {}
        low = model_summary["unknown_behavior"].get("patch_unknown_on_low_importance") or {}
        high = model_summary["unknown_behavior"].get("patch_unknown_on_high_importance") or {}
        print(
            f"{model_tag}: folds={model_summary['num_completed_folds']} "
            f"test_macro_f1={f1.get('mean')}?{f1.get('std')} "
            f"test_auc={auc.get('mean')}?{auc.get('std')} "
            f"low_unknown={low.get('mean')} high_unknown={high.get('mean')}"
        )


if __name__ == "__main__":
    main()
