import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect 8-class unknown relaxed patch sweep results.")
    parser.add_argument("--results-dir", default="results/patch_unknown_relaxed")
    parser.add_argument("--output", default="results/patch_unknown_relaxed_summary.csv")
    args = parser.parse_args()
    rows = []
    results_dir = Path(args.results_dir)
    for summary_path in results_dir.glob("**/summary.json"):
        with open(summary_path, encoding="utf-8") as handle:
            summary = json.load(handle)
        with open(summary_path.parent / "config.json", encoding="utf-8") as handle:
            config = json.load(handle)
        rows.append(
            {
                "run": str(summary_path.parent.relative_to(results_dir)),
                "best_epoch": summary["best_epoch"],
                "validation_frame_accuracy": summary["validation"]["frame"]["accuracy"],
                "validation_frame_macro_f1": summary["validation"]["frame"]["macro_f1"],
                "validation_video_accuracy": summary["validation"]["video"]["accuracy"],
                "validation_video_balanced_accuracy": summary["validation"]["video"]["balanced_accuracy"],
                "validation_video_macro_f1": summary["validation"]["video"]["macro_f1"],
                "validity_layers": config["validity_layers"],
                "include_final_in_validity": config["include_final_in_validity"],
                "use_unknown_class": config["use_unknown_class"],
                "patch_relaxed_loss_weight": config["patch_relaxed_loss_weight"],
                "patch_relaxed_alpha": config["patch_relaxed_alpha"],
                "patch_relaxed_importance_mode": config["patch_relaxed_importance_mode"],
                "patch_relaxed_mode": config.get("patch_relaxed_mode", "mixed"),
                "binary_loss_weight": config["binary_loss_weight"],
                "smooth_loss_weight": config["smooth_loss_weight"],
                "position_loss_weight": config["position_loss_weight"],
                "fov_loss_weight": config["fov_loss_weight"],
                "fov_coverage_loss_weight": config["fov_coverage_loss_weight"],
                "target_valid_coverage": config["target_valid_coverage"],
                **summary["validation_model_statistics"],
            }
        )
    rows.sort(
        key=lambda row: (
            row["validation_video_macro_f1"],
            row["validation_video_balanced_accuracy"],
            row["validation_frame_macro_f1"],
        ),
        reverse=True,
    )
    if not rows:
        raise FileNotFoundError(f"No completed runs found beneath {results_dir}")
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(output)


if __name__ == "__main__":
    main()
