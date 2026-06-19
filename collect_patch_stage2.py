import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect completed second-stage Patch C experiments.")
    parser.add_argument("--results-dir", default="results/patch_stage2")
    parser.add_argument("--output", default="results/patch_stage2_summary.csv")
    args = parser.parse_args()
    rows = []
    for summary_path in Path(args.results_dir).glob("**/summary.json"):
        with open(summary_path, encoding="utf-8") as handle:
            summary = json.load(handle)
        with open(summary_path.parent / "config.json", encoding="utf-8") as handle:
            config = json.load(handle)
        rows.append(
            {
                "run": str(summary_path.parent.relative_to(args.results_dir)),
                "best_epoch": summary["best_epoch"],
                "validation_frame_accuracy": summary["validation"]["frame"]["accuracy"],
                "validation_frame_macro_f1": summary["validation"]["frame"]["macro_f1"],
                "validation_video_accuracy": summary["validation"]["video"]["accuracy"],
                "validation_video_balanced_accuracy": summary["validation"]["video"]["balanced_accuracy"],
                "validation_video_macro_f1": summary["validation"]["video"]["macro_f1"],
                "binary_loss_weight": config["binary_loss_weight"],
                "smooth_loss_weight": config["smooth_loss_weight"],
                "position_loss_weight": config["position_loss_weight"],
                "patch_loss_weight": config["patch_loss_weight"],
                **summary["validation_model_statistics"],
            }
        )
    rows.sort(key=lambda row: row["validation_video_macro_f1"], reverse=True)
    if not rows:
        raise FileNotFoundError(f"No completed runs found beneath {args.results_dir}")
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
