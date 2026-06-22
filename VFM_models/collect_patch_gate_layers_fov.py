import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect completed gate-layer experiments with FoV prior.")
    parser.add_argument("--results-dir", default="results/patch_gate_layers_fov")
    parser.add_argument("--output", default="results/patch_gate_layers_fov_summary.csv")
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
                "fov_mask_variant": config["fov_mask_variant"],
                "fov_loss_weight": config["fov_loss_weight"],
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
