import csv
import json
from pathlib import Path


def main() -> None:
    rows = []
    for summary_path in Path("results/patch_fov_prior").glob("*/summary.json"):
        with open(summary_path, encoding="utf-8") as handle:
            summary = json.load(handle)
        with open(summary_path.parent / "config.json", encoding="utf-8") as handle:
            config = json.load(handle)
        rows.append(
            {
                "run": summary_path.parent.name,
                "best_epoch": summary["best_epoch"],
                "validation_frame_accuracy": summary["validation"]["frame"]["accuracy"],
                "validation_frame_macro_f1": summary["validation"]["frame"]["macro_f1"],
                "validation_video_accuracy": summary["validation"]["video"]["accuracy"],
                "validation_video_balanced_accuracy": summary["validation"]["video"]["balanced_accuracy"],
                "validation_video_macro_f1": summary["validation"]["video"]["macro_f1"],
                "fov_mask_variant": config["fov_mask_variant"],
                "fov_loss_weight": config["fov_loss_weight"],
                **summary["validation_model_statistics"],
            }
        )
    rows.sort(key=lambda row: row["validation_video_macro_f1"], reverse=True)
    if not rows:
        raise FileNotFoundError("No completed FoV prior runs found")
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    output = Path("results/patch_fov_prior_summary.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(output)


if __name__ == "__main__":
    main()
