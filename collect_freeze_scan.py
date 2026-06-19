import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect DINOv2 frozen-block scan results.")
    parser.add_argument("--results-dir", default="results/dinov2_freeze_scan")
    parser.add_argument("--output", default="results/dinov2_freeze_scan_summary.csv")
    args = parser.parse_args()
    rows = []
    for frozen_blocks in range(13):
        run_dir = Path(args.results_dir) / f"freeze_{frozen_blocks}"
        summary_path = run_dir / "summary.json"
        if not summary_path.exists():
            continue
        with open(summary_path, encoding="utf-8") as handle:
            summary = json.load(handle)
        with open(run_dir / "config.json", encoding="utf-8") as handle:
            config = json.load(handle)
        with open(run_dir / "history.csv", newline="", encoding="utf-8") as handle:
            history = list(csv.DictReader(handle))
        rows.append(
            {
                "frozen_blocks": frozen_blocks,
                "best_epoch": summary["best_epoch"],
                "epochs_completed": len(history),
                "validation_frame_accuracy": summary["validation"]["frame"]["accuracy"],
                "validation_video_accuracy": summary["validation"]["video"]["accuracy"],
                "validation_video_macro_f1": summary["validation"]["video"]["macro_f1"],
                "validation_video_balanced_accuracy": summary["validation"]["video"]["balanced_accuracy"],
                "mean_epoch_seconds": sum(float(row["epoch_seconds_including_validation"]) for row in history)
                / len(history),
                "learning_rate": config["learning_rate"],
            }
        )
    rows.sort(key=lambda row: row["validation_video_macro_f1"], reverse=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(output)


if __name__ == "__main__":
    main()

