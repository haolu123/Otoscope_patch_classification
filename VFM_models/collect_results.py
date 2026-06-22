import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect final experiment summaries into one CSV.")
    parser.add_argument("--results-dir", default="results/final")
    parser.add_argument("--output", default="results/final_comparison.csv")
    args = parser.parse_args()
    rows = []
    for path in sorted(Path(args.results_dir).glob("*/summary.json")):
        with open(path, encoding="utf-8") as handle:
            summary = json.load(handle)
        with open(path.parent / "config.json", encoding="utf-8") as handle:
            config = json.load(handle)
        rows.append(
            {
                "experiment": path.parent.name,
                "model": config["model"],
                "initialization": config["initialization"],
                "learning_rate": config["learning_rate"],
                "best_epoch": summary["best_epoch"],
                "validation_frame_accuracy": summary["validation"]["frame"]["accuracy"],
                "validation_video_accuracy": summary["validation"]["video"]["accuracy"],
                "test_frame_accuracy": summary["test"]["frame"]["accuracy"],
                "test_video_accuracy": summary["test"]["video"]["accuracy"],
            }
        )
    if not rows:
        raise SystemExit(f"No summary.json files found under {args.results_dir}")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(output)


if __name__ == "__main__":
    main()

