import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from otoscope_vfm.patch_models import PATCH_MODES


def main() -> None:
    rows = []
    for mode in PATCH_MODES:
        run_dir = Path("results/patch_ablation") / mode
        if not (run_dir / "summary.json").exists():
            continue
        with open(run_dir / "summary.json", encoding="utf-8") as handle:
            summary = json.load(handle)
        rows.append({
            "mode": mode,
            "best_epoch": summary["best_epoch"],
            "validation_frame_accuracy": summary["validation"]["frame"]["accuracy"],
            "validation_video_accuracy": summary["validation"]["video"]["accuracy"],
            "validation_video_macro_f1": summary["validation"]["video"]["macro_f1"],
            **summary["validation_model_statistics"],
        })
    rows.sort(key=lambda row: row["validation_video_macro_f1"], reverse=True)
    output = Path("results/patch_ablation_summary.csv")
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with open(output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(output)


if __name__ == "__main__":
    main()
