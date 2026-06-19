import csv
from pathlib import Path


def read_rows(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def as_float(row: dict, key: str) -> float:
    return float(row[key])


def run_key(row: dict) -> tuple[str, bool]:
    return row["validity_layers"], row["include_final_in_validity"] == "True"


def main() -> None:
    no_fov = read_rows("results/patch_gate_layers_summary.csv")
    with_fov = read_rows("results/patch_gate_layers_fov_summary.csv")
    no_by_key = {run_key(row): row for row in no_fov}
    fov_by_key = {run_key(row): row for row in with_fov}
    rows = []
    for key, no_row in no_by_key.items():
        fov_row = fov_by_key[key]
        rows.append(
            {
                "validity_layers": key[0],
                "include_final": key[1],
                "no_fov_run": no_row["run"],
                "no_fov_video_accuracy": as_float(no_row, "validation_video_accuracy"),
                "no_fov_video_macro_f1": as_float(no_row, "validation_video_macro_f1"),
                "no_fov_video_balanced_accuracy": as_float(no_row, "validation_video_balanced_accuracy"),
                "no_fov_frame_accuracy": as_float(no_row, "validation_frame_accuracy"),
                "no_fov_frame_macro_f1": as_float(no_row, "validation_frame_macro_f1"),
                "with_fov_run": fov_row["run"],
                "with_fov_video_accuracy": as_float(fov_row, "validation_video_accuracy"),
                "with_fov_video_macro_f1": as_float(fov_row, "validation_video_macro_f1"),
                "with_fov_video_balanced_accuracy": as_float(fov_row, "validation_video_balanced_accuracy"),
                "with_fov_frame_accuracy": as_float(fov_row, "validation_frame_accuracy"),
                "with_fov_frame_macro_f1": as_float(fov_row, "validation_frame_macro_f1"),
                "delta_video_macro_f1": as_float(fov_row, "validation_video_macro_f1")
                - as_float(no_row, "validation_video_macro_f1"),
                "with_fov_validity_on_invalid": as_float(fov_row, "fov_validity_on_invalid"),
                "with_fov_effective_weight_on_invalid": as_float(fov_row, "fov_effective_weight_on_invalid"),
                "with_fov_effective_weight_on_valid": as_float(fov_row, "fov_effective_weight_on_valid"),
            }
        )
    rows.sort(key=lambda row: row["with_fov_video_macro_f1"], reverse=True)
    output = Path("results/patch_gate_layers_comparison_summary.csv")
    with open(output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"no_fov_count={len(no_fov)}")
    print(f"with_fov_count={len(with_fov)}")
    print(
        "best_no_fov="
        f"{no_fov[0]['run']} layers={no_fov[0]['validity_layers']} "
        f"include_final={no_fov[0]['include_final_in_validity']} "
        f"video_macro_f1={float(no_fov[0]['validation_video_macro_f1']):.4f}"
    )
    print(
        "best_with_fov="
        f"{with_fov[0]['run']} layers={with_fov[0]['validity_layers']} "
        f"include_final={with_fov[0]['include_final_in_validity']} "
        f"video_macro_f1={float(with_fov[0]['validation_video_macro_f1']):.4f}"
    )
    print("\nTop by with-FoV video Macro-F1")
    for row in rows[:10]:
        print(
            f"{row['validity_layers']:9s} final={str(row['include_final']):5s} "
            f"no={row['no_fov_video_macro_f1']:.4f} "
            f"fov={row['with_fov_video_macro_f1']:.4f} "
            f"delta={row['delta_video_macro_f1']:+.4f} "
            f"fov_acc={row['with_fov_video_accuracy']:.4f} "
            f"frame_acc={row['with_fov_frame_accuracy']:.4f} "
            f"fov_bal={row['with_fov_video_balanced_accuracy']:.4f} "
            f"invalid_w={row['with_fov_effective_weight_on_invalid']:.4f}"
        )
    print("\nLargest FoV gains")
    for row in sorted(rows, key=lambda item: item["delta_video_macro_f1"], reverse=True)[:8]:
        print(
            f"{row['validity_layers']:9s} final={str(row['include_final']):5s} "
            f"delta={row['delta_video_macro_f1']:+.4f} "
            f"no={row['no_fov_video_macro_f1']:.4f} "
            f"fov={row['with_fov_video_macro_f1']:.4f}"
        )
    print("\nLargest FoV drops")
    for row in sorted(rows, key=lambda item: item["delta_video_macro_f1"])[:8]:
        print(
            f"{row['validity_layers']:9s} final={str(row['include_final']):5s} "
            f"delta={row['delta_video_macro_f1']:+.4f} "
            f"no={row['no_fov_video_macro_f1']:.4f} "
            f"fov={row['with_fov_video_macro_f1']:.4f}"
        )
    print(output)


if __name__ == "__main__":
    main()
