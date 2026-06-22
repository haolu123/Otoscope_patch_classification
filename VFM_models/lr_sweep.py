import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from otoscope_vfm.training import TrainConfig, run_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Short validation-only learning-rate sweep.")
    parser.add_argument("--model", choices=["resnet50", "vit_b_16", "dinov2_vitb14"], required=True)
    parser.add_argument("--initialization", choices=["scratch", "imagenet", "dinov2"], required=True)
    parser.add_argument("--lrs", type=float, nargs="+", default=[1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3])
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--train-json", default="train_dataset_7_class.json")
    parser.add_argument("--test-json", default="test_dataset_7_class.json")
    parser.add_argument("--split-json", default="splits/train_validation_seed42.json")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--frames-per-video", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--head-lr-multiplier", type=float)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    head_lr_multiplier = args.head_lr_multiplier
    if head_lr_multiplier is None:
        head_lr_multiplier = 1.0 if args.initialization == "scratch" else 10.0
    rows = []
    for lr in args.lrs:
        run_dir = output_dir / f"lr_{lr:g}"
        result = run_training(
            TrainConfig(
                model=args.model,
                initialization=args.initialization,
                train_json=args.train_json,
                test_json=args.test_json,
                split_json=args.split_json,
                output_dir=str(run_dir),
                learning_rate=lr,
                head_lr_multiplier=head_lr_multiplier,
                epochs=args.epochs,
                batch_size=args.batch_size,
                frames_per_video=args.frames_per_video,
                workers=args.workers,
                freeze_backbone_epochs=args.freeze_backbone_epochs,
                patience=args.epochs,
                minimum_epochs=0,
                warmup_epochs=0,
                minimum_lr_ratio=0.0,
                seed=args.seed,
            ),
            evaluate_test=False,
        )
        rows.append(
            {
                "lr": lr,
                "best_epoch": result["best_epoch"],
                "validation_frame_accuracy": result["validation"]["frame"]["accuracy"],
                "validation_video_accuracy": result["validation"]["video"]["accuracy"],
                "validation_video_macro_f1": result["validation"]["video"]["macro_f1"],
            }
        )
    rows.sort(key=lambda row: row["validation_video_macro_f1"], reverse=True)
    with open(output_dir / "sweep_summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"best_lr={rows[0]['lr']} validation_video_macro_f1={rows[0]['validation_video_macro_f1']}")


if __name__ == "__main__":
    main()
