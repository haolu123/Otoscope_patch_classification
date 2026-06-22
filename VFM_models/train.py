import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from otoscope_vfm.training import TrainConfig, run_training


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Train an otoscope frame classifier and evaluate by frame/video.")
    result.add_argument("--model", choices=["resnet50", "vit_b_16", "dinov2_vitb14"], required=True)
    result.add_argument("--initialization", choices=["scratch", "imagenet", "dinov2"], required=True)
    result.add_argument("--train-json", default="train_dataset_7_class.json")
    result.add_argument("--test-json", default="test_dataset_7_class.json")
    result.add_argument("--split-json", default="splits/train_validation_seed42.json")
    result.add_argument("--output-dir", required=True)
    result.add_argument("--lr", type=float, required=True)
    result.add_argument("--head-lr-multiplier", type=float)
    result.add_argument("--epochs", type=int, default=100)
    result.add_argument("--batch-size", type=int, default=64)
    result.add_argument("--frames-per-video", type=int, default=32)
    result.add_argument("--workers", type=int, default=8)
    result.add_argument("--weight-decay", type=float, default=0.01)
    result.add_argument("--freeze-backbone-epochs", type=int, default=2)
    result.add_argument("--patience", type=int, default=20)
    result.add_argument("--minimum-epochs", type=int, default=30)
    result.add_argument("--warmup-epochs", type=int, default=5)
    result.add_argument("--minimum-lr-ratio", type=float, default=0.01)
    result.add_argument("--frozen-backbone-blocks", type=int, default=0)
    result.add_argument("--seed", type=int, default=42)
    result.add_argument("--no-amp", action="store_true")
    result.add_argument("--skip-test", action="store_true")
    return result


def main() -> None:
    args = parser().parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    head_lr_multiplier = args.head_lr_multiplier
    if head_lr_multiplier is None:
        head_lr_multiplier = 1.0 if args.initialization == "scratch" else 10.0
    config = TrainConfig(
        model=args.model,
        initialization=args.initialization,
        train_json=args.train_json,
        test_json=args.test_json,
        split_json=args.split_json,
        output_dir=args.output_dir,
        learning_rate=args.lr,
        head_lr_multiplier=head_lr_multiplier,
        epochs=args.epochs,
        batch_size=args.batch_size,
        frames_per_video=args.frames_per_video,
        workers=args.workers,
        weight_decay=args.weight_decay,
        freeze_backbone_epochs=args.freeze_backbone_epochs,
        patience=args.patience,
        minimum_epochs=args.minimum_epochs,
        warmup_epochs=args.warmup_epochs,
        minimum_lr_ratio=args.minimum_lr_ratio,
        frozen_backbone_blocks=args.frozen_backbone_blocks,
        seed=args.seed,
        amp=not args.no_amp,
    )
    run_training(config, evaluate_test=not args.skip_test)


if __name__ == "__main__":
    main()
