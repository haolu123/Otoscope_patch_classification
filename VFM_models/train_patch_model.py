import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from otoscope_vfm.patch_models import PATCH_MODES
from otoscope_vfm.patch_training import PatchTrainConfig, run_patch_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DINOv2 patch aggregation ablations.")
    parser.add_argument("--mode", choices=PATCH_MODES, required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--train-json", default="train_dataset_7_class.json")
    parser.add_argument("--test-json", default="test_dataset_7_class.json")
    parser.add_argument("--split-json", default="splits/train_validation_seed42.json")
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--frames-per-video", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--frozen-backbone-blocks", type=int, default=8)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=2)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--minimum-epochs", type=int, default=30)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--cls-loss-weight", type=float, default=0.2)
    parser.add_argument("--coverage-loss-weight", type=float, default=0.1)
    parser.add_argument("--target-coverage", type=float, default=0.5)
    parser.add_argument("--binary-loss-weight", type=float, default=0.0)
    parser.add_argument("--smooth-loss-weight", type=float, default=0.0)
    parser.add_argument("--position-loss-weight", type=float, default=0.0)
    parser.add_argument("--patch-loss-weight", type=float, default=0.0)
    parser.add_argument("--fov-loss-weight", type=float, default=0.0)
    parser.add_argument("--fov-coverage-loss-weight", type=float, default=0.0)
    parser.add_argument("--target-valid-coverage", type=float, default=0.3)
    parser.add_argument("--use-unknown-class", action="store_true")
    parser.add_argument("--patch-relaxed-loss-weight", type=float, default=0.0)
    parser.add_argument("--patch-relaxed-alpha", type=float, default=0.2)
    parser.add_argument(
        "--patch-relaxed-importance-mode",
        choices=["effective_weight", "validity"],
        default="effective_weight",
    )
    parser.add_argument(
        "--patch-relaxed-mode",
        choices=["mixed", "relaxed_only", "unknown_hint"],
        default="mixed",
    )
    parser.add_argument("--unknown-budget-loss-weight", type=float, default=0.0)
    parser.add_argument("--unknown-budget-lower", type=float, default=0.0)
    parser.add_argument("--unknown-budget-upper", type=float, default=1.0)
    parser.add_argument("--fov-mask-variant", choices=["none", "black_only", "black_bright"], default="none")
    parser.add_argument("--validity-layers", default="")
    parser.add_argument("--include-final-in-validity", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--evaluate-test", action="store_true")
    args = parser.parse_args()
    config = PatchTrainConfig(
        mode=args.mode, train_json=args.train_json, test_json=args.test_json, split_json=args.split_json,
        output_dir=args.output_dir, backbone_lr=args.backbone_lr, head_lr=args.head_lr, epochs=args.epochs,
        batch_size=args.batch_size, frames_per_video=args.frames_per_video, workers=args.workers,
        frozen_backbone_blocks=args.frozen_backbone_blocks, freeze_backbone_epochs=args.freeze_backbone_epochs,
        patience=args.patience, minimum_epochs=args.minimum_epochs, warmup_epochs=args.warmup_epochs,
        cls_loss_weight=args.cls_loss_weight, coverage_loss_weight=args.coverage_loss_weight,
        target_coverage=args.target_coverage, binary_loss_weight=args.binary_loss_weight,
        smooth_loss_weight=args.smooth_loss_weight, position_loss_weight=args.position_loss_weight,
        patch_loss_weight=args.patch_loss_weight, fov_loss_weight=args.fov_loss_weight,
        fov_coverage_loss_weight=args.fov_coverage_loss_weight,
        target_valid_coverage=args.target_valid_coverage,
        use_unknown_class=args.use_unknown_class,
        patch_relaxed_loss_weight=args.patch_relaxed_loss_weight,
        patch_relaxed_alpha=args.patch_relaxed_alpha,
        patch_relaxed_importance_mode=args.patch_relaxed_importance_mode,
        patch_relaxed_mode=args.patch_relaxed_mode,
        unknown_budget_loss_weight=args.unknown_budget_loss_weight,
        unknown_budget_lower=args.unknown_budget_lower,
        unknown_budget_upper=args.unknown_budget_upper,
        fov_mask_variant=args.fov_mask_variant, validity_layers=args.validity_layers,
        include_final_in_validity=args.include_final_in_validity, seed=args.seed, amp=not args.no_amp,
    )
    run_patch_training(config, evaluate_test=args.evaluate_test)


if __name__ == "__main__":
    main()
