import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from otoscope_vfm.data import FrameDataset, build_transform, class_weights, labeled_samples, load_json, samples_for_ids
from otoscope_vfm.metrics import save_evaluation
from otoscope_vfm.models import configure_dinov2_frozen_blocks
from otoscope_vfm.patch_models import DinoV2PatchClassifier
from otoscope_vfm.patch_training import PatchTrainConfig, evaluate, make_loader, parse_validity_layers
from otoscope_vfm.training import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained patch checkpoint without retraining.")
    parser.add_argument("--run-dir", required=True, help="Directory containing config.json and best.pt.")
    parser.add_argument("--split", choices=["test", "validation"], default="test")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    with open(run_dir / "config.json", "r", encoding="utf-8") as handle:
        config = PatchTrainConfig(**json.load(handle))

    seed_everything(config.seed)
    train_data = load_json(config.train_json)
    test_data = load_json(config.test_json)
    split = load_json(config.split_json)
    labels = train_data["label_list"]
    model_num_classes = len(labels) + int(config.use_unknown_class)

    if args.split == "validation":
        samples = samples_for_ids(train_data, split["validation_video_ids"])
    else:
        samples = labeled_samples(test_data)

    loader = make_loader(
        FrameDataset(samples, build_transform(False, config.image_size)),
        config,
        False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DinoV2PatchClassifier(
        model_num_classes,
        config.mode,
        validity_layers=parse_validity_layers(config.validity_layers),
        include_final_in_validity=config.include_final_in_validity,
    ).to(device)
    configure_dinov2_frozen_blocks(model, config.frozen_backbone_blocks)

    checkpoint = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])

    train_samples = samples_for_ids(train_data, split["train_video_ids"])
    weights = class_weights(train_samples, len(labels))
    if config.use_unknown_class:
        weights = torch.cat([weights, weights.new_tensor([1.0])])
    weights = weights.to(device)

    losses, metrics, rows = evaluate(model, loader, device, weights, config)
    save_evaluation(run_dir, args.split, metrics, rows)

    summary_path = run_dir / "summary.json"
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as handle:
            summary = json.load(handle)
    else:
        summary = {"mode": config.mode, "config": asdict(config)}
    summary[args.split] = metrics
    summary[f"{args.split}_model_statistics"] = losses
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    print(json.dumps({"event": "evaluation_done", "run_dir": str(run_dir), "split": args.split}))
    print(json.dumps({"split": args.split, "metrics": metrics, "model_statistics": losses}, indent=2))


if __name__ == "__main__":
    main()
