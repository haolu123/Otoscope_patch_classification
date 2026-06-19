import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from otoscope_vfm.data import FrameDataset, build_transform, labeled_samples, load_json, samples_for_ids
from otoscope_vfm.metrics import save_evaluation
from otoscope_vfm.models import build_model
from otoscope_vfm.training import TrainConfig, evaluate, make_loader


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved checkpoint on validation and/or test data.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--splits", nargs="+", choices=["validation", "test"], default=["validation", "test"])
    parser.add_argument("--output-dir")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    config = TrainConfig(**checkpoint["config"])
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.workers is not None:
        config.workers = args.workers
    output_dir = Path(args.output_dir or Path(args.checkpoint).parent)
    model = build_model(config.model, config.initialization, len(checkpoint["labels"])).to(device)
    model.load_state_dict(checkpoint["model_state"])
    criterion = nn.CrossEntropyLoss()
    train_data = load_json(config.train_json)
    test_data = load_json(config.test_json)
    split = load_json(config.split_json)
    datasets = {
        "validation": FrameDataset(
            samples_for_ids(train_data, split["validation_video_ids"]),
            build_transform(False, config.image_size),
        ),
        "test": FrameDataset(labeled_samples(test_data), build_transform(False, config.image_size)),
    }
    summary = {}
    for split_name in args.splits:
        loader = make_loader(datasets[split_name], config, False)
        loss, metrics, rows = evaluate(model, loader, device, criterion)
        metrics["loss"] = loss
        save_evaluation(output_dir, split_name, metrics, rows)
        summary[split_name] = metrics
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

