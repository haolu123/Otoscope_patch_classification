import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from otoscope_vfm.data import create_video_split


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a fixed stratified video-level train/validation split.")
    parser.add_argument("--train-json", default="train_dataset_7_class.json")
    parser.add_argument("--output", default="splits/train_validation_seed42.json")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    split = create_video_split(args.train_json, args.output, args.val_fraction, args.seed)
    print(f"train={len(split['train_video_ids'])} validation={len(split['validation_video_ids'])}")


if __name__ == "__main__":
    main()
