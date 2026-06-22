import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from otoscope_vfm.data import FrameDataset, build_transform, load_json, samples_for_ids
from otoscope_vfm.metrics import aggregate_predictions
from otoscope_vfm.models import build_model


def main() -> None:
    train_data = load_json("train_dataset_7_class.json")
    split = load_json("splits/train_validation_seed42.json")
    samples = samples_for_ids(train_data, split["train_video_ids"])[:2]
    dataset = FrameDataset(samples, build_transform(False), frames_per_video=1)
    images, targets, video_ids, _ = next(iter(DataLoader(dataset, batch_size=2)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images, targets = images.to(device), targets.to(device)
    for model_name in ("resnet50", "vit_b_16"):
        model = build_model(model_name, "scratch", len(train_data["label_list"])).to(device)
        logits = model(images)
        loss = nn.CrossEntropyLoss()(logits, targets)
        loss.backward()
        metrics, rows = aggregate_predictions(
            targets.cpu().tolist(),
            logits.softmax(dim=1).detach().cpu().tolist(),
            list(video_ids),
        )
        assert logits.shape == (2, 7)
        assert len(rows) == 2
        print(model_name, "ok", "loss", float(loss), "video_accuracy", metrics["video"]["accuracy"])
        del model
    print("SMOKE_TEST_OK", "device", device)


if __name__ == "__main__":
    main()

