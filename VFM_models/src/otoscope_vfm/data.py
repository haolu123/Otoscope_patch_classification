from __future__ import annotations

import json
import random
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Iterable

import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms


def load_json(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def labeled_samples(dataset: dict) -> list[dict]:
    return [sample for sample in dataset["samples"] if sum(sample["labels"]) == 1]


def label_index(sample: dict) -> int:
    return sample["labels"].index(1)


def create_video_split(
    train_json: str | Path,
    output_path: str | Path,
    val_fraction: float = 0.1,
    seed: int = 42,
) -> dict:
    dataset = load_json(train_json)
    samples = labeled_samples(dataset)
    video_labels = OrderedDict()
    conflicting_labeled_video_ids = set()
    for sample in samples:
        video_id = sample["video_ID"]
        sample_label = label_index(sample)
        if video_id in video_labels:
            if video_labels[video_id] != sample_label:
                conflicting_labeled_video_ids.add(video_id)
            continue
        video_labels[video_id] = sample_label
    ids = list(video_labels.keys())
    labels = list(video_labels.values())
    train_ids, val_ids = train_test_split(
        ids,
        test_size=val_fraction,
        random_state=seed,
        stratify=labels,
    )
    split = {
        "seed": seed,
        "val_fraction": val_fraction,
        "label_list": dataset["label_list"],
        "excluded_unlabeled_video_ids": sorted(
            {sample["video_ID"] for sample in dataset["samples"] if sum(sample["labels"]) != 1}
        ),
        "conflicting_labeled_video_ids": sorted(conflicting_labeled_video_ids),
        "train_video_ids": sorted(train_ids),
        "validation_video_ids": sorted(val_ids),
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(split, handle, indent=2)
        handle.write("\n")
    return split


def samples_for_ids(dataset: dict, video_ids: Iterable[str]) -> list[dict]:
    video_ids = set(video_ids)
    return [sample for sample in labeled_samples(dataset) if sample["video_ID"] in video_ids]


def class_weights(samples: list[dict], num_classes: int) -> torch.Tensor:
    counts = Counter(label_index(sample) for sample in samples)
    total = len(samples)
    weights = [total / (num_classes * counts[index]) for index in range(num_classes)]
    return torch.tensor(weights, dtype=torch.float32)


def build_transform(train: bool, image_size: int = 224) -> transforms.Compose:
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )


class FrameDataset(Dataset):
    def __init__(
        self,
        samples: list[dict],
        transform: transforms.Compose,
        frames_per_video: int | None = None,
        seed: int = 42,
    ) -> None:
        self.samples = samples
        self.transform = transform
        self.frames_per_video = frames_per_video
        self.seed = seed
        self.records: list[tuple[str, int, str]] = []
        self.resample(0)

    def resample(self, epoch: int) -> None:
        rng = random.Random(self.seed + epoch)
        records = []
        for sample in self.samples:
            paths = sample["hq_img_paths"]
            if self.frames_per_video is not None and len(paths) > self.frames_per_video:
                paths = rng.sample(paths, self.frames_per_video)
            records.extend((path, label_index(sample), sample["video_ID"]) for path in paths)
        rng.shuffle(records)
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str, str]:
        path, target, video_id = self.records[index]
        with Image.open(path) as image:
            image = self.transform(image.convert("RGB"))
        return image, target, video_id, path


def fov_invalid_mask(
    image: Image.Image,
    image_size: int = 224,
    grid_size: int = 16,
    include_bright: bool = False,
    black_threshold: float = 0.08,
    texture_threshold: float = 0.05,
    bright_threshold: float = 0.92,
    bright_texture_threshold: float = 0.04,
) -> torch.Tensor:
    image = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
    array = torch.ByteTensor(torch.ByteStorage.from_buffer(image.tobytes())).float()
    array = array.reshape(image_size, image_size, 3) / 255.0
    intensity = array.mean(dim=2)
    patch_size = image_size // grid_size
    rows = []
    for row in range(grid_size):
        for col in range(grid_size):
            patch = intensity[
                row * patch_size : (row + 1) * patch_size,
                col * patch_size : (col + 1) * patch_size,
            ]
            mean_intensity = patch.mean()
            std_intensity = patch.std(unbiased=False)
            black_invalid = (mean_intensity < black_threshold) & (std_intensity < texture_threshold)
            bright_invalid = (mean_intensity > bright_threshold) & (std_intensity < bright_texture_threshold)
            invalid = black_invalid | bright_invalid if include_bright else black_invalid
            rows.append(invalid.float())
    return torch.stack(rows)


class FoVFrameDataset(FrameDataset):
    def __init__(
        self,
        samples: list[dict],
        transform: transforms.Compose,
        frames_per_video: int | None = None,
        seed: int = 42,
        include_bright: bool = False,
        image_size: int = 224,
        grid_size: int = 16,
    ) -> None:
        super().__init__(samples, transform, frames_per_video, seed)
        self.include_bright = include_bright
        self.image_size = image_size
        self.grid_size = grid_size

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str, str, torch.Tensor]:
        path, target, video_id = self.records[index]
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            mask = fov_invalid_mask(
                rgb,
                image_size=self.image_size,
                grid_size=self.grid_size,
                include_bright=self.include_bright,
            )
            tensor = self.transform(rgb)
        return tensor, target, video_id, path, mask
