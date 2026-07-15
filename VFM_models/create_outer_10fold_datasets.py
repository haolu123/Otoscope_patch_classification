from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from otoscope_vfm.data import create_video_split

AGE_BINS = ["0-4", "4-12", "12+"]
DEFAULT_INPUT = Path(__file__).resolve().parents[1] / "otoscope_preprocess_main_pipeline" / "outputs" / "datasets" / "ml_dataset.json"
DEFAULT_OUTPUT = Path("datasets") / "10fold_seed42"


def age_to_bin(age):
    if age is None:
        return "12+"
    try:
        value = float(age)
    except Exception:
        return "12+"
    if value < 0:
        return "12+"
    if value < 4:
        return "0-4"
    if value < 12:
        return "4-12"
    return "12+"


def bin_to_onehot(bin_name: str) -> list[int]:
    values = [0, 0, 0]
    values[AGE_BINS.index(bin_name)] = 1
    return values


def label_index(sample: dict) -> int | None:
    labels = [int(value) for value in sample["labels"]]
    if sum(labels) != 1:
        return None
    return labels.index(1)


def summarize(samples: list[dict], label_list: list[str]) -> dict:
    label_counter = Counter()
    age_counter = Counter()
    video_ids = {sample["video_ID"] for sample in samples}
    no_label = single_label = multi_label = 0
    for sample in samples:
        age_counter[age_to_bin(sample.get("age"))] += 1
        labels = [int(value) for value in sample["labels"]]
        label_count = sum(labels)
        if label_count == 0:
            no_label += 1
        elif label_count == 1:
            single_label += 1
        else:
            multi_label += 1
        for index, value in enumerate(labels):
            if value:
                label_counter[label_list[index]] += 1
    return {
        "n": len(samples),
        "num_unique_videos": len(video_ids),
        "age_counter": {name: int(age_counter[name]) for name in AGE_BINS},
        "label_counter": {name: int(label_counter[name]) for name in label_list},
        "num_no_label": int(no_label),
        "num_single_label": int(single_label),
        "num_multi_label": int(multi_label),
    }


def filter_labels(dataset: dict, excluded_labels: set[str]) -> tuple[list[str], list[dict]]:
    original_label_list = dataset["label_list"]
    keep_indices = [index for index, name in enumerate(original_label_list) if name not in excluded_labels]
    label_list = [original_label_list[index] for index in keep_indices]
    samples = []
    for sample in dataset["samples"]:
        sample_out = copy.deepcopy(sample)
        sample_out["labels"] = [int(sample["labels"][index]) for index in keep_indices]
        samples.append(sample_out)
    return label_list, samples


def build_video_groups(samples: list[dict]) -> OrderedDict[str, list[dict]]:
    groups: OrderedDict[str, list[dict]] = OrderedDict()
    for sample in samples:
        groups.setdefault(sample["video_ID"], []).append(sample)
    return groups


def group_stratification_row(group_samples: list[dict]) -> np.ndarray:
    label_vec = np.zeros(len(group_samples[0]["labels"]), dtype=int)
    age_counter = Counter()
    for sample in group_samples:
        label_vec = np.maximum(label_vec, np.asarray(sample["labels"], dtype=int))
        age_counter[age_to_bin(sample.get("age"))] += 1
    age_bin = age_counter.most_common(1)[0][0]
    return np.concatenate([label_vec, np.asarray(bin_to_onehot(age_bin), dtype=int)])


def labeled_video_conflicts(samples: list[dict]) -> list[str]:
    labels_by_video: dict[str, int] = {}
    conflicts = set()
    for sample in samples:
        index = label_index(sample)
        if index is None:
            continue
        video_id = sample["video_ID"]
        if video_id in labels_by_video and labels_by_video[video_id] != index:
            conflicts.add(video_id)
        else:
            labels_by_video[video_id] = index
    return sorted(conflicts)


def write_dataset(path: Path, label_list: list[str], samples: list[dict], split_info: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "label_list": label_list,
        "split_info": split_info,
        "stats": summarize(samples, label_list),
        "samples": samples,
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write(chr(10))


def verify_no_overlap(fold_root: Path) -> dict:
    train = json.loads((fold_root / "train_dataset_7_class.json").read_text())
    test = json.loads((fold_root / "test_dataset_7_class.json").read_text())
    split = json.loads((fold_root / "splits" / "train_validation_seed42.json").read_text())
    train_ids = {sample["video_ID"] for sample in train["samples"]}
    test_ids = {sample["video_ID"] for sample in test["samples"]}
    split_train = set(split["train_video_ids"])
    split_val = set(split["validation_video_ids"])
    return {
        "train_test_overlap": sorted(train_ids & test_ids),
        "train_validation_overlap": sorted(split_train & split_val),
        "split_ids_missing_from_train": sorted((split_train | split_val) - train_ids),
        "train_ids_not_in_supervised_split": sorted(train_ids - (split_train | split_val)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create video-level outer 10-fold datasets for VFM experiments.")
    parser.add_argument("--input-json", default=str(DEFAULT_INPUT))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--num-folds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--exclude-label", action="append", default=["cerumen"])
    args = parser.parse_args()

    input_json = Path(args.input_json)
    output_root = Path(args.output_root)
    with open(input_json, "r", encoding="utf-8") as handle:
        dataset = json.load(handle)

    excluded_labels = set(args.exclude_label or [])
    label_list, samples = filter_labels(dataset, excluded_labels)
    video_groups = build_video_groups(samples)
    video_ids = list(video_groups.keys())
    y = np.stack([group_stratification_row(video_groups[video_id]) for video_id in video_ids], axis=0)
    x = np.arange(len(video_ids))

    splitter = MultilabelStratifiedKFold(n_splits=args.num_folds, shuffle=True, random_state=args.seed)
    manifest = {
        "input_json": str(input_json),
        "output_root": str(output_root),
        "num_folds": args.num_folds,
        "seed": args.seed,
        "val_fraction": args.val_fraction,
        "label_list": label_list,
        "excluded_labels": sorted(excluded_labels),
        "num_samples": len(samples),
        "num_unique_videos": len(video_ids),
        "folds": [],
    }
    all_test_ids: list[str] = []

    for fold_index, (train_indices, test_indices) in enumerate(splitter.split(x, y)):
        fold_name = f"fold_{fold_index:02d}"
        fold_root = output_root / fold_name
        train_ids = {video_ids[index] for index in train_indices.tolist()}
        test_ids = {video_ids[index] for index in test_indices.tolist()}
        train_samples = [sample for sample in samples if sample["video_ID"] in train_ids]
        test_samples = [sample for sample in samples if sample["video_ID"] in test_ids]
        split_info = {
            "method": "outer video-level MultilabelStratifiedKFold on [labels + age_bin]",
            "input_json": str(input_json),
            "fold_index": fold_index,
            "num_folds": args.num_folds,
            "seed": args.seed,
            "val_fraction_within_outer_train": args.val_fraction,
            "age_bins": AGE_BINS,
            "null_age_as": "12+",
            "excluded_labels": sorted(excluded_labels),
        }
        write_dataset(fold_root / "train_dataset_7_class.json", label_list, train_samples, {**split_info, "split": "outer_train_val"})
        write_dataset(fold_root / "test_dataset_7_class.json", label_list, test_samples, {**split_info, "split": "outer_test"})
        create_video_split(
            fold_root / "train_dataset_7_class.json",
            fold_root / "splits" / "train_validation_seed42.json",
            args.val_fraction,
            args.seed,
        )
        overlap = verify_no_overlap(fold_root)
        if overlap["train_test_overlap"] or overlap["train_validation_overlap"] or overlap["split_ids_missing_from_train"]:
            raise RuntimeError(f"Overlap check failed for {fold_name}: {overlap}")
        all_test_ids.extend(sorted(test_ids))
        manifest["folds"].append(
            {
                "fold": fold_name,
                "train_json": str(fold_root / "train_dataset_7_class.json"),
                "test_json": str(fold_root / "test_dataset_7_class.json"),
                "split_json": str(fold_root / "splits" / "train_validation_seed42.json"),
                "train_samples": len(train_samples),
                "test_samples": len(test_samples),
                "train_unique_videos": len(train_ids),
                "test_unique_videos": len(test_ids),
                "train_stats": summarize(train_samples, label_list),
                "test_stats": summarize(test_samples, label_list),
                "conflicting_labeled_video_ids": labeled_video_conflicts(train_samples + test_samples),
                "overlap_check": overlap,
            }
        )
        print(f"{fold_name}: train_samples={len(train_samples)} test_samples={len(test_samples)} train_videos={len(train_ids)} test_videos={len(test_ids)}")

    counts = Counter(all_test_ids)
    bad_counts = {video_id: count for video_id, count in counts.items() if count != 1}
    if bad_counts or len(counts) != len(video_ids):
        raise RuntimeError(f"Outer fold coverage check failed: bad_counts={bad_counts}, covered={len(counts)}, total={len(video_ids)}")
    output_root.mkdir(parents=True, exist_ok=True)
    with open(output_root / "outer_10fold_manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
        handle.write(chr(10))
    print(f"Saved manifest: {output_root / 'outer_10fold_manifest.json'}")


if __name__ == "__main__":
    main()
