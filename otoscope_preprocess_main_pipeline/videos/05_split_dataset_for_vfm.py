import copy
import json
import sys
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
if str(PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(PIPELINE_ROOT))

from config import (
    LEGACY_ML_DATASET_JSON,
    ML_DATASET_ALL_FRAME_JSON,
    VFM_EXCLUDE_LABEL_NAMES,
    VFM_SPLIT_SEED,
    VFM_SPLIT_TEST_SIZE,
    VFM_TEST_DATASET_JSON,
    VFM_TRAIN_DATASET_JSON,
    ensure_output_dirs,
)


AGE_BINS = ["0-4", "4-12", "12+"]


def age_to_bin(age):
    if age is None:
        return "12+"
    try:
        age = float(age)
    except Exception:
        return "12+"

    if age < 0:
        return "12+"
    if age < 4:
        return "0-4"
    if age < 12:
        return "4-12"
    return "12+"


def bin_to_onehot(bin_name):
    vec = [0, 0, 0]
    vec[AGE_BINS.index(bin_name)] = 1
    return vec


def build_video_groups(samples):
    groups = OrderedDict()
    for sample in samples:
        groups.setdefault(sample["video_ID"], []).append(sample)
    return groups


def group_stratification_row(group_samples):
    label_vec = np.zeros(len(group_samples[0]["labels"]), dtype=int)
    age_counter = Counter()
    for sample in group_samples:
        label_vec = np.maximum(label_vec, np.array(sample["labels"], dtype=int))
        age_counter[age_to_bin(sample.get("age", None))] += 1
    age_bin = age_counter.most_common(1)[0][0]
    age_vec = np.array(bin_to_onehot(age_bin), dtype=int)
    return np.concatenate([label_vec, age_vec], axis=0)


def resolve_input_json():
    if ML_DATASET_ALL_FRAME_JSON.exists():
        return ML_DATASET_ALL_FRAME_JSON
    if LEGACY_ML_DATASET_JSON.exists():
        return LEGACY_ML_DATASET_JSON
    raise FileNotFoundError(
        "No dataset JSON found. Expected either "
        f"{ML_DATASET_ALL_FRAME_JSON} or {LEGACY_ML_DATASET_JSON}."
    )


def summarize_distribution(samples, label_list, split_name):
    n = len(samples)
    age_counter = Counter()
    label_counter = Counter()
    joint_counter = Counter()
    num_no_label = 0
    num_single_label = 0
    num_multi_label = 0

    for sample in samples:
        age_bin = age_to_bin(sample.get("age", None))
        age_counter[age_bin] += 1

        labels = [int(x) for x in sample["labels"]]
        pos_names = [label_list[i] for i, value in enumerate(labels) if value == 1]
        for name in pos_names:
            label_counter[name] += 1
        joint_counter[(age_bin, tuple(pos_names))] += 1

        label_count = sum(labels)
        if label_count == 0:
            num_no_label += 1
        elif label_count == 1:
            num_single_label += 1
        else:
            num_multi_label += 1

    print("=" * 80)
    print(split_name)
    print(f"Total samples: {n}")
    print("Age distribution:")
    for name in AGE_BINS:
        count = age_counter[name]
        print(f"  {name:>4}: {count:4d} ({count / max(n, 1):.2%})")
    print("Label distribution:")
    for name in label_list:
        count = label_counter[name]
        print(f"  {name:>16}: {count:4d} ({count / max(n, 1):.2%})")
    print("Sample type:")
    print(f"  no-label    : {num_no_label}")
    print(f"  single-label: {num_single_label}")
    print(f"  multi-label : {num_multi_label}")

    joint_counter_top = []
    for (age_bin, pos_names), count in joint_counter.most_common(20):
        joint_counter_top.append(
            {
                "age_bin": age_bin,
                "labels": list(pos_names),
                "count": int(count),
            }
        )

    return {
        "n": int(n),
        "age_counter": {k: int(v) for k, v in age_counter.items()},
        "label_counter": {k: int(v) for k, v in label_counter.items()},
        "num_no_label": int(num_no_label),
        "num_single_label": int(num_single_label),
        "num_multi_label": int(num_multi_label),
        "joint_counter_top": joint_counter_top,
    }


def main():
    ensure_output_dirs()
    input_json = resolve_input_json()

    with open(input_json, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    original_label_list = data["label_list"]
    samples = data["samples"]

    keep_indices = [
        index
        for index, name in enumerate(original_label_list)
        if name not in VFM_EXCLUDE_LABEL_NAMES
    ]
    label_list = [original_label_list[index] for index in keep_indices]

    filtered_samples = []
    for sample in samples:
        sample_out = copy.deepcopy(sample)
        old_labels = sample_out["labels"]
        sample_out["labels"] = [int(old_labels[index]) for index in keep_indices]
        filtered_samples.append(sample_out)

    video_groups = build_video_groups(filtered_samples)
    video_ids = list(video_groups.keys())
    y_rows = [group_stratification_row(video_groups[video_id]) for video_id in video_ids]

    y = np.stack(y_rows, axis=0)
    x_idx = np.arange(len(video_ids)).reshape(-1, 1)
    splitter = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=VFM_SPLIT_TEST_SIZE,
        random_state=VFM_SPLIT_SEED,
    )
    train_idx, test_idx = next(splitter.split(x_idx, y))

    train_video_ids = {video_ids[index] for index in train_idx.tolist()}
    test_video_ids = {video_ids[index] for index in test_idx.tolist()}
    train_samples = [
        sample for sample in filtered_samples if sample["video_ID"] in train_video_ids
    ]
    test_samples = [
        sample for sample in filtered_samples if sample["video_ID"] in test_video_ids
    ]

    split_info = {
        "method": "Video-level MultilabelStratifiedShuffleSplit on [labels + age_bin]",
        "test_size": VFM_SPLIT_TEST_SIZE,
        "train_size": 1.0 - VFM_SPLIT_TEST_SIZE,
        "seed": VFM_SPLIT_SEED,
        "age_bins": AGE_BINS,
        "null_age_as": "12+",
        "excluded_labels": sorted(VFM_EXCLUDE_LABEL_NAMES),
        "input_json": str(input_json),
        "num_unique_videos": len(video_ids),
    }

    full_stats = summarize_distribution(filtered_samples, label_list, "FULL DATASET")
    train_stats = summarize_distribution(train_samples, label_list, "TRAIN DATASET")
    test_stats = summarize_distribution(test_samples, label_list, "TEST DATASET")

    train_out = {
        "label_list": label_list,
        "split_info": split_info,
        "stats": train_stats,
        "samples": train_samples,
    }
    test_out = {
        "label_list": label_list,
        "split_info": split_info,
        "stats": test_stats,
        "samples": test_samples,
    }

    with open(VFM_TRAIN_DATASET_JSON, "w", encoding="utf-8") as handle:
        json.dump(train_out, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    with open(VFM_TEST_DATASET_JSON, "w", encoding="utf-8") as handle:
        json.dump(test_out, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print("=" * 80)
    print(f"Input dataset: {input_json}")
    print(f"Saved train json: {VFM_TRAIN_DATASET_JSON}")
    print(f"Saved test  json: {VFM_TEST_DATASET_JSON}")
    print(f"Train samples: {len(train_samples)}")
    print(f"Test  samples: {len(test_samples)}")
    print(f"VFM labeled train samples: {train_stats['num_single_label']}")
    print(f"VFM labeled test samples : {test_stats['num_single_label']}")


if __name__ == "__main__":
    main()