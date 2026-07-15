# Otoscope Main Preprocessing Pipeline

This folder contains the simplified main preprocessing flow for otoscope labels and videos.

## Layout

- `config.py`: all paths, output locations, model paths, and dataset settings.
- `labels/01_build_base_annotations.py`: builds base annotations from 2019-2021, 2023-2024, and 2024-2025 Excel/video folders.
- `labels/02_apply_moberly_reviews.py`: applies Dr. Moberly review sheets and writes the cleaned label JSON.
- `videos/03_compute_frame_scores.py`: extracts 224x224 frames and computes frame-level eardrum/quality metrics.
- `videos/04_build_dataset_new_route.py`: builds the current new-route dataset from frame annotations.
- `videos/05_split_dataset_for_vfm.py`: writes VFM-compatible stratified train/test dataset JSON files.
- `models/`: required eardrum and quality models.
- `net/`: required ResNet module for eardrum inference.
- `outputs/`: generated JSON/CSV outputs.

The original copied scripts are kept as `*_legacy.py`; the numbered scripts are the runnable entry points.

## Run Order

```bash
bash scripts/run_01_build_base_annotations.sh
bash scripts/run_02_apply_moberly_reviews.sh
bash scripts/run_03_compute_frame_scores.sh
bash scripts/run_04_build_dataset.sh
bash scripts/run_05_split_dataset_for_vfm.sh
```

## Outputs

- `outputs/labels/updated_annotations.json`
- `outputs/labels/unmatched_labels.csv`
- `outputs/labels/updated_annotations_moberly.json`
- `outputs/labels/moberly_update_log.csv`
- `outputs/annotations/updated_annotations_with_frames.json`
- `outputs/datasets/ml_dataset_all_frame.json`
- `outputs/datasets/train_dataset_7_class.json`
- `outputs/datasets/test_dataset_7_class.json`

Extracted image frames are intentionally kept at the shared frame root configured in `config.py`, because they are large.

## Notes

The new dataset route uses `videos/04_build_dataset_new_route.py`. It currently keeps all extracted frames because `KEEP_ALL_FRAMES = True` in `config.py`. Set it to `False` to require consecutive high-eardrum-score frames.

The VFM split step excludes `cerumen`, preserves the remaining seven labels, and stratifies the train/test split on `[labels + age_bin]` using `VFM_SPLIT_TEST_SIZE` and `VFM_SPLIT_SEED` from `config.py`.

The Moberly review wrapper fixes the original agreement parsing bug where `Disagree` could be interpreted as `Agree`.
