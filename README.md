# Otoscope Frame and Video Classification

This project trains frame classifiers and averages frame softmax probabilities for video-level prediction.

## Compared Models

| Model | Initialization |
|---|---|
| ResNet50 | scratch |
| ResNet50 | ImageNet |
| ViT-B/16 | scratch |
| ViT-B/16 | ImageNet |
| DINOv2 ViT-B/14 | DINOv2 |

DINOv2 uses ViT-B/14 because that is the corresponding official DINOv2 architecture.

## Data Behavior

- Only videos with exactly one active label are used.
- A fixed, class-stratified 10% of training videos is used for validation.
- Training samples a fixed number of frames per video each epoch to limit long-video bias.
- Validation and test use every listed frame.
- Video probabilities are the mean of all frame softmax probabilities.
- LR sweeps select learning rates using validation video macro-F1 and never evaluate test data.

## Environment

The existing HPC environment is suitable:

```bash
CONDA=/isilon/datalake/cialab/scratch/cialab/Hao/miniconda3/bin/conda
$CONDA run -n OtoClassification python -c "import torch, torchvision, sklearn"
```

The first ImageNet or DINOv2 run may download pretrained weights. DINOv2 is loaded from the official
`facebookresearch/dinov2` torch hub repository.

## Create The Fixed Split

Run once. Every experiment should reuse this file.

```bash
$CONDA run -n OtoClassification python create_split.py
```

## Learning-Rate Sweep

```bash
$CONDA run -n OtoClassification python lr_sweep.py \
  --model resnet50 \
  --initialization imagenet \
  --output-dir results/lr_sweeps/resnet50_imagenet
```

Run a Slurm sweep:

```bash
mkdir -p logs
sbatch --export=ALL,MODEL=resnet50,INIT=imagenet scripts/slurm_lr_sweep.sh
```

The ranked result is written to `sweep_summary.csv`. Repeat for:

```text
resnet50 / scratch
resnet50 / imagenet
vit_b_16 / scratch
vit_b_16 / imagenet
dinov2_vitb14 / dinov2
```

## Final Training And Evaluation

Use the best validation-selected LR from each sweep:

```bash
$CONDA run -n OtoClassification python train.py \
  --model resnet50 \
  --initialization imagenet \
  --lr 0.0001 \
  --output-dir results/final/resnet50_imagenet
```

Final training defaults are:

```text
frames_per_video = 32
batch_size = 64
maximum_epochs = 100
early_stopping_patience = 20
minimum_epochs_before_early_stopping = 30
warmup_epochs = 5
minimum_lr = initial_lr * 0.01
pretrained_backbone_freeze_epochs = 2
```

The first five epochs use linear LR warm-up. The remaining epochs use cosine decay while preserving the
backbone/head LR ratio. Validation video macro-F1 selects the checkpoint.

Or submit with Slurm:

```bash
sbatch --export=ALL,MODEL=resnet50,INIT=imagenet,LR=0.0001 scripts/slurm_train.sh
```

Each final run saves:

- `best.pt`: checkpoint selected by validation video macro-F1
- `validation_metrics.json` and `test_metrics.json`
- `validation_video_predictions.csv` and `test_video_predictions.csv`
- `history.csv` and `summary.json`

Collect the five final experiments:

```bash
$CONDA run -n OtoClassification python collect_results.py
```

## Standalone Evaluation

```bash
$CONDA run -n OtoClassification python evaluate.py \
  --checkpoint results/final/resnet50_imagenet/best.pt
```

## Model Attention Visualizations

Generate comparable explanations for all five trained models:

```bash
sbatch scripts/slurm_visualize.sh
```

The reference model selects one correct and one incorrect test video per available class. For every selected video,
the script chooses the highest-confidence, lowest-confidence, and video-representative frames.

- ResNet50: class-specific Grad-CAM from the final convolutional block.
- ViT-B/16 and DINOv2: class-specific token-gradient maps plus last-layer CLS-to-patch attention.
- Every model: per-frame probability timeline.

Outputs are written beneath `visualizations/pretrained_comparison/`, including individual explanations,
cross-model comparison montages, timelines, and `manifest.csv`.

## DINOv2 Frozen-Block Scan

Scan cumulative freezing from full fine-tuning (`freeze_0`) through strict linear probing (`freeze_12`):

```bash
sbatch scripts/slurm_dinov2_freeze_scan.sh
```

For `freeze_N`, patch embedding, CLS/position tokens, and the first `N` transformer blocks remain frozen.
`freeze_12` also freezes the final backbone LayerNorm, leaving only the classifier trainable. All scan tasks use
the same split, seed, LR, scheduler, frame sampling, and early-stopping protocol, and skip test evaluation.

After all array tasks complete:

```bash
$CONDA run -n OtoClassification python collect_freeze_scan.py
```

## DINOv2 Patch Aggregation Ablation

The patch aggregation experiment freezes the patch embedding, token embeddings, and first eight DINOv2
transformer blocks. Blocks 9-12, final LayerNorm, and the applicable classification, validity, and spatial
weight parameters are trained.

The first-stage comparison includes:

| Mode | Frame prediction |
|---|---|
| `cls_baseline` | CLS token |
| `patch_uniform` | Uniform mean of patch class probabilities |
| `patch_position` | Learnable position-weighted patch probabilities |
| `patch_validity` | Learnable position weights multiplied by a soft validity gate |
| `patch_main` | `patch_validity` plus a CLS auxiliary loss |

The main loss is `L_frame + 0.2 * L_cls + 0.1 * L_coverage`; terms that do not apply to a mode are zero.
Coverage targets a mean soft validity of 0.5. Patch probability aggregation is performed in log-space.
All modes use the fixed split, 32 sampled frames per training video per epoch, batch size 64, two head-only
warm-up epochs, LR warm-up plus cosine decay, and validation video macro-F1 checkpoint selection.

Run a GPU smoke test:

```bash
sbatch scripts/slurm_patch_smoke.sh
```

Submit all five validation-only experiments:

```bash
sbatch scripts/slurm_patch_ablation.sh
```

Collect completed results:

```bash
$CONDA run -n OtoClassification python collect_patch_ablation.py
```

Each run saves its best checkpoint, validation metrics and predictions, training history, model statistics,
and learned `position_weights.json` when applicable. Add `--evaluate-test` only after selecting the final
model using validation results.

## Patch C Second-Stage Constraints

Second-stage experiments use `patch_validity` without the CLS auxiliary loss. Constraints are added
cumulatively in this order:

1. `L_binary`: encourages validity values toward zero or one.
2. `L_smooth`: total-variation loss over the 16x16 validity grid.
3. `L_position`: KL divergence between learned spatial weights and a uniform distribution.
4. `L_patch`: detached effective-weighted patch classification loss.

Each constraint has an independent CLI weight:

```text
--binary-loss-weight
--smooth-loss-weight
--position-loss-weight
--patch-loss-weight
```

Sweep one new constraint at a time while exporting the previously selected weights. For example:

```bash
sbatch --export=ALL,STAGE=binary scripts/slurm_patch_stage2_sweep.sh

sbatch --export=ALL,STAGE=smooth,BINARY_WEIGHT=0.01 \
  scripts/slurm_patch_stage2_sweep.sh

sbatch --export=ALL,STAGE=position,BINARY_WEIGHT=0.01,SMOOTH_WEIGHT=0.01 \
  scripts/slurm_patch_stage2_sweep.sh

sbatch --export=ALL,STAGE=patch,BINARY_WEIGHT=0.01,SMOOTH_WEIGHT=0.01,POSITION_WEIGHT=0.01 \
  scripts/slurm_patch_stage2_sweep.sh
```

The sweep remains validation-only. Collect all completed second-stage runs with:

```bash
$CONDA run -n OtoClassification python collect_patch_stage2.py
```

## Unknown-v2 Dense Search And Wrong Test Video Review

The current interpretable unknown-v2 candidate is:

```text
relaxed_only_alpha_0p85_weight_0p85
```

It was selected from a dense relaxed-only sweep around `alpha=1.0`, `lambda=1.0` because it keeps patch unknown usage in an intermediate range instead of collapsing near 0 or 1.

Run the dense sweep:

```bash
sbatch scripts/slurm_patch_unknown_v2_dense_alpha_weight.sh
```

Collect the dense sweep:

```bash
$CONDA run -n OtoClassification python collect_patch_unknown_relaxed.py \
  --results-dir results/patch_unknown_v2_dense/with_final_l8_t0p20_w0p20 \
  --output results/patch_unknown_v2_dense_summary.csv
```

Evaluate a trained patch checkpoint on the held-out test split without retraining:

```bash
$CONDA run -n OtoClassification python evaluate_patch_checkpoint.py \
  --run-dir results/patch_unknown_v2_dense/with_final_l8_t0p20_w0p20/relaxed_only_alpha_0p85_weight_0p85 \
  --split test
```

Generate a single-model visualization for the selected dense checkpoint:

```bash
sbatch scripts/slurm_unknown_v2_dense_0p85_0p85_visualization.sh
```

Generate per-frame videos for every wrongly predicted test video. First build the manifest from `test_video_predictions.csv`:

```bash
$CONDA run -n OtoClassification python visualize_wrong_test_videos.py create-manifest
```

Then submit the Slurm array. One array task renders one wrong video, and `%20` caps concurrency at 20 videos:

```bash
sbatch --array=0-163%20 scripts/slurm_wrong_test_video_visualization.sh
```

The wrong-video outputs are grouped by true class name under:

```text
analysis/test_wrong_videos_unknown_v2_dense_a0p85_w0p85/
```

See `EXPERIMENT_README.md` for the dense-search validation table, test metrics, per-class test accuracy, and Slurm job notes.
