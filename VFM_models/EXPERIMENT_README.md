# Otoscope VFM Research Experiment Summary

This document summarizes the experiments completed so far in this project: the motivation, model design, code entry points, results, and visualization outputs. It is intended as the project-level experiment log; `README.md` remains the shorter runbook.

## Project Setup

**Task.** Seven-class otoscope video classification. Training labels are video-level labels; every sampled frame inherits the video label. At inference, frame probabilities are averaged to obtain video probability.

**Dataset files.**

- `train_dataset_7_class.json`: training + validation source records.
- `test_dataset_7_class.json`: held-out test source records.
- `splits/train_validation_seed42.json`: fixed split with 10% of training videos used for validation.

**Shared training protocol.**

- Training samples 32 frames per training video per epoch.
- Validation uses all listed validation frames.
- Most patch experiments are validation-only until final selection.
- Model selection uses validation video Macro-F1 unless otherwise noted.
- HPC environment: `OtoClassification` conda environment on DEMON HPC.

## Baseline Frame Models

### Idea

Train frame classifiers and average per-frame class probabilities to classify videos. This established the basic ResNet/ViT/DINOv2 performance reference.

### Models

| Experiment | Backbone | Initialization |
|---|---|---|
| `resnet50_scratch` | ResNet50 | scratch |
| `resnet50_imagenet` | ResNet50 | ImageNet |
| `vit_b_16_scratch` | ViT-B/16 | scratch |
| `vit_b_16_imagenet` | ViT-B/16 | ImageNet |
| `dinov2_vitb14_dinov2` | DINOv2 ViT-B/14 | DINOv2 |

### Code

- Training: `train.py`
- LR sweep: `lr_sweep.py`
- Result collection: `collect_results.py`
- Slurm scripts:
  - `scripts/slurm_lr_sweep.sh`
  - `scripts/slurm_train.sh`
  - `scripts/slurm_defq_one_epoch.sh`

### Results

Source: `results/final_comparison.csv`

| Experiment | Val Frame Acc | Val Video Acc | Test Frame Acc | Test Video Acc |
|---|---:|---:|---:|---:|
| DINOv2 ViT-B/14, DINOv2 | 0.6855 | 0.7165 | 0.6783 | 0.7088 |
| ResNet50, ImageNet | 0.6606 | 0.7087 | 0.6302 | 0.6575 |
| ResNet50, scratch | 0.5310 | 0.5433 | 0.5038 | 0.5330 |
| ViT-B/16, ImageNet | 0.6543 | 0.7087 | 0.6453 | 0.6520 |
| ViT-B/16, scratch | 0.4852 | 0.4567 | 0.4814 | 0.4652 |

### Visualization

- Original model explanation outputs: `visualizations/pretrained_comparison/`
- Slurm: `scripts/slurm_visualize.sh`
- Methods:
  - ResNet50: Grad-CAM.
  - ViT-B/16 and DINOv2: token-gradient maps and CLS-to-patch attention.

## DINOv2 Freeze Scan

### Idea

Check whether freezing early DINOv2 blocks improves fine-tuning stability/performance.

### Model

DINOv2 ViT-B/14. For `freeze_N`, patch embedding, token embeddings, and transformer blocks 1 through N are frozen. Later blocks and classifier are trainable. This scan used validation only.

### Code

- Training smoke: `dinov2_freeze_smoke_test.py`
- Collector: `collect_freeze_scan.py`
- Slurm: `scripts/slurm_dinov2_freeze_scan.sh`

### Results

Source: `results/dinov2_freeze_scan_summary.csv`

| Frozen Blocks | Val Frame Acc | Val Video Acc | Val Video Macro-F1 |
|---:|---:|---:|---:|
| 2 | 0.7032 | 0.7323 | 0.7574 |
| 8 | 0.7235 | 0.7480 | 0.7529 |
| 6 | 0.7118 | 0.7323 | 0.7452 |

**Takeaway.** Freezing early DINOv2 layers is beneficial. Later patch experiments generally freeze the first 8 blocks because it performs well and gives a useful trainable/frozen split.

## Patch Aggregation, Stage 1

### Idea

Instead of using only CLS or whole-frame prediction, classify each DINOv2 patch and aggregate patch probabilities into a frame probability.

### Shared Structure

- Backbone: DINOv2 ViT-B/14.
- Input: 224 x 224 frame.
- Patch grid: 16 x 16 = 256 patches.
- Token dimension: 768.
- Frozen: patch embedding, token embeddings, blocks 1-8.
- Trainable: blocks 9-12, final LayerNorm, and task heads.

### Compared Models

| Mode | Meaning |
|---|---|
| `cls_baseline` | classify using CLS token |
| `patch_uniform` | classify every patch, uniformly average patch probabilities |
| `patch_position` | patch probabilities weighted by learned spatial position weights |
| `patch_validity` | position weights multiplied by learned validity gate |
| `patch_main` | `patch_validity` plus CLS auxiliary loss |

### Code

- Model: `src/otoscope_vfm/patch_models.py`
- Training/losses: `src/otoscope_vfm/patch_training.py`
- CLI: `train_patch_model.py`
- Collector: `collect_patch_ablation.py`
- Slurm: `scripts/slurm_patch_ablation.sh`

### Results

Source: `results/patch_ablation_summary.csv`

| Mode | Val Frame Acc | Val Video Acc | Val Video Macro-F1 |
|---|---:|---:|---:|
| `patch_uniform` | 0.7101 | 0.7480 | 0.7382 |
| `cls_baseline` | 0.7089 | 0.7323 | 0.7264 |
| `patch_validity` | 0.7202 | 0.7323 | 0.7218 |
| `patch_main` | 0.7088 | 0.7323 | 0.7204 |

**Takeaway.** Uniform patch averaging was surprisingly strong. Patch validity was promising but needed additional constraints to make selected regions meaningful.

## Patch C Stage 2 Constraints

### Idea

Use `patch_validity` as the main model and add regularization losses cumulatively:

- `L_binary`: push validity toward 0 or 1.
- `L_smooth`: spatial smoothness on the 16 x 16 validity map.
- `L_position`: prevent learnable position weights from collapsing.
- `L_patch`: detached effective-weighted patch CE; tested last because it is the riskiest.

### Code

- Training/losses: `src/otoscope_vfm/patch_training.py`
- Collector: `collect_patch_stage2.py`
- Slurm: `scripts/slurm_patch_stage2_sweep.sh`

### Selected Weights

| Stage | Selected Weight |
|---|---:|
| `L_binary` | 0.05 |
| `L_smooth` | 0.01 |
| `L_position` | 0.001 |

### Results

Sources:

- `results/patch_stage2_binary_summary.csv`
- `results/patch_stage2_smooth_summary.csv`
- `results/patch_stage2_position_summary.csv`
- `results/patch_stage2_patch_summary.csv`

| Stage | Best Setting | Val Frame Acc | Val Video Acc | Val Video Macro-F1 |
|---|---|---:|---:|---:|
| binary | `b0.05` | 0.7124 | 0.7244 | 0.7293 |
| binary + smooth | `b0.05_s0.01` | 0.7265 | 0.7402 | 0.7333 |
| + position | `p0.001` | 0.7194 | 0.7402 | 0.7366 |
| + patch | `patch0.05` | 0.7094 | 0.7165 | 0.7247 |

**Takeaway.** `L_binary + L_smooth + L_position` improved Patch C. `L_patch` did not help in this sweep.

## Patch Representative Reports

### Idea

For selected strong patch models, compute per-class metrics and inspect representative correct/incorrect videos. For each selected video, visualize the most confident, least confident, and average-confidence frame.

### Code

- Representative analysis: `analyze_patch_representatives.py`
- Board generation: `make_patch_comparison_boards.py`
- Slurm: `scripts/slurm_patch_representatives.sh`

### Outputs

- Metrics: `analysis/selected_video_patch_reports/summary/model_per_class_metrics.csv`
- Boards: `analysis/selected_video_patch_reports/comparison_boards/`
- Contact sheets:
  - `analysis/selected_video_patch_reports/comparison_boards/contact_sheet_all.jpg`
  - `analysis/selected_video_patch_reports/comparison_boards/contact_sheet_correct.jpg`
  - `analysis/selected_video_patch_reports/comparison_boards/contact_sheet_wrong.jpg`

### Main Finding

Visual audit showed that some successful predictions appeared to rely on black or non-FoV patches. This motivated FoV prior experiments.

## FoV Mask Probe

### Idea

Before training with FoV supervision, test whether an image-derived FoV mask can reliably identify black/bright non-informative regions.

### Mask Rule

Input frames are resized to 224 x 224 and split into a 16 x 16 patch grid.

- Black invalid patch: low mean intensity and low texture.
- Bright invalid patch: high mean intensity and low texture.

### Code

- Mask function: `src/otoscope_vfm/data.py`, `fov_invalid_mask`
- Probe script: `fov_mask_probe.py`
- Contact sheet: `make_fov_mask_probe_contact_sheet.py`

### Outputs

- `analysis/fov_mask_probe/contact_sheet.jpg`

**Takeaway.** The mask looked good enough to use as a soft prior.

## FoV Prior Loss

### Idea

Penalize the model when validity is high on FoV-invalid patches.

### Loss

For invalid patch mask `m_i = 1` and validity `v_i`:

```text
L_fov = average(v_i where patch is FoV-invalid)
```

The loss is soft; it does not hard-mask patches at inference.

### Code

- FoV dataset/mask: `src/otoscope_vfm/data.py`
- FoV loss: `src/otoscope_vfm/patch_training.py`
- CLI arguments: `train_patch_model.py`
- Collector: `collect_patch_fov_prior.py`
- Slurm: `scripts/slurm_patch_fov_prior.sh`

### Results

Source: `results/patch_fov_prior_summary.csv`

| Model | Val Frame Acc | Val Frame Macro-F1 | Val Video Acc | Val Video Macro-F1 |
|---|---:|---:|---:|---:|
| `black_bright_0.2` | 0.7251 | 0.7032 | 0.7559 | 0.7539 |
| `black_only_0.1` | 0.7229 | 0.7177 | 0.7402 | 0.7458 |
| `black_bright_0.1` | 0.7069 | 0.6882 | 0.7323 | 0.7370 |

**Takeaway.** `black_bright`, `lambda_fov=0.2` was the best pure FoV prior result by validation video Macro-F1.

### Visualization

- Report generation: `analyze_fov_prior_representatives.py`
- Board generation: `make_fov_prior_comparison_boards.py`
- Slurm: `scripts/slurm_fov_prior_reports.sh`
- Outputs:
  - `analysis/fov_prior_reports/summary/fov_prior_overall_metrics.csv`
  - `analysis/fov_prior_reports/summary/fov_prior_per_class_metrics.csv`
  - `analysis/fov_prior_reports/comparison_boards/contact_sheet_all.jpg`
  - `analysis/fov_prior_reports/comparison_boards/contact_sheet_correct.jpg`
  - `analysis/fov_prior_reports/comparison_boards/contact_sheet_wrong.jpg`

## Validity Gate Low-Layer Injection

### Idea

Inject lower-level DINOv2 tokens into the validity gate. The classification head still uses final patch tokens. The validity head can use selected intermediate block outputs plus the final patch tokens.

### Architecture

For a selected set of layers:

```text
gate_tokens = sum(LayerNorm(selected layer patch tokens))
if include_final:
    gate_tokens += LayerNorm(final patch tokens)
validity = sigmoid(validity_head(gate_tokens))
```

Tested layers: 2, 4, 6, 8, all single layers, selected two-layer sums, and 2+4+6+8. Each was tested with and without final token addition.

### Code

- Model changes: `src/otoscope_vfm/patch_models.py`
- CLI: `train_patch_model.py`
- Collector:
  - `collect_patch_gate_layers.py`
  - `collect_patch_gate_layers_fov.py`
  - `summarize_gate_layer_comparison.py`
- Slurm:
  - `scripts/slurm_patch_gate_layers.sh`
  - `scripts/slurm_patch_gate_layers_fov.sh`

### Results

Sources:

- `results/patch_gate_layers_summary.csv`
- `results/patch_gate_layers_fov_summary.csv`
- `results/patch_gate_layers_comparison_summary.csv`
- `results/patch_gate_layers_auc_summary.csv`

Top gate-only results:

| Run | Layers | Include Final | Val Frame Acc | Val Video Acc | Val Video Macro-F1 |
|---|---|---:|---:|---:|---:|
| `with_final/l2_l8` | 2,8 | true | 0.7248 | 0.7402 | 0.7616 |
| `without_final/l6_l8` | 6,8 | false | 0.7161 | 0.7480 | 0.7607 |
| `without_final/l2_l8` | 2,8 | false | 0.7036 | 0.7480 | 0.7526 |

Top gate + FoV layer result:

| Run | Layers | Include Final | Val Frame Acc | Val Video Acc | Val Video Macro-F1 |
|---|---|---:|---:|---:|---:|
| `with_final/l2` | 2 | true | 0.7079 | 0.7480 | 0.7506 |

**Takeaway.** Gate-only low-layer injection performed very well, especially `with_final/l2_l8`. Adding FoV prior helped some weaker layer choices but did not beat the best gate-only model.

### Visualization

- Two-model comparison: `analyze_gate_focus_comparison.py`, `make_gate_focus_comparison_boards.py`
- Slurm: `scripts/slurm_gate_focus_comparison.sh`
- Outputs:
  - `analysis/gate_focus_comparison/comparison_boards/contact_sheet_all.jpg`
  - `analysis/gate_focus_comparison/comparison_boards/contact_sheet_correct.jpg`
  - `analysis/gate_focus_comparison/comparison_boards/contact_sheet_wrong.jpg`

## FoV-valid Minimum Coverage

### Idea

FoV prior alone made validity gates very sparse. Add a minimum coverage loss on FoV-valid patches only, replacing global coverage.

### Loss

```text
coverage_valid = average(validity on FoV-valid patches)
L_fov_min_coverage = max(0, target_valid_coverage - coverage_valid)^2
```

### Model of Interest

This is the current no-unknown, FoV-aware model used for architecture diagrams:

```text
Patch C + FoV prior + FoV-valid min coverage
validity_layers = 8
include_final_in_validity = true
fov_mask_variant = black_bright
fov_loss_weight = 0.20
target_valid_coverage = 0.20
fov_coverage_loss_weight = 0.20
binary = 0.05
smooth = 0.01
position = 0.001
coverage_loss_weight = 0
cls_loss_weight = 0
unknown class = no
```

Validity head input:

```text
LayerNorm(block 8 patch tokens) + LayerNorm(final patch tokens)
```

Patch classification head uses final patch tokens and outputs 7-class probabilities.

### Code

- Training/losses: `src/otoscope_vfm/patch_training.py`
- CLI: `train_patch_model.py`
- Collector: `collect_patch_fov_coverage.py`
- Slurm: `scripts/slurm_patch_fov_coverage.sh`

### Results

Source: `results/patch_fov_coverage_summary.csv`

| Run | Val Frame Acc | Val Video Acc | Val Video Macro-F1 | FoV Valid Coverage | FoV Invalid Coverage | Invalid Effective Weight |
|---|---:|---:|---:|---:|---:|---:|
| `with_final_l8/target_0p20_weight_0p20` | 0.7059 | 0.7402 | 0.7486 | 0.0382 | 0.0019 | 0.0267 |
| `with_final_l8/target_0p20_weight_0p05` | 0.7136 | 0.7244 | 0.7381 | 0.0003 | 0.0000 | 0.0289 |
| `with_final_l8/target_0p50_weight_0p10` | 0.7012 | 0.7323 | 0.7380 | 0.3594 | 0.0065 | 0.0107 |

**Takeaway.** The best Macro-F1 setting is target 0.20, lambda 0.20. It still selects relatively few valid patches, but it avoids invalid regions well and gives better visual behavior than earlier versions.

### Visualization

- Single-model report: `analyze_single_patch_model_representatives.py`
- Board generation: `make_single_patch_model_boards.py`
- Slurm:
  - `scripts/slurm_fov_coverage_visualization_0p20_0p20.sh`
  - `scripts/slurm_fov_coverage_visualization.sh`
- Outputs:
  - `analysis/fov_coverage_target_0p20_weight_0p20/comparison_boards/contact_sheet_all.jpg`
  - `analysis/fov_coverage_target_0p20_weight_0p20/comparison_boards/contact_sheet_correct.jpg`
  - `analysis/fov_coverage_target_0p20_weight_0p20/comparison_boards/contact_sheet_wrong.jpg`
  - `analysis/fov_coverage_target_0p50_weight_0p50/comparison_boards/contact_sheet_all.jpg`

### Architecture Diagram

- Generated JPG: `outputs/patch_c_fov_architecture_diagram.jpg`
- Generator script: `render_patch_c_architecture_diagram.py`

## Unknown Class, Version 1

### Idea

Some patches do not contain diagnostically meaningful eardrum content. Add an `unknown` class to the shared patch head so low-information patches are not forced into one of the 7 disease classes.

### Model Change

- Patch head output: 8 classes = 7 disease classes + `unknown`.
- Frame aggregation uses 8-class patch probabilities.
- `L_frame` is 8-class NLL with targets still in 0-6, so frame/video prediction of `unknown` is penalized.

### Initial Patch-relaxed Loss

```text
L_strict = -log(p_true)
L_relaxed = -log(p_true + alpha * p_unknown)
L_patch_relaxed =
    importance * L_strict + (1 - importance) * L_relaxed
```

Swept:

- `importance`: effective weight vs validity.
- `alpha`: 0.2, 0.5.
- `lambda_patch_relaxed`: 0.05, 0.10, 0.20.
- plus two lambda = 0 baselines.

### Code

- Training/losses: `src/otoscope_vfm/patch_training.py`
- CLI: `train_patch_model.py`
- Collector: `collect_patch_unknown_relaxed.py`
- Slurm: `scripts/slurm_patch_unknown_relaxed.sh`

### Results

Source: `results/patch_unknown_relaxed_summary.csv`

| Run | Val Frame Acc | Val Video Acc | Val Video Macro-F1 | Frame Unknown Argmax Rate | Patch Unknown Mean |
|---|---:|---:|---:|---:|---:|
| `validity_alpha_0p50_weight_0p10` | 0.7239 | 0.7402 | 0.7500 | 0.0000 | 0.0068 |
| `effective_weight_alpha_0p20_weight_0p20` | 0.6998 | 0.7323 | 0.7471 | 0.0000 | 0.0001 |
| `validity_alpha_0p20_weight_0p10` | 0.6724 | 0.7087 | 0.7392 | 0.0000 | 0.0001 |

**Takeaway.** The best v1 unknown model slightly improved Macro-F1 and frame accuracy, but almost no patches were classified as unknown. Inspection showed that `L_frame` plus the strict term strongly suppress unknown.

### Visualization

- Slurm: `scripts/slurm_unknown_relaxed_visualization.sh`
- Outputs:
  - `analysis/unknown_relaxed_validity_alpha_0p50_weight_0p10/comparison_boards/contact_sheet_all.jpg`
  - `analysis/unknown_relaxed_validity_alpha_0p50_weight_0p10/comparison_boards/contact_sheet_correct.jpg`
  - `analysis/unknown_relaxed_validity_alpha_0p50_weight_0p10/comparison_boards/contact_sheet_wrong.jpg`

## Unknown Class, Version 2

### Idea

Remove the high-validity strict patch CE term because it duplicates `L_frame`. Test two alternatives:

### Loss A: Relaxed-only

```text
L_relaxed_only =
    stop_gradient(1 - validity) * [-log(p_true + alpha * p_unknown)]
```

Sweep:

- `alpha`: 0.50, 0.75, 1.00.
- `lambda`: 0.05, 0.10, 0.20, 0.50, 1.00.

### Loss B: Unknown-hint

```text
L_unknown_hint =
    stop_gradient(1 - validity) * [-log(p_unknown)]
```

Sweep:

- `lambda`: 0.005, 0.01, 0.10, 0.20, 0.50, 1.00.

### Baseline

8-class frame loss, no patch unknown loss.

### Code

- Loss mode flag: `patch_relaxed_mode` in `src/otoscope_vfm/patch_training.py`
- CLI: `train_patch_model.py`
- Slurm: `scripts/slurm_patch_unknown_v2.sh`
- Summary table: `results/patch_unknown_v2_summary.csv`
- Visualization Slurm: `scripts/slurm_unknown_v2_visualization.sh`
- Collector command:

```bash
python collect_patch_unknown_relaxed.py \
  --results-dir results/patch_unknown_v2 \
  --output results/patch_unknown_v2_summary.csv
```

### Results

Source: `results/patch_unknown_v2_summary.csv`

| Run | Mode | Alpha | Lambda | Best Epoch | Val Frame Acc | Val Frame Macro-F1 | Val Video Acc | Val Video Balanced Acc | Val Video Macro-F1 | Patch Unknown Mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `relaxed_only_alpha_0p50_weight_0p20` | relaxed-only | 0.50 | 0.20 | 46 | 0.7422 | 0.7280 | 0.7480 | 0.7663 | 0.7534 | 0.0030 |
| `relaxed_only_alpha_0p50_weight_1p00` | relaxed-only | 0.50 | 1.00 | 14 | 0.7096 | 0.7091 | 0.7323 | 0.7425 | 0.7483 | 0.0099 |
| `unknown_hint_weight_0p10` | unknown-hint | 1.00 | 0.10 | 32 | 0.7325 | 0.6138 | 0.7480 | 0.7661 | 0.7451 | 0.9935 |
| `relaxed_only_alpha_1p00_weight_1p00` | relaxed-only | 1.00 | 1.00 | 9 | 0.7212 | 0.6133 | 0.7638 | 0.7559 | 0.7409 | 0.9374 |
| `unknown_hint_weight_0p20` | unknown-hint | 1.00 | 0.20 | 24 | 0.7062 | 0.6070 | 0.7480 | 0.7411 | 0.7386 | 0.9940 |

**Takeaway.** The best unknown-v2 validation Macro-F1 is `relaxed_only_alpha_0p50_weight_0p20`, with Val video Macro-F1 0.7534 and Val frame accuracy 0.7422. However, it still barely uses the unknown class (`patch_unknown_mean=0.0030`), so the gain likely comes from changing patch-head supervision rather than learning a meaningful unknown-patch behavior. The unknown-hint loss strongly drives patches to unknown (`patch_unknown_mean` around 0.99) but damages frame Macro-F1, suggesting that direct unknown encouragement is too strong in the current formulation.

### Visualization

Three representative unknown-v2 models were visualized with the same single-model report/board pipeline used for the FoV coverage experiments.

- Single-model report: `analyze_single_patch_model_representatives.py`
- Board generation: `make_single_patch_model_boards.py`
- Slurm: `scripts/slurm_unknown_v2_visualization.sh`
- Outputs:
  - `analysis/unknown_v2_relaxed_only_alpha_1p00_weight_1p00/comparison_boards/contact_sheet_all.jpg`
  - `analysis/unknown_v2_relaxed_only_alpha_1p00_weight_1p00/comparison_boards/contact_sheet_correct.jpg`
  - `analysis/unknown_v2_relaxed_only_alpha_1p00_weight_1p00/comparison_boards/contact_sheet_wrong.jpg`
  - `analysis/unknown_v2_unknown_hint_weight_0p10/comparison_boards/contact_sheet_all.jpg`
  - `analysis/unknown_v2_unknown_hint_weight_0p10/comparison_boards/contact_sheet_correct.jpg`
  - `analysis/unknown_v2_unknown_hint_weight_0p10/comparison_boards/contact_sheet_wrong.jpg`
  - `analysis/unknown_v2_relaxed_only_alpha_0p50_weight_0p20/comparison_boards/contact_sheet_all.jpg`
  - `analysis/unknown_v2_relaxed_only_alpha_0p50_weight_0p20/comparison_boards/contact_sheet_correct.jpg`
  - `analysis/unknown_v2_relaxed_only_alpha_0p50_weight_0p20/comparison_boards/contact_sheet_wrong.jpg`

## Unknown Class, Version 2 Dense Alpha/Lambda Search

### Idea

The first unknown-v2 sweep showed two extremes: relaxed-only models often used almost no unknown patches, while unknown-hint models pushed nearly every patch to unknown. A denser local sweep was run around the visually useful relaxed-only setting near `alpha=1.0`, `lambda=1.0`, without changing the loss formulation.

### Search Grid

```text
alpha  = 0.85, 0.90, 0.95, 1.00
lambda = 0.50, 0.70, 0.85, 1.00, 1.25
```

All runs used the same FoV-aware unknown-v2 base model:

```text
mode = patch_validity
validity_layers = 8
include_final_in_validity = true
fov_mask_variant = black_bright
fov_loss_weight = 0.20
fov_coverage_loss_weight = 0.20
target_valid_coverage = 0.20
binary = 0.05
smooth = 0.01
position = 0.001
patch_relaxed_mode = relaxed_only
patch_relaxed_importance_mode = validity
```

### Code

- Dense sweep Slurm: `scripts/slurm_patch_unknown_v2_dense_alpha_weight.sh`
- Summary collector: `collect_patch_unknown_relaxed.py`
- Checkpoint evaluator: `evaluate_patch_checkpoint.py`
- Single-model visualization Slurm: `scripts/slurm_unknown_v2_dense_0p85_0p85_visualization.sh`
- Wrong test video visualization:
  - `visualize_wrong_test_videos.py`
  - `scripts/slurm_wrong_test_video_visualization.sh`

### Validation Results

Source: `results/patch_unknown_v2_dense_summary.csv`

Top validation Macro-F1 runs:

| Run | Alpha | Lambda | Best Epoch | Val Frame Acc | Val Frame Macro-F1 | Val Video Acc | Val Video Macro-F1 | Patch Unknown Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `relaxed_only_alpha_0p85_weight_0p85` | 0.85 | 0.85 | 5 | 0.7436 | 0.6130 | 0.7638 | 0.7509 | 0.7997 |
| `relaxed_only_alpha_0p95_weight_1p25` | 0.95 | 1.25 | 14 | 0.7250 | 0.6161 | 0.7480 | 0.7473 | 0.2917 |
| `relaxed_only_alpha_0p95_weight_0p85` | 0.95 | 0.85 | 10 | 0.6963 | 0.6043 | 0.7323 | 0.7455 | 0.7937 |
| `relaxed_only_alpha_1p00_weight_0p50` | 1.00 | 0.50 | 5 | 0.7326 | 0.6164 | 0.7638 | 0.7405 | 0.9078 |
| `relaxed_only_alpha_1p00_weight_1p25` | 1.00 | 1.25 | 13 | 0.7222 | 0.6182 | 0.7402 | 0.7394 | 0.9370 |

Runs with patch unknown mean in the target range near 0.8 to 0.9:

| Run | Val Video Macro-F1 | Patch Unknown Mean | Patch Unknown on Low-Importance Patches |
|---|---:|---:|---:|
| `relaxed_only_alpha_0p85_weight_0p85` | 0.7509 | 0.7997 | 0.8330 |
| `relaxed_only_alpha_0p90_weight_1p00` | 0.7331 | 0.8522 | 0.8813 |
| `relaxed_only_alpha_1p00_weight_0p70` | 0.7308 | 0.8416 | 0.9318 |
| `relaxed_only_alpha_0p90_weight_0p50` | 0.7198 | 0.8383 | 0.8744 |

**Takeaway.** `relaxed_only_alpha_0p85_weight_0p85` is the best dense-search candidate by validation Macro-F1 and gives the desired intermediate unknown usage (`patch_unknown_mean=0.7997`), avoiding both near-zero and near-one unknown collapse.

### Test Evaluation

Source:

- `results/patch_unknown_v2_dense/with_final_l8_t0p20_w0p20/relaxed_only_alpha_0p85_weight_0p85/test_metrics.json`
- `results/patch_unknown_v2_dense/with_final_l8_t0p20_w0p20/relaxed_only_alpha_0p85_weight_0p85/test_video_predictions.csv`

Overall test metrics:

| Level | Accuracy | Balanced Accuracy | Macro-F1 |
|---|---:|---:|---:|
| Frame | 0.6718 | 0.6443 | 0.5692 |
| Video | 0.6996 | 0.6552 | 0.6667 |

Test unknown statistics:

| Statistic | Value |
|---|---:|
| Patch unknown probability mean | 0.8332 |
| Patch unknown on low-importance patches | 0.8656 |
| Patch unknown on high-importance patches | 0.0088 |
| Frame unknown probability mean | 0.0024 |
| Frame unknown argmax rate | 0.0004 |
| Validity mean | 0.0061 |

Test video per-class accuracy:

| True Class | Correct / Total | Video Acc |
|---|---:|---:|
| `aom` | 34 / 50 | 0.6800 |
| `effusion` | 68 / 120 | 0.5667 |
| `normal` | 171 / 209 | 0.8182 |
| `perforation` | 49 / 58 | 0.8448 |
| `retraction` | 15 / 43 | 0.3488 |
| `tube` | 31 / 36 | 0.8611 |
| `tympanosclerosis` | 14 / 30 | 0.4667 |

**Takeaway.** The selected dense model preserves the desired unknown behavior on test (`patch_unknown_mean=0.8332`; high-importance patches almost never unknown), but test video Macro-F1 drops to 0.6667. The weakest test classes are `retraction`, `tympanosclerosis`, and `effusion`.

### Wrong Test Video Visualization

All test videos with incorrect video-level prediction were selected from `test_video_predictions.csv` and grouped by true label name. For each wrong video, every frame is rendered as a board containing:

- original frame
- FoV-invalid overlay
- patch predicted-class map
- patch confidence heatmap
- validity heatmap
- effective aggregation weight heatmap
- unknown probability heatmap
- per-frame true/predicted probabilities and patch statistics

The frame boards are then encoded as one MP4 per wrong video.

Outputs:

- Manifest: `analysis/test_wrong_videos_unknown_v2_dense_a0p85_w0p85/manifest.csv`
- Root output: `analysis/test_wrong_videos_unknown_v2_dense_a0p85_w0p85/`

Wrong-video count by true class:

| True Class | Wrong Videos |
|---|---:|
| `aom` | 16 |
| `effusion` | 52 |
| `normal` | 38 |
| `perforation` | 9 |
| `retraction` | 28 |
| `tube` | 5 |
| `tympanosclerosis` | 16 |

Slurm notes:

- Smoke task: `796148_0`, completed successfully.
- Initial array: `796151`, `defq`, tasks 1-14 completed but the rest waited behind GPU priority.
- Remaining array: `796172`, `ciaq`, tasks 15-163 completed successfully.

**Takeaway.** The visualization set now covers all 164 wrong test videos, organized by true class names rather than numeric labels.

## Presentation Deck

An editable PowerPoint summary was created for PI/boss discussion.

- Deck: `outputs/manual-20260616-presentations/otoscope-progress/output/Otoscope_VFM_Experiment_Update.pptx`

## Current Best Models by Use Case

| Use Case | Recommended Model | Why |
|---|---|---|
| Best baseline test result already evaluated | DINOv2 ViT-B/14 baseline | Highest available test video accuracy, 0.7088 |
| Best patch/gate validation Macro-F1 | Gate-only `with_final/l2_l8` | Val video Macro-F1 0.7616 |
| Best pure FoV prior validation result | `black_bright_0.2` | Val video Macro-F1 0.7539 |
| Best no-unknown FoV + min coverage model | `with_final_l8/target_0p20_weight_0p20` | Better visual behavior; Val video Macro-F1 0.7486 |
| Best unknown v1 model | `validity_alpha_0p50_weight_0p10` | Val video Macro-F1 0.7500; unknown not overused |
| Best unknown v2 validation Macro-F1 | `relaxed_only_alpha_0p50_weight_0p20` | Val video Macro-F1 0.7534; best frame accuracy among the first unknown-v2 sweep, but unknown is barely used |
| Best unknown v2 interpretable dense-search model | `relaxed_only_alpha_0p85_weight_0p85` | Val video Macro-F1 0.7509 with intermediate unknown usage; test video Macro-F1 0.6667 |

## Important Caveats

- Many patch experiments are validation-only. Test should be run only after final model selection.
- Some models optimize validation Macro-F1 while others have only accuracy in early summaries; compare metrics carefully.
- The first unknown-v2 sweep is complete, but its best validation-Macro-F1 run barely uses unknown. The dense-search candidate `alpha=0.85`, `lambda=0.85` gives more meaningful unknown usage, but its test Macro-F1 is lower than its validation Macro-F1.
- FoV prior improves interpretability and invalid-region suppression, but the strongest validation Macro-F1 so far is still gate-only `with_final/l2_l8`.

