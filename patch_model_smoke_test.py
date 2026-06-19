import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from otoscope_vfm.models import configure_dinov2_frozen_blocks
from otoscope_vfm.patch_models import PATCH_MODES, DinoV2PatchClassifier
from otoscope_vfm.patch_training import PatchTrainConfig, compute_losses


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images, targets = torch.randn(2, 3, 224, 224, device=device), torch.tensor([0, 1], device=device)
    for mode in PATCH_MODES:
        model = DinoV2PatchClassifier(7, mode).to(device)
        configure_dinov2_frozen_blocks(model, 8)
        output = model(images)
        assert torch.allclose(output.frame_log_probs.exp().sum(dim=1), torch.ones(2, device=device), atol=1e-4)
        if output.normalized_weights is not None:
            assert torch.allclose(output.normalized_weights.sum(dim=1), torch.ones(2, device=device), atol=1e-4)
        config = PatchTrainConfig(mode, "", "", "", "")
        losses = compute_losses(output, targets, torch.ones(7, device=device), config)
        losses["total"].backward()
        assert all(parameter.grad is None for parameter in model.backbone.blocks[0].parameters())
        assert any(parameter.grad is not None for parameter in model.backbone.blocks[8].parameters())
        print(mode, float(losses["total"]), flush=True)
        del model
    model = DinoV2PatchClassifier(7, "patch_validity").to(device)
    configure_dinov2_frozen_blocks(model, 8)
    output = model(images)
    config = PatchTrainConfig(
        "patch_validity",
        "",
        "",
        "",
        "",
        binary_loss_weight=0.01,
        smooth_loss_weight=0.01,
        position_loss_weight=0.01,
        patch_loss_weight=0.01,
    )
    losses = compute_losses(output, targets, torch.ones(7, device=device), config)
    assert all(torch.isfinite(loss) for loss in losses.values())
    assert all(losses[name] > 0 for name in ("binary", "smooth", "patch"))
    assert losses["position"] >= 0
    losses["total"].backward()
    print("stage2_constraints", {name: float(loss) for name, loss in losses.items()}, flush=True)
    fov_mask = torch.tensor(
        [[1] * 32 + [0] * 224, [0] * 128 + [1] * 128],
        dtype=torch.float32,
        device=device,
    )
    config = PatchTrainConfig(
        "patch_validity",
        "",
        "",
        "",
        "",
        fov_loss_weight=0.1,
        fov_coverage_loss_weight=0.1,
        target_valid_coverage=0.3,
        fov_mask_variant="black_only",
    )
    output = model(images)
    losses = compute_losses(output, targets, torch.ones(7, device=device), config, fov_mask)
    assert torch.isfinite(losses["fov"])
    assert torch.isfinite(losses["fov_coverage"])
    assert losses["fov"] >= 0
    assert losses["fov_coverage"] >= 0
    losses["total"].backward()
    print("fov_constraint", {name: float(loss) for name, loss in losses.items()}, flush=True)
    model = DinoV2PatchClassifier(8, "patch_validity").to(device)
    configure_dinov2_frozen_blocks(model, 8)
    output = model(images)
    config = PatchTrainConfig(
        "patch_validity",
        "",
        "",
        "",
        "",
        use_unknown_class=True,
        patch_relaxed_loss_weight=0.1,
        patch_relaxed_alpha=0.5,
        patch_relaxed_importance_mode="effective_weight",
        patch_relaxed_mode="relaxed_only",
    )
    losses = compute_losses(output, targets, torch.ones(8, device=device), config)
    assert output.frame_log_probs.shape[-1] == 8
    assert torch.isfinite(losses["patch_relaxed"])
    assert losses["patch_relaxed"] >= 0
    losses["total"].backward()
    print("unknown_relaxed_constraint", {name: float(loss) for name, loss in losses.items()}, flush=True)
    config.patch_relaxed_mode = "unknown_hint"
    output = model(images)
    losses = compute_losses(output, targets, torch.ones(8, device=device), config)
    assert torch.isfinite(losses["patch_relaxed"])
    losses["total"].backward()
    print("unknown_hint_constraint", {name: float(loss) for name, loss in losses.items()}, flush=True)
    for include_final in (True, False):
        model = DinoV2PatchClassifier(
            7,
            "patch_validity",
            validity_layers=(2, 4),
            include_final_in_validity=include_final,
        ).to(device)
        configure_dinov2_frozen_blocks(model, 8)
        output = model(images)
        assert output.validity is not None
        assert output.validity.shape == (2, 256)
        assert torch.allclose(output.normalized_weights.sum(dim=1), torch.ones(2, device=device), atol=1e-4)
        config = PatchTrainConfig(
            "patch_validity",
            "",
            "",
            "",
            "",
            validity_layers="2,4",
            include_final_in_validity=include_final,
        )
        losses = compute_losses(output, targets, torch.ones(7, device=device), config)
        assert torch.isfinite(losses["total"])
        losses["total"].backward()
        assert all(parameter.grad is None for parameter in model.backbone.blocks[0].parameters())
        assert any(parameter.grad is not None for parameter in model.backbone.blocks[8].parameters())
        print(f"validity_layer_sum include_final={include_final}", float(losses["total"]), flush=True)
    print("PATCH_MODEL_SMOKE_TEST_OK", flush=True)


if __name__ == "__main__":
    main()
