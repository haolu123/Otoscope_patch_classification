from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


PATCH_MODES = (
    "cls_baseline",
    "patch_uniform",
    "patch_position",
    "patch_validity",
    "patch_main",
)


@dataclass
class PatchModelOutput:
    frame_log_probs: torch.Tensor
    cls_logits: torch.Tensor
    patch_logits: torch.Tensor | None
    validity: torch.Tensor | None
    normalized_weights: torch.Tensor | None
    position_weights: torch.Tensor | None


class DinoV2PatchClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int,
        mode: str,
        patch_grid_size: int = 16,
        validity_layers: tuple[int, ...] = (),
        include_final_in_validity: bool = False,
    ) -> None:
        super().__init__()
        if mode not in PATCH_MODES:
            raise ValueError(f"Unknown patch aggregation mode: {mode}")
        if validity_layers and mode not in ("patch_validity", "patch_main"):
            raise ValueError("validity_layers can only be used with validity-gated patch modes")
        self.mode = mode
        self.patch_grid_size = patch_grid_size
        self.patch_count = patch_grid_size**2
        self.validity_layers = tuple(sorted(set(validity_layers)))
        self.include_final_in_validity = include_final_in_validity
        self.backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
        dimension = self.backbone.embed_dim
        if self.validity_layers:
            max_block = len(self.backbone.blocks)
            for layer in self.validity_layers:
                if layer < 1 or layer > max_block:
                    raise ValueError(f"validity layer {layer} is outside DINOv2 block range 1..{max_block}")
        self.cls_head = nn.Linear(dimension, num_classes)
        if mode != "cls_baseline":
            self.patch_head = nn.Sequential(
                nn.Linear(dimension, 256),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(256, num_classes),
            )
        else:
            self.patch_head = None
        if mode in ("patch_validity", "patch_main"):
            self.validity_head = nn.Sequential(
                nn.Linear(dimension, 128),
                nn.GELU(),
                nn.Linear(128, 1),
            )
            nn.init.zeros_(self.validity_head[-1].bias)
        else:
            self.validity_head = None
        self.validity_layer_norms = nn.ModuleDict(
            {str(layer): nn.LayerNorm(dimension) for layer in self.validity_layers}
        )
        self.final_validity_norm = nn.LayerNorm(dimension) if self.validity_layers and include_final_in_validity else None
        self.position_logits = (
            nn.Parameter(torch.zeros(self.patch_count))
            if mode in ("patch_position", "patch_validity", "patch_main")
            else None
        )

    def _patch_token_start(self) -> int:
        return 1 + int(getattr(self.backbone, "num_register_tokens", 0))

    def _forward_features(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if not self.validity_layers:
            features = self.backbone.forward_features(images)
            return features["x_norm_clstoken"], features["x_norm_patchtokens"], None
        if not hasattr(self.backbone, "prepare_tokens_with_masks"):
            raise RuntimeError("This DINOv2 backbone does not expose prepare_tokens_with_masks")
        token_start = self._patch_token_start()
        tokens = self.backbone.prepare_tokens_with_masks(images, None)
        captured: dict[int, torch.Tensor] = {}
        for block_index, block in enumerate(self.backbone.blocks, start=1):
            tokens = block(tokens)
            if block_index in self.validity_layers:
                captured[block_index] = tokens[:, token_start:, :]
        normalized = self.backbone.norm(tokens)
        cls_tokens = normalized[:, 0]
        patch_tokens = normalized[:, token_start:, :]
        gate_tokens = patch_tokens.new_zeros(patch_tokens.shape)
        for layer in self.validity_layers:
            gate_tokens = gate_tokens + self.validity_layer_norms[str(layer)](captured[layer])
        if self.final_validity_norm is not None:
            gate_tokens = gate_tokens + self.final_validity_norm(patch_tokens)
        return cls_tokens, patch_tokens, gate_tokens

    def forward(self, images: torch.Tensor) -> PatchModelOutput:
        cls_tokens, patch_tokens, gate_tokens = self._forward_features(images)
        cls_logits = self.cls_head(cls_tokens)
        if self.mode == "cls_baseline":
            return PatchModelOutput(F.log_softmax(cls_logits, dim=-1), cls_logits, None, None, None, None)

        patch_logits = self.patch_head(patch_tokens)
        batch_size, patch_count, _ = patch_logits.shape
        if patch_count != self.patch_count:
            raise ValueError(
                f"Expected a {self.patch_grid_size}x{self.patch_grid_size} patch grid "
                f"({self.patch_count} patches), but received {patch_count}"
            )
        if self.position_logits is None:
            position_weights = patch_logits.new_full((patch_count,), 1.0 / patch_count)
        else:
            position_weights = self.position_logits.softmax(dim=0)
        weights = position_weights.unsqueeze(0).expand(batch_size, -1)
        validity = None
        if self.validity_head is not None:
            validity_input = patch_tokens if gate_tokens is None else gate_tokens
            validity = self.validity_head(validity_input).squeeze(-1).sigmoid()
            weights = weights * validity
        normalized_weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
        frame_log_probs = torch.logsumexp(
            normalized_weights.clamp_min(1e-8).log().unsqueeze(-1)
            + F.log_softmax(patch_logits, dim=-1),
            dim=1,
        )
        return PatchModelOutput(
            frame_log_probs,
            cls_logits,
            patch_logits,
            validity,
            normalized_weights,
            position_weights,
        )


def patch_optimizer_groups(
    model: DinoV2PatchClassifier,
    backbone_lr: float,
    head_lr: float,
) -> list[dict]:
    backbone = [parameter for parameter in model.backbone.parameters() if parameter.requires_grad]
    heads = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("backbone.") and parameter.requires_grad
    ]
    return [
        {"params": backbone, "lr": backbone_lr, "name": "backbone"},
        {"params": heads, "lr": head_lr, "name": "heads"},
    ]
