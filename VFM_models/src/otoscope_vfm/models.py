from __future__ import annotations

import torch
from torch import nn
from torchvision.models import (
    ResNet50_Weights,
    ViT_B_16_Weights,
    resnet50,
    vit_b_16,
)


class DinoV2Classifier(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
        self.head = nn.Linear(self.backbone.embed_dim, num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(images))


def build_model(model_name: str, initialization: str, num_classes: int) -> nn.Module:
    if model_name == "resnet50":
        weights = ResNet50_Weights.DEFAULT if initialization == "imagenet" else None
        model = resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if model_name == "vit_b_16":
        weights = ViT_B_16_Weights.DEFAULT if initialization == "imagenet" else None
        model = vit_b_16(weights=weights)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
        return model
    if model_name == "dinov2_vitb14" and initialization == "dinov2":
        return DinoV2Classifier(num_classes)
    raise ValueError(f"Unsupported model/initialization: {model_name}/{initialization}")


def is_head_parameter(model_name: str, name: str) -> bool:
    if model_name == "resnet50":
        return name.startswith("fc.")
    if model_name == "vit_b_16":
        return name.startswith("heads.")
    return name.startswith("head.")


def set_backbone_trainable(model: nn.Module, model_name: str, trainable: bool) -> None:
    for name, parameter in model.named_parameters():
        if not is_head_parameter(model_name, name):
            parameter.requires_grad = trainable


def set_frozen_backbone_eval(model: nn.Module, model_name: str) -> None:
    model.eval()
    if model_name == "resnet50":
        model.fc.train()
    elif model_name == "vit_b_16":
        model.heads.train()
    else:
        model.head.train()


def configure_dinov2_frozen_blocks(model: nn.Module, frozen_blocks: int) -> None:
    if not 0 <= frozen_blocks <= len(model.backbone.blocks):
        raise ValueError(f"frozen_blocks must be between 0 and {len(model.backbone.blocks)}")
    for parameter in model.backbone.parameters():
        parameter.requires_grad = True
    if frozen_blocks > 0:
        for parameter in model.backbone.patch_embed.parameters():
            parameter.requires_grad = False
        for name in ("cls_token", "pos_embed", "mask_token", "register_tokens"):
            parameter = getattr(model.backbone, name, None)
            if isinstance(parameter, nn.Parameter):
                parameter.requires_grad = False
        for block in model.backbone.blocks[:frozen_blocks]:
            for parameter in block.parameters():
                parameter.requires_grad = False
    if frozen_blocks == len(model.backbone.blocks):
        for parameter in model.backbone.norm.parameters():
            parameter.requires_grad = False


def set_dinov2_frozen_modules_eval(model: nn.Module, frozen_blocks: int) -> None:
    if frozen_blocks <= 0:
        return
    model.backbone.patch_embed.eval()
    for block in model.backbone.blocks[:frozen_blocks]:
        block.eval()
    if frozen_blocks == len(model.backbone.blocks):
        model.backbone.norm.eval()


def parameter_counts(model: nn.Module) -> dict[str, int | float]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "trainable_parameter_fraction": trainable / total,
    }


def optimizer_groups(
    model: nn.Module,
    model_name: str,
    learning_rate: float,
    head_lr_multiplier: float,
) -> list[dict]:
    backbone, head = [], []
    for name, parameter in model.named_parameters():
        (head if is_head_parameter(model_name, name) else backbone).append(parameter)
    return [
        {"params": backbone, "lr": learning_rate},
        {"params": head, "lr": learning_rate * head_lr_multiplier},
    ]
