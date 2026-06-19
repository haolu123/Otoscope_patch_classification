from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def normalize_map(values: torch.Tensor) -> np.ndarray:
    values = values.detach().float().cpu()
    values -= values.min()
    maximum = values.max()
    if maximum > 0:
        values /= maximum
    return values.numpy()


@dataclass
class Explanation:
    probabilities: np.ndarray
    target_class: int
    class_map: np.ndarray
    attention_map: np.ndarray | None


class ActivationCapture:
    def __init__(self, module: nn.Module) -> None:
        self.output: torch.Tensor | None = None
        self.handle = module.register_forward_hook(self._hook)

    def _hook(self, _module: nn.Module, _inputs: tuple, output: torch.Tensor) -> None:
        self.output = output
        output.retain_grad()

    def close(self) -> None:
        self.handle.remove()


class QKVCapture:
    def __init__(self, model: nn.Module, model_name: str) -> None:
        self.model_name = model_name
        self.inputs: torch.Tensor | None = None
        self.qkv: torch.Tensor | None = None
        if model_name == "vit_b_16":
            self.module = model.encoder.layers[-1].self_attention
            self.handle = self.module.register_forward_pre_hook(self._vit_hook)
        elif model_name == "dinov2_vitb14":
            self.module = model.backbone.blocks[-1].attn
            self.handle = self.module.qkv.register_forward_hook(self._dino_hook)
        else:
            raise ValueError(f"Attention capture is not supported for {model_name}")

    def _vit_hook(self, _module: nn.Module, inputs: tuple) -> None:
        self.inputs = inputs[0]

    def _dino_hook(self, _module: nn.Module, _inputs: tuple, output: torch.Tensor) -> None:
        self.qkv = output

    def attention_heads(self) -> torch.Tensor:
        if self.model_name == "vit_b_16":
            assert self.inputs is not None
            qkv = F.linear(self.inputs, self.module.in_proj_weight, self.module.in_proj_bias)
            heads = self.module.num_heads
        else:
            assert self.qkv is not None
            qkv = self.qkv
            heads = self.module.num_heads
        batch, tokens, three_channels = qkv.shape
        head_dim = three_channels // (3 * heads)
        qkv = qkv.reshape(batch, tokens, 3, heads, head_dim).permute(2, 0, 3, 1, 4)
        query, key = qkv[0], qkv[1]
        attention = (query * (head_dim**-0.5)) @ key.transpose(-2, -1)
        attention = attention.softmax(dim=-1)
        return attention[:, :, 0, 1:]

    def attention(self) -> torch.Tensor:
        return self.attention_heads().mean(dim=1)

    def close(self) -> None:
        self.handle.remove()


def explain_image(
    model: nn.Module,
    model_name: str,
    image: torch.Tensor,
    target_class: int | None = None,
) -> Explanation:
    model.eval()
    model.zero_grad(set_to_none=True)
    attention_capture = None
    if model_name == "resnet50":
        activation_capture = ActivationCapture(model.layer4[-1])
    elif model_name == "vit_b_16":
        activation_capture = ActivationCapture(model.encoder.ln)
        attention_capture = QKVCapture(model, model_name)
    elif model_name == "dinov2_vitb14":
        activation_capture = ActivationCapture(model.backbone.norm)
        attention_capture = QKVCapture(model, model_name)
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    try:
        logits = model(image)
        probabilities = logits.softmax(dim=1)
        if target_class is None:
            target_class = int(probabilities.argmax(dim=1).item())
        logits[0, target_class].backward()
        activations = activation_capture.output
        assert activations is not None and activations.grad is not None
        if model_name == "resnet50":
            weights = activations.grad.mean(dim=(2, 3), keepdim=True)
            class_map = torch.relu((weights * activations).sum(dim=1))[0]
        else:
            token_activations = activations[:, 1:, :]
            token_gradients = activations.grad[:, 1:, :]
            class_map = torch.relu((token_activations * token_gradients).sum(dim=-1))[0]
            side = math.isqrt(class_map.numel())
            class_map = class_map.reshape(side, side)
        attention_map = None
        if attention_capture is not None:
            attention = attention_capture.attention()[0]
            side = math.isqrt(attention.numel())
            attention_map = normalize_map(attention.reshape(side, side))
        return Explanation(
            probabilities=probabilities[0].detach().cpu().numpy(),
            target_class=target_class,
            class_map=normalize_map(class_map),
            attention_map=attention_map,
        )
    finally:
        activation_capture.close()
        if attention_capture is not None:
            attention_capture.close()


def resize_map(values: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    tensor = torch.from_numpy(values)[None, None]
    return F.interpolate(tensor, size=size, mode="bilinear", align_corners=False)[0, 0].numpy()
