"""Grad-CAM explainability for the vision classifier.

Highlights which pixels of a satellite tile drove the "wildfire" prediction, using the standard
Grad-CAM technique (Selvaraju et al. 2017) against the final convolutional block. Used by the API
and error-analysis tooling to visually distinguish genuine fire/smoke activations from spurious
ones (bright rooftops, sun glare, cloud edges -- see docs/error_analysis.md).
"""

from __future__ import annotations

import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from torch import nn

from src.vision.dataset import IMAGENET_MEAN, IMAGENET_STD


def get_target_layer(model: nn.Module) -> nn.Module:
    """Both ResNet-18 and ResNet-50 expose `layer4` as the final residual block -- the standard
    Grad-CAM target for ResNet architectures (highest-level spatial feature map)."""
    return model.layer4[-1]


def compute_gradcam(model: nn.Module, input_tensor: torch.Tensor, target_class: int = 1) -> np.ndarray:
    """Return a (H, W) float32 heatmap in [0, 1] for `input_tensor` (1, C, H, W), explaining
    `target_class` (default 1 = "wildfire")."""
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    model.eval()
    target_layer = get_target_layer(model)
    with GradCAM(model=model, target_layers=[target_layer]) as cam:
        grayscale_cam = cam(input_tensor=input_tensor, targets=[ClassifierOutputTarget(target_class)])
    return grayscale_cam[0]


def overlay_heatmap(image_tensor: torch.Tensor, heatmap: np.ndarray) -> np.ndarray:
    """Denormalize `image_tensor` (C, H, W) back to [0, 1] RGB and overlay `heatmap` on it,
    returning a uint8 (H, W, 3) array ready to save as an image."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    denorm = (image_tensor.cpu() * std + mean).clamp(0, 1)
    rgb = denorm.permute(1, 2, 0).numpy()
    overlay = show_cam_on_image(rgb, heatmap, use_rgb=True)
    return overlay
