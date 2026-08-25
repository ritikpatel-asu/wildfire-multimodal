import numpy as np
import torch

from src.vision.explain import get_target_layer, overlay_heatmap
from src.vision.model import build_model


def test_get_target_layer_resnet18():
    model = build_model("resnet18", pretrained=False)
    layer = get_target_layer(model)
    assert layer is not None


def test_get_target_layer_resnet50():
    model = build_model("resnet50", pretrained=False)
    layer = get_target_layer(model)
    assert layer is not None


def test_overlay_heatmap_shape_and_dtype():
    image_tensor = torch.zeros(3, 32, 32)
    heatmap = np.random.rand(32, 32).astype(np.float32)
    overlay = overlay_heatmap(image_tensor, heatmap)
    assert overlay.shape == (32, 32, 3)
    assert overlay.dtype == np.uint8
