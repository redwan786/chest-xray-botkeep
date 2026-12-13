"""
SECTION — MODEL REGISTRY (Phase 5)
====================================
Every architecture the framework knows about is described in one place:
how to build it (pretrained + partial fine-tuning), how many parameters it
has, and — for Grad-CAM/Grad-CAM++ (Phase 11) — which layer(s) to hook and
whether its activations need a reshape transform before CAM can treat them
as a spatial (B, C, H, W) map.

IMPORTANT — checkpoint compatibility: the four ORIGINAL builders
(build_resnet, build_efficientnet, build_densenet, build_vit) are copied
verbatim from the original chest_xray_detection.py / predict.py. Do not
"clean them up" — any structural change would make already-saved
models/best_*.pth checkpoints fail to load.
"""
import re

import timm
import torch
import torch.nn as nn
from torchvision import models as tv_models


# ============================================================
# Original 4 baseline builders — UNCHANGED architecture
# ============================================================
def build_resnet(num_classes: int, pretrained: bool = True) -> nn.Module:
    """ResNet50 — layer4 + fc trainable (partial fine-tuning).

    pretrained=False when the caller (predict.py / the HF app) is about to
    immediately overwrite every weight with a fine-tuned checkpoint anyway —
    skips a pointless ImageNet-weights download and network dependency at
    inference time.
    """
    weights = tv_models.ResNet50_Weights.DEFAULT if pretrained else None
    model = tv_models.resnet50(weights=weights)
    for name, param in model.named_parameters():
        param.requires_grad = ("layer4" in name) or ("fc" in name)
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(model.fc.in_features, num_classes),
    )
    return model


def build_efficientnet(num_classes: int, pretrained: bool = True) -> nn.Module:
    """EfficientNet-B0 — blocks.6 + classifier trainable."""
    model = timm.create_model("efficientnet_b0", pretrained=pretrained)
    for name, param in model.named_parameters():
        param.requires_grad = ("blocks.6" in name) or ("classifier" in name)
    model.classifier = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(model.classifier.in_features, num_classes),
    )
    return model


def build_densenet(num_classes: int, pretrained: bool = True) -> nn.Module:
    """DenseNet121 — denseblock4 + classifier trainable."""
    weights = tv_models.DenseNet121_Weights.DEFAULT if pretrained else None
    model = tv_models.densenet121(weights=weights)
    for name, param in model.named_parameters():
        param.requires_grad = ("denseblock4" in name) or ("classifier" in name)
    model.classifier = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(model.classifier.in_features, num_classes),
    )
    return model


def build_vit(num_classes: int, pretrained: bool = True) -> nn.Module:
    """ViT-B/16 — last 2 blocks (10, 11) + head trainable."""
    model = timm.create_model("vit_base_patch16_224", pretrained=pretrained)
    for name, param in model.named_parameters():
        param.requires_grad = (
            ("blocks.10" in name) or ("blocks.11" in name) or ("head" in name)
        )
    model.head = nn.Linear(model.head.in_features, num_classes)
    return model


# ============================================================
# Modern architectures (Phase 5 addition)
# ============================================================
def _unfreeze_last_block_and_head(model: nn.Module, block_pattern: str, head_keywords):
    """Generic partial-fine-tuning helper for timm models whose backbone is
    organized into numbered stage/block groups (stages.N / layers.N / blocks.N).

    Finds the highest block index N actually present in the model's parameter
    names and unfreezes only that last group plus anything matching
    head_keywords (classifier head names). This mirrors the "unfreeze the
    last deep block + head" strategy used by the four original builders,
    generalized so it doesn't depend on hardcoding an index that may not
    match a given timm version's block count.
    """
    pattern = re.compile(block_pattern)
    indices = set()
    for name, _ in model.named_parameters():
        m = pattern.search(name)
        if m:
            indices.add(int(m.group(1)))
    last_idx = max(indices) if indices else None

    for name, param in model.named_parameters():
        m = pattern.search(name)
        is_last_block = bool(m and int(m.group(1)) == last_idx)
        is_head = any(k in name for k in head_keywords)
        param.requires_grad = is_last_block or is_head
    return last_idx


def build_convnext_tiny(num_classes: int, pretrained: bool = True) -> nn.Module:
    """ConvNeXt-Tiny — last stage + head trainable.

    timm's `num_classes` / `drop_rate` kwargs build a correctly-shaped
    Dropout+Linear-equivalent head for us (ConvNeXt's head module layout
    differs slightly from torchvision's simple `.fc` / `.classifier`
    attributes, so we let timm handle head construction rather than poking
    internals by hand as the legacy builders do).
    """
    model = timm.create_model(
        "convnext_tiny", pretrained=pretrained, num_classes=num_classes, drop_rate=0.5
    )
    _unfreeze_last_block_and_head(model, r"stages\.(\d+)\.", head_keywords=("head",))
    return model


def build_swin_tiny(num_classes: int, pretrained: bool = True) -> nn.Module:
    """Swin-Tiny — last transformer stage + head trainable."""
    model = timm.create_model(
        "swin_tiny_patch4_window7_224",
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=0.5,
    )
    _unfreeze_last_block_and_head(model, r"layers\.(\d+)\.", head_keywords=("head",))
    return model


def build_efficientnetv2_s(num_classes: int, pretrained: bool = True) -> nn.Module:
    """EfficientNetV2-S — last block group + head trainable."""
    model = timm.create_model(
        "tf_efficientnetv2_s", pretrained=pretrained, num_classes=num_classes, drop_rate=0.5
    )
    _unfreeze_last_block_and_head(
        model, r"blocks\.(\d+)\.", head_keywords=("classifier", "conv_head")
    )
    return model


# ============================================================
# Grad-CAM / Grad-CAM++ target-layer resolution (Phase 11)
# Each resolver takes the *built* model and returns a list of target layers
# for pytorch_grad_cam. CNN resolvers point at the last conv-producing module
# (a genuine (B, C, H, W) activation). Transformer resolvers point at the
# last block's pre-attention norm and pair it with a reshape transform,
# since CNN target-layer logic does not apply to token sequences.
# ============================================================
def _resnet_target_layers(model):
    return [model.layer4[-1]]


def _densenet_target_layers(model):
    return [model.features.denseblock4.denselayer16.conv2]


def _efficientnet_target_layers(model):
    if hasattr(model, "conv_head"):
        return [model.conv_head]
    return [model.blocks[-1]]


def _vit_target_layers(model):
    return [model.blocks[-1].norm1]


def _convnext_target_layers(model):
    return [model.stages[-1].blocks[-1]]


def _swin_target_layers(model):
    return [model.layers[-1].blocks[-1].norm1]


def transformer_reshape_transform(tensor, height=None, width=None):
    """Reshape a transformer token sequence (B, N, C) into a spatial
    (B, C, H, W) map so Grad-CAM/Grad-CAM++ can treat it like a CNN feature
    map. Handles both the ViT case (N = H*W + 1 class token, which is
    dropped) and the Swin case (N = H*W, no class token) by falling back to
    a square grid inferred from the token count when height/width aren't given.
    """
    if tensor.dim() == 4:
        # timm >= 0.9 Swin blocks emit channel-last feature maps (B, H, W, C): convert to (B, C, H, W).
        # (Previously returned unchanged, so Grad-CAM averaged over the wrong axis -> near-zero Swin CAMs.)
        if tensor.shape[1] == tensor.shape[2] and tensor.shape[3] != tensor.shape[1]:
            return tensor.permute(0, 3, 1, 2)
        return tensor
    if tensor.dim() != 3:
        return tensor
    b, n, c = tensor.shape
    side = int(round(n ** 0.5))
    if height is None or width is None:
        if side * side != n:
            # class token present (ViT-style) — drop it and recompute the grid
            tensor = tensor[:, 1:, :]
            n = n - 1
            side = int(round(n ** 0.5))
        height = width = side
    result = tensor.reshape(b, height, width, c)
    return result.permute(0, 3, 1, 2)


# ============================================================
# The registry
# ============================================================
MODEL_REGISTRY = {
    "ResNet50": dict(
        build_fn=build_resnet,
        family="cnn",
        is_transformer=False,
        target_layers_fn=_resnet_target_layers,
        reshape_transform=None,
        checkpoint_name="best_resnet50.pth",
    ),
    "EfficientNet": dict(
        build_fn=build_efficientnet,
        family="cnn",
        is_transformer=False,
        target_layers_fn=_efficientnet_target_layers,
        reshape_transform=None,
        checkpoint_name="best_efficientnet.pth",
    ),
    "DenseNet": dict(
        build_fn=build_densenet,
        family="cnn",
        is_transformer=False,
        target_layers_fn=_densenet_target_layers,
        reshape_transform=None,
        checkpoint_name="best_densenet.pth",
    ),
    "ViT": dict(
        build_fn=build_vit,
        family="transformer",
        is_transformer=True,
        target_layers_fn=_vit_target_layers,
        reshape_transform=transformer_reshape_transform,
        checkpoint_name="best_vit.pth",
    ),
    "ConvNeXt": dict(
        build_fn=build_convnext_tiny,
        family="cnn",
        is_transformer=False,
        target_layers_fn=_convnext_target_layers,
        reshape_transform=None,
        checkpoint_name="best_convnext.pth",
    ),
    "Swin": dict(
        build_fn=build_swin_tiny,
        family="transformer",
        is_transformer=True,
        target_layers_fn=_swin_target_layers,
        reshape_transform=transformer_reshape_transform,
        checkpoint_name="best_swin.pth",
    ),
    "EfficientNetV2": dict(
        build_fn=build_efficientnetv2_s,
        family="cnn",
        is_transformer=False,
        target_layers_fn=_efficientnet_target_layers,
        reshape_transform=None,
        checkpoint_name="best_efficientnetv2.pth",
    ),
}


def build_model(model_key: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    if model_key not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model key '{model_key}'. Known keys: {list(MODEL_REGISTRY)}"
        )
    return MODEL_REGISTRY[model_key]["build_fn"](num_classes, pretrained=pretrained)


def get_gradcam_target_layers(model_key: str, model: nn.Module):
    return MODEL_REGISTRY[model_key]["target_layers_fn"](model)


def get_reshape_transform(model_key: str):
    return MODEL_REGISTRY[model_key]["reshape_transform"]


def checkpoint_path(model_key: str, models_dir: str = "models") -> str:
    import os

    return os.path.join(models_dir, MODEL_REGISTRY[model_key]["checkpoint_name"])


def discover_available_checkpoints(models_dir: str = "models") -> dict:
    """{model_key: checkpoint_path} for every registry entry whose checkpoint
    file actually exists on disk. Used by Stage 2 scripts (stage2_pipeline.py)
    to work with however many of the 7 architectures have been trained."""
    import os

    available = {}
    for key in MODEL_REGISTRY:
        path = checkpoint_path(key, models_dir)
        if os.path.exists(path):
            available[key] = path
    return available


def count_parameters(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


@torch.no_grad()
def measure_inference_time(model: nn.Module, device, image_size: int = 224, num_runs: int = 100) -> float:
    """Average single-image forward-pass latency in milliseconds, GPU-synced."""
    model.eval()
    dummy = torch.randn(1, 3, image_size, image_size, device=device)
    for _ in range(10):
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    import time

    start = time.time()
    for _ in range(num_runs):
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.time() - start) / num_runs * 1000.0
