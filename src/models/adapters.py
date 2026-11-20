"""Phase 1 segmentation models with one common interface.

Every model takes a batch of RGB images (B, 3, H, W) and returns logits (B, 1, H, W) at input
resolution. Sigmoid and thresholding happen outside the models.

Architectures (Task 15 and 16):
    segformer_b0, segformer_b1      Hugging Face transformers, MiT encoder
    unetpp_convnext_tiny            segmentation-models-pytorch U-Net++, timm ConvNeXt-Tiny encoder
    unetpp_efficientnetv2_s         segmentation-models-pytorch U-Net++, timm EfficientNetV2-S encoder

pretrained=True loads ImageNet or hub weights and needs network on first use. pretrained=False gives
random weights with the same architecture, which the tests use.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

SEGFORMER_HUB_IDS = {"segformer_b0": "nvidia/mit-b0", "segformer_b1": "nvidia/mit-b1"}
SEGFORMER_DIMS = {
    # hidden sizes per stage (MiT-B0 and MiT-B1 published configurations)
    "segformer_b0": {"hidden_sizes": [32, 64, 160, 256], "depths": [2, 2, 2, 2]},
    "segformer_b1": {"hidden_sizes": [64, 128, 320, 512], "depths": [2, 2, 2, 2]},
}
UNETPP_ENCODERS = {
    "unetpp_convnext_tiny": "tu-convnext_tiny",
    "unetpp_efficientnetv2_s": "tu-tf_efficientnetv2_s",
}
ARCHITECTURES = tuple(SEGFORMER_HUB_IDS) + tuple(UNETPP_ENCODERS)


class SegFormerAdapter(nn.Module):
    """SegFormer with one output class, upsampled to input size."""

    def __init__(self, name: str, pretrained: bool) -> None:
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        if pretrained:
            self.net = SegformerForSemanticSegmentation.from_pretrained(
                SEGFORMER_HUB_IDS[name], num_labels=1, ignore_mismatched_sizes=True
            )
        else:
            config = SegformerConfig(num_labels=1, **SEGFORMER_DIMS[name])
            self.net = SegformerForSemanticSegmentation(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.net(pixel_values=x).logits
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)


class UNetPlusPlusAdapter(nn.Module):
    """segmentation-models-pytorch U-Net++ with one output channel."""

    def __init__(self, name: str, pretrained: bool) -> None:
        super().__init__()
        import segmentation_models_pytorch as smp

        encoder = UNETPP_ENCODERS[name]
        # timm-based encoders ("tu-...") take encoder_weights=True for their pretrained weights.
        # The string "imagenet" is for the built-in smp encoders only.
        weights: bool | str | None = None
        if pretrained:
            weights = True if encoder.startswith("tu-") else "imagenet"
        self.net = smp.UnetPlusPlus(
            encoder_name=encoder,
            encoder_weights=weights,
            in_channels=3,
            classes=1,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    """Build a Phase 1 model by name. See ARCHITECTURES."""
    if name in SEGFORMER_HUB_IDS:
        return SegFormerAdapter(name, pretrained)
    if name in UNETPP_ENCODERS:
        return UNetPlusPlusAdapter(name, pretrained)
    raise ValueError(f"Unknown architecture: {name}. Choose from {ARCHITECTURES}")
