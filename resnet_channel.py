"""
ResNet152 Channel for the Two-Channel Skin Lesion Detection Model.

This module implements the ResNet152 branch of the Two-Channel architecture.
The model uses transfer learning from ImageNet pre-trained weights and extracts
2048-dimensional feature vectors for fusion with the InceptionV3 channel.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Optional


class ResNet152Channel(nn.Module):
    """
    ResNet152 feature extractor channel.

    Extracts 2048-dimensional feature representations from dermoscopic images
    using a pre-trained ResNet152 backbone with optional layer freezing for
    transfer learning.

    Args:
        pretrained: Whether to use ImageNet pre-trained weights.
        freeze_layers: Whether to freeze early layers for transfer learning.
        unfreeze_from: Name of the layer from which to unfreeze parameters.
                       Options: 'layer1', 'layer2', 'layer3', 'layer4'.
        num_classes: Number of output classes (used only in standalone mode).
    """

    def __init__(
        self,
        pretrained: bool = True,
        freeze_layers: bool = True,
        unfreeze_from: str = "layer4",
        num_classes: int = 7,
    ):
        super(ResNet152Channel, self).__init__()

        # Load pre-trained ResNet152
        weights = models.ResNet152_Weights.IMAGENET1K_V2 if pretrained else None
        self.backbone = models.resnet152(weights=weights)

        # Feature dimension from ResNet152's final pooling layer
        self.feature_dim = self.backbone.fc.in_features  # 2048

        # Remove the original classification head
        self.backbone.fc = nn.Identity()

        # Standalone classification head (used when model runs independently)
        self.classifier = nn.Sequential(
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

        # Freeze layers for transfer learning
        if freeze_layers:
            self._freeze_layers(unfreeze_from)

    def _freeze_layers(self, unfreeze_from: str) -> None:
        """Freeze all layers before the specified layer."""
        layer_names = ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4"]

        if unfreeze_from not in layer_names:
            raise ValueError(
                f"unfreeze_from must be one of {layer_names}, got '{unfreeze_from}'"
            )

        unfreeze_idx = layer_names.index(unfreeze_from)

        for name, param in self.backbone.named_parameters():
            layer_name = name.split(".")[0]
            if layer_name in layer_names[:unfreeze_idx]:
                param.requires_grad = False

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract feature representations without classification.

        Args:
            x: Input tensor of shape (batch_size, 3, 224, 224).

        Returns:
            Feature tensor of shape (batch_size, 2048).
        """
        return self.backbone(x)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor:
        """
        Forward pass through the ResNet152 channel.

        Args:
            x: Input tensor of shape (batch_size, 3, 224, 224).
            return_features: If True, return features instead of class logits.

        Returns:
            If return_features: Feature tensor of shape (batch_size, 2048).
            Otherwise: Class logits of shape (batch_size, num_classes).
        """
        features = self.extract_features(x)

        if return_features:
            return features

        return self.classifier(features)

    def get_trainable_params(self) -> int:
        """Return the number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_total_params(self) -> int:
        """Return the total number of parameters."""
        return sum(p.numel() for p in self.parameters())


def build_resnet152_channel(
    pretrained: bool = True,
    freeze_layers: bool = True,
    unfreeze_from: str = "layer4",
    num_classes: int = 7,
) -> ResNet152Channel:
    """Factory function to build a ResNet152 channel."""
    model = ResNet152Channel(
        pretrained=pretrained,
        freeze_layers=freeze_layers,
        unfreeze_from=unfreeze_from,
        num_classes=num_classes,
    )
    print(f"ResNet152 Channel built:")
    print(f"  Total parameters: {model.get_total_params():,}")
    print(f"  Trainable parameters: {model.get_trainable_params():,}")
    return model
