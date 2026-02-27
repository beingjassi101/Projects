"""
InceptionV3 Channel for the Two-Channel Skin Lesion Detection Model.

This module implements the InceptionV3 branch of the Two-Channel architecture.
The model uses transfer learning from ImageNet pre-trained weights and extracts
2048-dimensional feature vectors for fusion with the ResNet152 channel.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Optional


class InceptionV3Channel(nn.Module):
    """
    InceptionV3 feature extractor channel.

    Extracts 2048-dimensional feature representations from dermoscopic images
    using a pre-trained InceptionV3 backbone. Note that InceptionV3 requires
    299x299 input resolution.

    Args:
        pretrained: Whether to use ImageNet pre-trained weights.
        freeze_layers: Whether to freeze early layers for transfer learning.
        unfreeze_from: Name of the Inception block from which to unfreeze.
                       Options: 'Mixed_5b', 'Mixed_6a', 'Mixed_7a'.
        num_classes: Number of output classes (used only in standalone mode).
    """

    def __init__(
        self,
        pretrained: bool = True,
        freeze_layers: bool = True,
        unfreeze_from: str = "Mixed_7a",
        num_classes: int = 7,
    ):
        super(InceptionV3Channel, self).__init__()

        # Load pre-trained InceptionV3
        weights = models.Inception_V3_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.inception_v3(weights=weights, aux_logits=False)

        # Feature dimension from InceptionV3's final pooling layer
        self.feature_dim = self.backbone.fc.in_features  # 2048

        # Remove the original classification head
        self.backbone.fc = nn.Identity()

        # Standalone classification head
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
        """Freeze all layers before the specified Inception block."""
        found_unfreeze_point = False

        for name, param in self.backbone.named_parameters():
            module_name = name.split(".")[0]
            if module_name == unfreeze_from:
                found_unfreeze_point = True
            if not found_unfreeze_point:
                param.requires_grad = False

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract feature representations without classification.

        Args:
            x: Input tensor of shape (batch_size, 3, 299, 299).

        Returns:
            Feature tensor of shape (batch_size, 2048).
        """
        return self.backbone(x)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor:
        """
        Forward pass through the InceptionV3 channel.

        Args:
            x: Input tensor of shape (batch_size, 3, 299, 299).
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


def build_inception_channel(
    pretrained: bool = True,
    freeze_layers: bool = True,
    unfreeze_from: str = "Mixed_7a",
    num_classes: int = 7,
) -> InceptionV3Channel:
    """Factory function to build an InceptionV3 channel."""
    model = InceptionV3Channel(
        pretrained=pretrained,
        freeze_layers=freeze_layers,
        unfreeze_from=unfreeze_from,
        num_classes=num_classes,
    )
    print(f"InceptionV3 Channel built:")
    print(f"  Total parameters: {model.get_total_params():,}")
    print(f"  Trainable parameters: {model.get_trainable_params():,}")
    return model
