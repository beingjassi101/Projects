"""Unit tests for model architectures."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.resnet_channel import ResNet152Channel
from src.models.inception_channel import InceptionV3Channel
from src.models.two_channel import TwoChannelModel


class TestResNet152Channel:
    """Tests for ResNet152 channel."""

    def test_output_shape_features(self):
        model = ResNet152Channel(pretrained=False)
        x = torch.randn(2, 3, 224, 224)
        features = model(x, return_features=True)
        assert features.shape == (2, 2048)

    def test_output_shape_logits(self):
        model = ResNet152Channel(pretrained=False, num_classes=7)
        x = torch.randn(2, 3, 224, 224)
        logits = model(x, return_features=False)
        assert logits.shape == (2, 7)

    def test_feature_dim(self):
        model = ResNet152Channel(pretrained=False)
        assert model.feature_dim == 2048

    def test_freeze_layers(self):
        model = ResNet152Channel(pretrained=False, freeze_layers=True, unfreeze_from="layer4")
        frozen = sum(1 for p in model.backbone.parameters() if not p.requires_grad)
        assert frozen > 0


class TestInceptionV3Channel:
    """Tests for InceptionV3 channel."""

    def test_output_shape_features(self):
        model = InceptionV3Channel(pretrained=False)
        x = torch.randn(2, 3, 299, 299)
        features = model(x, return_features=True)
        assert features.shape == (2, 2048)

    def test_output_shape_logits(self):
        model = InceptionV3Channel(pretrained=False, num_classes=7)
        x = torch.randn(2, 3, 299, 299)
        logits = model(x, return_features=False)
        assert logits.shape == (2, 7)

    def test_feature_dim(self):
        model = InceptionV3Channel(pretrained=False)
        assert model.feature_dim == 2048


class TestTwoChannelModel:
    """Tests for Two-Channel fusion model."""

    def test_output_shape(self):
        model = TwoChannelModel(
            num_classes=7,
            resnet_config={"pretrained": False},
            inception_config={"pretrained": False},
        )
        x_resnet = torch.randn(2, 3, 224, 224)
        x_inception = torch.randn(2, 3, 299, 299)
        logits = model(x_resnet, x_inception)
        assert logits.shape == (2, 7)

    def test_feature_extraction(self):
        model = TwoChannelModel(
            num_classes=7,
            resnet_config={"pretrained": False},
            inception_config={"pretrained": False},
        )
        x_resnet = torch.randn(2, 3, 224, 224)
        x_inception = torch.randn(2, 3, 299, 299)
        features = model(x_resnet, x_inception, return_features=True)
        assert features.shape == (2, 4096)

    def test_channel_predictions(self):
        model = TwoChannelModel(
            num_classes=7,
            resnet_config={"pretrained": False},
            inception_config={"pretrained": False},
        )
        x_resnet = torch.randn(2, 3, 224, 224)
        x_inception = torch.randn(2, 3, 299, 299)

        res_logits, inc_logits, fused_logits = model.get_channel_predictions(
            x_resnet, x_inception
        )
        assert res_logits.shape == (2, 7)
        assert inc_logits.shape == (2, 7)
        assert fused_logits.shape == (2, 7)

    def test_param_count(self):
        model = TwoChannelModel(
            num_classes=7,
            resnet_config={"pretrained": False},
            inception_config={"pretrained": False},
        )
        param_info = model.get_trainable_params()
        assert "total" in param_info
        assert param_info["total"] > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
