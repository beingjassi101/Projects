"""Unit tests for data pipeline."""

import sys
from pathlib import Path

import pytest
import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import CLASS_NAMES, CLASS_TO_IDX, IDX_TO_CLASS
from src.data.transforms import (
    get_train_transforms,
    get_eval_transforms,
    get_transforms_for_model,
)


class TestClassMapping:
    """Tests for class label mappings."""

    def test_class_count(self):
        assert len(CLASS_NAMES) == 7

    def test_class_names(self):
        expected = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
        assert CLASS_NAMES == expected

    def test_bidirectional_mapping(self):
        for name, idx in CLASS_TO_IDX.items():
            assert IDX_TO_CLASS[idx] == name


class TestTransforms:
    """Tests for data augmentation transforms."""

    def test_train_transforms_224(self):
        transform = get_train_transforms(input_size=224)
        from PIL import Image
        img = Image.fromarray(np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8))
        result = transform(img)
        assert result.shape == (3, 224, 224)

    def test_train_transforms_299(self):
        transform = get_train_transforms(input_size=299)
        from PIL import Image
        img = Image.fromarray(np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8))
        result = transform(img)
        assert result.shape == (3, 299, 299)

    def test_eval_transforms(self):
        transform = get_eval_transforms(input_size=224)
        from PIL import Image
        img = Image.fromarray(np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8))
        result = transform(img)
        assert result.shape == (3, 224, 224)

    def test_transforms_for_two_channel(self):
        transforms = get_transforms_for_model("two_channel", is_training=True)
        assert "transform_resnet" in transforms
        assert "transform_inception" in transforms

    def test_transforms_for_resnet(self):
        transforms = get_transforms_for_model("resnet152", is_training=False)
        assert "transform" in transforms

    def test_invalid_model_type(self):
        with pytest.raises(ValueError):
            get_transforms_for_model("unknown_model")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
