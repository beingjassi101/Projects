"""
Data Augmentation Transforms for Skin Lesion Images.

Provides augmentation pipelines optimized for dermoscopic images,
with separate configurations for training and evaluation.
"""

import torchvision.transforms as T
from typing import Dict, Optional, Tuple


# ImageNet normalization values
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transforms(
    input_size: int = 224,
    mean: Tuple[float, ...] = IMAGENET_MEAN,
    std: Tuple[float, ...] = IMAGENET_STD,
) -> T.Compose:
    """
    Get training augmentation pipeline.

    Includes geometric and photometric augmentations suitable for
    dermoscopic image analysis.
    """
    return T.Compose([
        T.Resize((input_size, input_size)),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.RandomRotation(degrees=30),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
        T.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])


def get_eval_transforms(
    input_size: int = 224,
    mean: Tuple[float, ...] = IMAGENET_MEAN,
    std: Tuple[float, ...] = IMAGENET_STD,
) -> T.Compose:
    """Get evaluation/test transforms (resize + normalize only)."""
    return T.Compose([
        T.Resize((input_size, input_size)),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])


def get_transforms_for_model(
    model_type: str, is_training: bool = True
) -> Dict[str, T.Compose]:
    """
    Get appropriate transforms based on model type.

    Args:
        model_type: One of 'two_channel', 'resnet152', 'inceptionv3'.
        is_training: Whether to use training augmentations.

    Returns:
        Dictionary with transform pipelines.
    """
    transform_fn = get_train_transforms if is_training else get_eval_transforms

    if model_type == "two_channel":
        return {
            "transform_resnet": transform_fn(input_size=224),
            "transform_inception": transform_fn(input_size=299),
        }
    elif model_type == "resnet152":
        return {"transform": transform_fn(input_size=224)}
    elif model_type == "inceptionv3":
        return {"transform": transform_fn(input_size=299)}
    else:
        raise ValueError(f"Unknown model type: {model_type}")
