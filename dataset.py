"""
Custom Dataset Classes for Skin Lesion Detection.

Provides dataset implementations for both single-channel and two-channel
models, with support for the ISIC 2018 dataset format.
"""

import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler


# ISIC 2018 lesion class mapping
CLASS_NAMES = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {idx: name for name, idx in CLASS_TO_IDX.items()}


class SkinLesionDataset(Dataset):
    """
    Single-channel dataset for skin lesion images.

    Loads dermoscopic images and their corresponding labels for training
    single-channel models (ResNet152 or InceptionV3).

    Args:
        image_dir: Path to directory containing images.
        labels_csv: Path to CSV file with columns [image, label].
        transform: Optional torchvision transforms to apply.
        target_size: Tuple of (height, width) to resize images.
    """

    def __init__(
        self,
        image_dir: str,
        labels_csv: str,
        transform: Optional[Callable] = None,
        target_size: Tuple[int, int] = (224, 224),
    ):
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.target_size = target_size

        # Load labels
        self.labels_df = pd.read_csv(labels_csv)
        self.image_names = self.labels_df["image"].tolist()
        self.labels = self.labels_df["label"].map(CLASS_TO_IDX).tolist()

    def __len__(self) -> int:
        return len(self.image_names)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        # Load image
        img_name = self.image_names[idx]
        img_path = self.image_dir / f"{img_name}.jpg"
        image = Image.open(img_path).convert("RGB")

        # Resize
        image = image.resize(self.target_size, Image.BILINEAR)

        # Apply transforms
        if self.transform:
            image = self.transform(image)

        label = self.labels[idx]
        return image, label

    def get_class_weights(self) -> torch.Tensor:
        """Compute inverse frequency class weights for balanced training."""
        labels_array = np.array(self.labels)
        class_counts = np.bincount(labels_array, minlength=len(CLASS_NAMES))
        total = len(labels_array)
        weights = total / (len(CLASS_NAMES) * class_counts.astype(float))
        return torch.FloatTensor(weights)

    def get_sample_weights(self) -> torch.Tensor:
        """Compute per-sample weights for WeightedRandomSampler."""
        class_weights = self.get_class_weights()
        sample_weights = torch.FloatTensor(
            [class_weights[label] for label in self.labels]
        )
        return sample_weights


class TwoChannelDataset(Dataset):
    """
    Two-channel dataset for the fusion model.

    Returns two versions of each image: one resized for ResNet152 (224x224)
    and one for InceptionV3 (299x299), along with the label.

    Args:
        image_dir: Path to directory containing images.
        labels_csv: Path to CSV file with columns [image, label].
        transform_resnet: Transforms for ResNet152 channel.
        transform_inception: Transforms for InceptionV3 channel.
    """

    def __init__(
        self,
        image_dir: str,
        labels_csv: str,
        transform_resnet: Optional[Callable] = None,
        transform_inception: Optional[Callable] = None,
    ):
        self.image_dir = Path(image_dir)
        self.transform_resnet = transform_resnet
        self.transform_inception = transform_inception

        # Load labels
        self.labels_df = pd.read_csv(labels_csv)
        self.image_names = self.labels_df["image"].tolist()
        self.labels = self.labels_df["label"].map(CLASS_TO_IDX).tolist()

    def __len__(self) -> int:
        return len(self.image_names)

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        # Load image
        img_name = self.image_names[idx]
        img_path = self.image_dir / f"{img_name}.jpg"
        image = Image.open(img_path).convert("RGB")

        # Create two versions for each channel
        img_resnet = image.resize((224, 224), Image.BILINEAR)
        img_inception = image.resize((299, 299), Image.BILINEAR)

        # Apply channel-specific transforms
        if self.transform_resnet:
            img_resnet = self.transform_resnet(img_resnet)
        if self.transform_inception:
            img_inception = self.transform_inception(img_inception)

        label = self.labels[idx]
        return img_resnet, img_inception, label

    def get_class_weights(self) -> torch.Tensor:
        """Compute inverse frequency class weights."""
        labels_array = np.array(self.labels)
        class_counts = np.bincount(labels_array, minlength=len(CLASS_NAMES))
        total = len(labels_array)
        weights = total / (len(CLASS_NAMES) * class_counts.astype(float))
        return torch.FloatTensor(weights)

    def get_sample_weights(self) -> torch.Tensor:
        """Compute per-sample weights for WeightedRandomSampler."""
        class_weights = self.get_class_weights()
        return torch.FloatTensor(
            [class_weights[label] for label in self.labels]
        )


def create_data_loaders(
    data_dir: str,
    model_type: str = "two_channel",
    batch_size: int = 16,
    num_workers: int = 4,
    transform_resnet: Optional[Callable] = None,
    transform_inception: Optional[Callable] = None,
    use_weighted_sampling: bool = True,
) -> Dict[str, DataLoader]:
    """
    Create train, validation, and test data loaders.

    Args:
        data_dir: Root data directory containing train/val/test splits.
        model_type: One of 'two_channel', 'resnet152', 'inceptionv3'.
        batch_size: Batch size for data loaders.
        num_workers: Number of data loading workers.
        transform_resnet: Transforms for ResNet input.
        transform_inception: Transforms for Inception input.
        use_weighted_sampling: Whether to use weighted random sampling.

    Returns:
        Dictionary with 'train', 'val', 'test' DataLoader instances.
    """
    data_dir = Path(data_dir)
    loaders = {}

    for split in ["train", "val", "test"]:
        image_dir = data_dir / split / "images"
        labels_csv = data_dir / split / "labels.csv"

        if model_type == "two_channel":
            dataset = TwoChannelDataset(
                image_dir=str(image_dir),
                labels_csv=str(labels_csv),
                transform_resnet=transform_resnet,
                transform_inception=transform_inception,
            )
        else:
            target_size = (224, 224) if model_type == "resnet152" else (299, 299)
            transform = transform_resnet if model_type == "resnet152" else transform_inception
            dataset = SkinLesionDataset(
                image_dir=str(image_dir),
                labels_csv=str(labels_csv),
                transform=transform,
                target_size=target_size,
            )

        # Weighted sampling for training set only
        sampler = None
        shuffle = split == "train"
        if split == "train" and use_weighted_sampling:
            sample_weights = dataset.get_sample_weights()
            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(sample_weights),
                replacement=True,
            )
            shuffle = False  # Mutually exclusive with sampler

        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=(split == "train"),
        )

    return loaders
