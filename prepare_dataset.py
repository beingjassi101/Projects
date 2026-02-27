"""
Dataset Preprocessing Pipeline.

Processes the raw ISIC 2018 dataset into train/val/test splits
with proper label formatting.

Usage:
    python src/data/prepare_dataset.py --input_dir data/raw --output_dir data/processed
"""

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def prepare_dataset(
    input_dir: str = "data/raw",
    output_dir: str = "data/processed",
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
):
    """
    Prepare the ISIC 2018 dataset with train/val/test splits.

    Args:
        input_dir: Directory containing raw downloaded data.
        output_dir: Output directory for processed data.
        train_ratio: Fraction for training set.
        val_ratio: Fraction for validation set.
        test_ratio: Fraction for test set.
        random_seed: Random seed for reproducibility.
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    print("Loading ground truth labels...")
    gt_path = input_dir / "ISIC2018_Task3_Training_GroundTruth.csv"

    if not gt_path.exists():
        print(f"Error: Ground truth file not found at {gt_path}")
        print("Please download the dataset first using:")
        print("  python src/data/download_dataset.py")
        return

    # Load labels (one-hot format) and convert to single label
    df = pd.read_csv(gt_path)
    label_columns = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
    df["label"] = df[label_columns].idxmax(axis=1)

    print(f"Total samples: {len(df)}")
    print(f"Class distribution:\n{df['label'].value_counts()}")

    # Stratified split
    train_df, temp_df = train_test_split(
        df, test_size=(val_ratio + test_ratio),
        stratify=df["label"], random_state=random_seed,
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=test_ratio / (val_ratio + test_ratio),
        stratify=temp_df["label"], random_state=random_seed,
    )

    print(f"\nSplit sizes:")
    print(f"  Train: {len(train_df)}")
    print(f"  Val:   {len(val_df)}")
    print(f"  Test:  {len(test_df)}")

    # Create directories and copy files
    image_input_dir = input_dir / "ISIC2018_Task3_Training_Input"

    for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        split_dir = output_dir / split_name
        img_dir = split_dir / "images"
        img_dir.mkdir(parents=True, exist_ok=True)

        # Save labels CSV
        split_df[["image", "label"]].to_csv(
            split_dir / "labels.csv", index=False
        )

        # Copy images
        print(f"Copying {split_name} images...")
        for _, row in split_df.iterrows():
            src = image_input_dir / f"{row['image']}.jpg"
            dst = img_dir / f"{row['image']}.jpg"
            if src.exists():
                shutil.copy2(src, dst)

    print(f"\nDataset prepared at {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, default="data/raw")
    parser.add_argument("--output_dir", type=str, default="data/processed")
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    prepare_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.seed,
    )
