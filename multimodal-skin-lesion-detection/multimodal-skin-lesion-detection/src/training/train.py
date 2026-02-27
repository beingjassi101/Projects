"""
Training Script for Skin Lesion Detection Models.

Supports training of:
- ResNet152 (single-channel baseline)
- InceptionV3 (single-channel baseline)
- Two-Channel fusion model (ResNet152 + InceptionV3)

Usage:
    python src/training/train.py --config configs/two_channel.yaml
    python src/training/train.py --config configs/resnet152.yaml
    python src/training/train.py --config configs/inceptionv3.yaml
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.models import (
    build_resnet152_channel,
    build_inception_channel,
    build_two_channel_model,
)
from src.data.dataset import create_data_loaders
from src.data.transforms import get_transforms_for_model
from src.utils.metrics import MetricTracker
from src.utils.logger import TrainingLogger


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def build_model(config: dict) -> nn.Module:
    """Build model based on configuration."""
    model_name = config["model"]["name"]

    if model_name == "two_channel":
        return build_two_channel_model(config)
    elif model_name == "resnet152":
        return build_resnet152_channel(
            pretrained=config["model"].get("pretrained", True),
            freeze_layers=config["model"].get("freeze_layers", True),
            unfreeze_from=config["model"].get("unfreeze_from", "layer4"),
            num_classes=config["model"].get("num_classes", 7),
        )
    elif model_name == "inceptionv3":
        return build_inception_channel(
            pretrained=config["model"].get("pretrained", True),
            freeze_layers=config["model"].get("freeze_layers", True),
            unfreeze_from=config["model"].get("unfreeze_from", "Mixed_7a"),
            num_classes=config["model"].get("num_classes", 7),
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")


def build_optimizer(model: nn.Module, config: dict) -> optim.Optimizer:
    """Build optimizer from config."""
    train_config = config["training"]
    lr = train_config["learning_rate"]
    weight_decay = train_config.get("weight_decay", 1e-5)

    if train_config["optimizer"] == "adam":
        return optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif train_config["optimizer"] == "sgd":
        return optim.SGD(
            model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay
        )
    elif train_config["optimizer"] == "adamw":
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {train_config['optimizer']}")


def build_scheduler(optimizer: optim.Optimizer, config: dict):
    """Build learning rate scheduler from config."""
    sched_config = config["training"].get("scheduler", {})
    sched_type = sched_config.get("type", "cosine_annealing")

    if sched_type == "cosine_annealing":
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=sched_config.get("T_max", 50),
            eta_min=sched_config.get("eta_min", 1e-7),
        )
    elif sched_type == "step":
        return optim.lr_scheduler.StepLR(
            optimizer,
            step_size=sched_config.get("step_size", 10),
            gamma=sched_config.get("gamma", 0.1),
        )
    else:
        return None


def train_one_epoch(
    model: nn.Module,
    data_loader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    model_type: str,
    metric_tracker: MetricTracker,
) -> dict:
    """Train the model for one epoch."""
    model.train()
    metric_tracker.reset()

    pbar = tqdm(data_loader, desc="Training", leave=False)

    for batch in pbar:
        if model_type == "two_channel":
            img_resnet, img_inception, labels = batch
            img_resnet = img_resnet.to(device)
            img_inception = img_inception.to(device)
            labels = labels.to(device)
            logits = model(img_resnet, img_inception)
        else:
            images, labels = batch
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)

        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        metric_tracker.update(labels, logits, loss.item())
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    return metric_tracker.compute()


@torch.no_grad()
def evaluate(
    model: nn.Module,
    data_loader,
    criterion: nn.Module,
    device: torch.device,
    model_type: str,
    metric_tracker: MetricTracker,
) -> dict:
    """Evaluate the model on validation/test data."""
    model.eval()
    metric_tracker.reset()

    for batch in tqdm(data_loader, desc="Evaluating", leave=False):
        if model_type == "two_channel":
            img_resnet, img_inception, labels = batch
            img_resnet = img_resnet.to(device)
            img_inception = img_inception.to(device)
            labels = labels.to(device)
            logits = model(img_resnet, img_inception)
        else:
            images, labels = batch
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)

        loss = criterion(logits, labels)
        metric_tracker.update(labels, logits, loss.item())

    return metric_tracker.compute()


def train(config_path: str):
    """Main training loop."""
    config = load_config(config_path)
    model_type = config["model"]["name"]
    train_config = config["training"]

    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Logger
    logger = TrainingLogger(
        log_dir=config["logging"]["log_dir"],
        experiment_name=model_type,
        use_tensorboard=config["logging"].get("tensorboard", True),
    )

    # Transforms
    train_transforms = get_transforms_for_model(model_type, is_training=True)
    eval_transforms = get_transforms_for_model(model_type, is_training=False)

    # Data loaders
    loaders = create_data_loaders(
        data_dir=config["data"]["data_dir"],
        model_type=model_type,
        batch_size=train_config["batch_size"],
        **train_transforms,
    )

    # Model
    model = build_model(config).to(device)

    # Loss with class weights
    if train_config.get("class_weights") == "balanced":
        class_weights = loaders["train"].dataset.get_class_weights().to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()

    # Optimizer & Scheduler
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)

    # Metric trackers
    train_tracker = MetricTracker()
    val_tracker = MetricTracker()

    # Training loop
    best_val_auc = 0.0
    patience_counter = 0
    patience = train_config.get("early_stopping", {}).get("patience", 10)

    checkpoint_dir = Path(config["logging"]["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, train_config["epochs"] + 1):
        print(f"\nEpoch {epoch}/{train_config['epochs']}")
        print("-" * 50)

        # Train
        train_metrics = train_one_epoch(
            model, loaders["train"], criterion, optimizer,
            device, model_type, train_tracker,
        )
        logger.log_epoch(epoch, train_metrics, prefix="train")

        # Validate
        val_metrics = evaluate(
            model, loaders["val"], criterion, device, model_type, val_tracker,
        )
        logger.log_epoch(epoch, val_metrics, prefix="val")

        # Scheduler step
        if scheduler:
            scheduler.step()

        # Print summary
        print(f"  Train Loss: {train_metrics['avg_loss']:.4f} | "
              f"Train AUC: {train_metrics['mean_auc']:.4f}")
        print(f"  Val Loss:   {val_metrics['avg_loss']:.4f} | "
              f"Val AUC:   {val_metrics['mean_auc']:.4f}")

        # Checkpointing
        if val_metrics["mean_auc"] > best_val_auc:
            best_val_auc = val_metrics["mean_auc"]
            patience_counter = 0
            checkpoint_path = checkpoint_dir / f"best_{model_type}.pth"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_auc": best_val_auc,
                "config": config,
            }, checkpoint_path)
            logger.log_message(f"  ✓ New best model saved (AUC: {best_val_auc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.log_message(f"  Early stopping at epoch {epoch}")
                break

    # Final test evaluation
    print("\n" + "=" * 50)
    print("Final Test Evaluation")
    print("=" * 50)

    # Load best model
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_tracker = MetricTracker()
    test_metrics = evaluate(
        model, loaders["test"], criterion, device, model_type, test_tracker,
    )

    print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Test F1 (macro): {test_metrics['f1_macro']:.4f}")
    print(f"Test AUC: {test_metrics['mean_auc']:.4f}")
    print(f"\nPer-class AUC:")
    for cls, auc_val in test_metrics["per_class_auc"].items():
        print(f"  {cls}: {auc_val:.4f}")

    logger.close()
    return test_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train skin lesion detection model")
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to configuration YAML file",
    )
    args = parser.parse_args()
    train(args.config)
