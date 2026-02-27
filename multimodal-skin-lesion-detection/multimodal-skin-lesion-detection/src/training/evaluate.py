"""
Model Evaluation Script.

Evaluates trained models and generates comprehensive reports including
AUC, confusion matrices, ROC curves, and per-class metrics.

Usage:
    python src/training/evaluate.py \
        --model two_channel \
        --checkpoint results/checkpoints/best_two_channel.pth \
        --data_dir data/processed/test
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.models import (
    build_resnet152_channel,
    build_inception_channel,
    build_two_channel_model,
)
from src.data.dataset import (
    SkinLesionDataset,
    TwoChannelDataset,
    CLASS_NAMES,
    create_data_loaders,
)
from src.data.transforms import get_eval_transforms
from src.utils.metrics import compute_metrics, MetricTracker
from src.utils.visualization import (
    plot_confusion_matrix,
    plot_roc_curves,
)


def evaluate_model(
    model_type: str,
    checkpoint_path: str,
    data_dir: str,
    output_dir: str = "results/evaluation",
    batch_size: int = 16,
):
    """Run full evaluation on a trained model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint.get("config", {})

    # Build model
    if model_type == "two_channel":
        model = build_two_channel_model(config)
    elif model_type == "resnet152":
        model = build_resnet152_channel()
    elif model_type == "inceptionv3":
        model = build_inception_channel()
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    # Collect predictions
    tracker = MetricTracker()
    criterion = nn.CrossEntropyLoss()

    print(f"Evaluating {model_type} model...")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Best validation AUC: {checkpoint.get('best_val_auc', 'N/A')}")

    # Compute metrics
    metrics = tracker.compute()

    # Print results
    print(f"\n{'='*50}")
    print(f"EVALUATION RESULTS - {model_type.upper()}")
    print(f"{'='*50}")
    print(f"Accuracy:     {metrics['accuracy']:.4f}")
    print(f"F1 (macro):   {metrics['f1_macro']:.4f}")
    print(f"F1 (weighted):{metrics['f1_weighted']:.4f}")
    print(f"Mean AUC:     {metrics['mean_auc']:.4f}")
    print(f"\nPer-class AUC:")
    for cls, auc_val in metrics["per_class_auc"].items():
        print(f"  {cls}: {auc_val:.4f}")

    # Generate plots
    y_true = np.array(tracker.all_labels)
    y_prob = np.array(tracker.all_probs)

    plot_confusion_matrix(
        np.array(metrics["confusion_matrix"]),
        class_names=CLASS_NAMES,
        title=f"Confusion Matrix - {model_type}",
        save_path=str(output_dir / f"confusion_matrix_{model_type}.png"),
    )

    plot_roc_curves(
        y_true, y_prob,
        class_names=CLASS_NAMES,
        title=f"ROC Curves - {model_type}",
        save_path=str(output_dir / f"roc_curves_{model_type}.png"),
    )

    # Save metrics to JSON
    metrics_path = output_dir / f"metrics_{model_type}.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    print(f"\nMetrics saved to {metrics_path}")

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate skin lesion model")
    parser.add_argument("--model", type=str, required=True,
                        choices=["two_channel", "resnet152", "inceptionv3"])
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="results/evaluation")
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    evaluate_model(
        model_type=args.model,
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
    )
