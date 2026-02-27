"""
Evaluation Metrics for Skin Lesion Classification.

Provides AUC, F1, accuracy, and other metrics with support for
multi-class classification and per-class breakdowns.
"""

import numpy as np
import torch
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from typing import Dict, List, Optional, Tuple


def compute_auc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    num_classes: int = 7,
    average: str = "macro",
) -> Tuple[float, Dict[str, float]]:
    """
    Compute AUC score (macro-averaged and per-class).

    Args:
        y_true: Ground truth labels of shape (n_samples,).
        y_prob: Predicted probabilities of shape (n_samples, num_classes).
        num_classes: Number of classes.
        average: Averaging method ('macro', 'micro', 'weighted').

    Returns:
        Tuple of (mean_auc, per_class_auc_dict).
    """
    from src.data.dataset import IDX_TO_CLASS

    # One-hot encode ground truth
    y_true_onehot = np.eye(num_classes)[y_true.astype(int)]

    # Compute per-class AUC
    per_class_auc = {}
    for i in range(num_classes):
        try:
            class_name = IDX_TO_CLASS.get(i, f"class_{i}")
            auc = roc_auc_score(y_true_onehot[:, i], y_prob[:, i])
            per_class_auc[class_name] = auc
        except ValueError:
            per_class_auc[class_name] = float("nan")

    # Compute mean AUC
    mean_auc = roc_auc_score(
        y_true_onehot, y_prob, multi_class="ovr", average=average
    )

    return mean_auc, per_class_auc


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    num_classes: int = 7,
) -> Dict:
    """
    Compute comprehensive evaluation metrics.

    Returns:
        Dictionary containing accuracy, F1, AUC, and classification report.
    """
    accuracy = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    mean_auc, per_class_auc = compute_auc(y_true, y_prob, num_classes)

    return {
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "mean_auc": mean_auc,
        "per_class_auc": per_class_auc,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


class MetricTracker:
    """Tracks and accumulates metrics during training/evaluation."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.all_labels = []
        self.all_preds = []
        self.all_probs = []
        self.running_loss = 0.0
        self.num_batches = 0

    def update(
        self,
        labels: torch.Tensor,
        logits: torch.Tensor,
        loss: float,
    ):
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        self.all_labels.extend(labels.cpu().numpy())
        self.all_preds.extend(preds.cpu().numpy())
        self.all_probs.extend(probs.detach().cpu().numpy())
        self.running_loss += loss
        self.num_batches += 1

    def compute(self) -> Dict:
        y_true = np.array(self.all_labels)
        y_pred = np.array(self.all_preds)
        y_prob = np.array(self.all_probs)

        metrics = compute_metrics(y_true, y_pred, y_prob)
        metrics["avg_loss"] = self.running_loss / max(self.num_batches, 1)
        return metrics
