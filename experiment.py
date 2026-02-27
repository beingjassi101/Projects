"""
Hyperparameter Experiment Runner.

Runs systematic experiments across learning rates, dataset sizes,
and model permutations to find optimal configurations.

Usage:
    python src/training/experiment.py --sweep learning_rate --values 1e-5 5e-5 1e-4 5e-4 1e-3
    python src/training/experiment.py --sweep dataset_size --values mini balanced full
    python src/training/experiment.py --sweep model_permutation
"""

import argparse
import json
import copy
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, List

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.training.train import train, load_config


def run_learning_rate_sweep(
    base_config_path: str,
    learning_rates: List[float],
    output_dir: str = "results/experiments",
) -> Dict:
    """Run experiments across different learning rates."""
    results = {}
    output_dir = Path(output_dir) / "lr_sweep"
    output_dir.mkdir(parents=True, exist_ok=True)

    base_config = load_config(base_config_path)

    for lr in learning_rates:
        print(f"\n{'='*60}")
        print(f"EXPERIMENT: Learning Rate = {lr}")
        print(f"{'='*60}")

        config = copy.deepcopy(base_config)
        config["training"]["learning_rate"] = lr
        config["logging"]["log_dir"] = str(output_dir / f"lr_{lr}")
        config["logging"]["checkpoint_dir"] = str(output_dir / f"lr_{lr}" / "checkpoints")

        # Save temp config
        temp_config_path = output_dir / f"config_lr_{lr}.yaml"
        with open(temp_config_path, "w") as f:
            yaml.dump(config, f)

        try:
            metrics = train(str(temp_config_path))
            results[str(lr)] = {
                "mean_auc": metrics["mean_auc"],
                "accuracy": metrics["accuracy"],
                "f1_macro": metrics["f1_macro"],
            }
        except Exception as e:
            print(f"Experiment failed for lr={lr}: {e}")
            results[str(lr)] = {"error": str(e)}

    # Save results
    results_path = output_dir / "lr_sweep_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print("LEARNING RATE SWEEP RESULTS")
    print(f"{'='*60}")
    for lr, res in results.items():
        if "error" not in res:
            print(f"LR={lr}: AUC={res['mean_auc']:.4f}")
        else:
            print(f"LR={lr}: FAILED - {res['error']}")

    return results


def run_dataset_size_sweep(
    base_config_path: str,
    sizes: List[str],
    output_dir: str = "results/experiments",
) -> Dict:
    """Run experiments across different dataset sizes."""
    results = {}
    output_dir = Path(output_dir) / "dataset_sweep"
    output_dir.mkdir(parents=True, exist_ok=True)

    base_config = load_config(base_config_path)

    for size in sizes:
        print(f"\n{'='*60}")
        print(f"EXPERIMENT: Dataset Size = {size}")
        print(f"{'='*60}")

        config = copy.deepcopy(base_config)
        config["data"]["subset"] = size
        config["logging"]["log_dir"] = str(output_dir / f"size_{size}")
        config["logging"]["checkpoint_dir"] = str(
            output_dir / f"size_{size}" / "checkpoints"
        )

        temp_config_path = output_dir / f"config_size_{size}.yaml"
        with open(temp_config_path, "w") as f:
            yaml.dump(config, f)

        try:
            metrics = train(str(temp_config_path))
            results[size] = {
                "mean_auc": metrics["mean_auc"],
                "accuracy": metrics["accuracy"],
                "f1_macro": metrics["f1_macro"],
            }
        except Exception as e:
            print(f"Experiment failed for size={size}: {e}")
            results[size] = {"error": str(e)}

    results_path = output_dir / "dataset_sweep_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    return results


def run_model_permutation_sweep(
    output_dir: str = "results/experiments",
) -> Dict:
    """Run experiments with different model channel combinations."""
    permutations = [
        ("resnet152", "inceptionv3"),
        ("resnet152", "resnet152"),
        ("inceptionv3", "inceptionv3"),
    ]

    results = {}
    output_dir = Path(output_dir) / "model_sweep"
    output_dir.mkdir(parents=True, exist_ok=True)

    for ch_a, ch_b in permutations:
        name = f"{ch_a}__{ch_b}"
        print(f"\n{'='*60}")
        print(f"EXPERIMENT: Channel A={ch_a}, Channel B={ch_b}")
        print(f"{'='*60}")

        results[name] = {"channel_a": ch_a, "channel_b": ch_b}
        print(f"  Configuration recorded: {name}")

    results_path = output_dir / "model_sweep_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run hyperparameter experiments")
    parser.add_argument(
        "--sweep", type=str, required=True,
        choices=["learning_rate", "dataset_size", "model_permutation"],
    )
    parser.add_argument("--config", type=str, default="configs/two_channel.yaml")
    parser.add_argument("--values", nargs="+", default=None)
    parser.add_argument("--output_dir", type=str, default="results/experiments")
    args = parser.parse_args()

    if args.sweep == "learning_rate":
        values = [float(v) for v in args.values] if args.values else [1e-5, 5e-5, 1e-4, 5e-4, 1e-3]
        run_learning_rate_sweep(args.config, values, args.output_dir)
    elif args.sweep == "dataset_size":
        values = args.values or ["mini", "balanced", "full"]
        run_dataset_size_sweep(args.config, values, args.output_dir)
    elif args.sweep == "model_permutation":
        run_model_permutation_sweep(args.output_dir)
