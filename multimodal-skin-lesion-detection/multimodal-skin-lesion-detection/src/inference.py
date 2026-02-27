"""
Inference Script for Skin Lesion Detection.

Run predictions on individual dermoscopic images using trained models.

Usage:
    python src/inference.py \
        --image path/to/skin_image.jpg \
        --model two_channel \
        --checkpoint results/checkpoints/best_two_channel.pth
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import (
    build_resnet152_channel,
    build_inception_channel,
    build_two_channel_model,
)
from src.data.dataset import CLASS_NAMES, IDX_TO_CLASS
from src.data.transforms import get_eval_transforms


def predict(
    image_path: str,
    model_type: str = "two_channel",
    checkpoint_path: str = "results/checkpoints/best_two_channel.pth",
    device: str = "auto",
) -> dict:
    """
    Run inference on a single skin lesion image.

    Args:
        image_path: Path to the dermoscopic image.
        model_type: One of 'two_channel', 'resnet152', 'inceptionv3'.
        checkpoint_path: Path to model checkpoint.
        device: Device to use ('auto', 'cuda', 'cpu').

    Returns:
        Dictionary with predicted class, confidence, and all probabilities.
    """
    if device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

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

    # Load and preprocess image
    image = Image.open(image_path).convert("RGB")

    if model_type == "two_channel":
        transform_resnet = get_eval_transforms(input_size=224)
        transform_inception = get_eval_transforms(input_size=299)

        img_resnet = transform_resnet(image).unsqueeze(0).to(device)
        img_inception = transform_inception(image).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(img_resnet, img_inception)
    else:
        input_size = 224 if model_type == "resnet152" else 299
        transform = get_eval_transforms(input_size=input_size)
        img_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(img_tensor)

    # Get probabilities
    probabilities = F.softmax(logits, dim=1).squeeze().cpu().numpy()
    predicted_idx = probabilities.argmax()
    predicted_class = IDX_TO_CLASS[predicted_idx]
    confidence = float(probabilities[predicted_idx])

    # Build results
    result = {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "probabilities": {
            CLASS_NAMES[i]: float(probabilities[i])
            for i in range(len(CLASS_NAMES))
        },
    }

    return result


def main():
    parser = argparse.ArgumentParser(description="Skin lesion inference")
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--model", type=str, default="two_channel",
                        choices=["two_channel", "resnet152", "inceptionv3"])
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    result = predict(
        image_path=args.image,
        model_type=args.model,
        checkpoint_path=args.checkpoint,
        device=args.device,
    )

    print(f"\n{'='*40}")
    print(f"PREDICTION RESULT")
    print(f"{'='*40}")
    print(f"Image: {args.image}")
    print(f"Predicted: {result['predicted_class']}")
    print(f"Confidence: {result['confidence']:.4f}")
    print(f"\nAll probabilities:")
    for cls, prob in sorted(
        result["probabilities"].items(), key=lambda x: x[1], reverse=True
    ):
        bar = "█" * int(prob * 30)
        print(f"  {cls:6s}: {prob:.4f} {bar}")


if __name__ == "__main__":
    main()
