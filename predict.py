from pathlib import Path
import argparse
import time

import torch
from PIL import Image
import matplotlib.pyplot as plt

from utils.load_config import load_config
from src.model.model_factory import get_model
from src.data.transform import get_transform
from src.engine.inference import inference


def load_model(config, device):
    """Load trained model."""

    model = get_model(config)

    model.load_state_dict(
        torch.load("artifacts/best_model.pt", map_location=device)
    )

    model.to(device)
    model.eval()

    return model


def predict(image_path: str):
    """Run inference on a single image."""

    config = load_config()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = load_model(config, device)

    _, transform = get_transform()

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image)

    start = time.perf_counter()

    prediction, confidence = inference(
        model=model,
        image=image_tensor,
        device=device,
    )

    inference_time = (time.perf_counter() - start) * 1000

    print("=" * 50)
    print(f"Image      : {image_path}")
    print(f"Prediction : {prediction}")
    print(f"Confidence : {confidence:.2%}")
    print(f"Time       : {inference_time:.2f} ms")
    print("=" * 50)

    plt.imshow(image)
    plt.axis("off")
    plt.title(
        f"{prediction}\n"
        f"Confidence: {confidence:.1%}\n"
        f"{inference_time:.1f} ms"
    )
    plt.show()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Emotion Recognition Inference"
    )

    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to input image",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    predict(args.image)


if __name__ == "__main__":
    main()