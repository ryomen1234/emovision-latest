import random
from pathlib import Path
import time

import matplotlib.pyplot as plt
import torch
from PIL import Image

from utils.load_config import load_config
from src.model.model_factory import get_model
from src.engine.inference import inference
from src.data.transform import get_transform


def test_inference():
    config = load_config()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = get_model(config)

    model.load_state_dict(torch.load("artifacts/best_model.pt", map_location=device))

    _, transform = get_transform()

    image_dir = Path(config.dataset.test_dir)

    image_paths = list(image_dir.rglob("*.jpg"))
    image_paths += list(image_dir.rglob("*.png"))
    image_paths += list(image_dir.rglob("*.jpeg"))

    assert len(image_paths) >= 10, "Dataset should contain at least 10 images."

    random.seed(42)
    samples = random.sample(image_paths, 10)

    fig, axes = plt.subplots(2, 5, figsize=(18, 8))
    axes = axes.flatten()

    for idx, (ax, img_path) in enumerate(zip(axes, samples), start=1):

        img = Image.open(img_path).convert("RGB")
        img_trf = transform(img)

        start = time.perf_counter()

        pred, confidence = inference(
            model=model,
            image=img_trf,
            device=device,
        )

        inference_time = (time.perf_counter() - start) * 1000  # milliseconds

        true_label = img_path.parent.name

        print(
            f"{idx:<2} | "
            f"{img_path.name:<30} | "
            f"GT: {true_label:<10} | "
            f"Pred: {pred:<10} | "
            f"Conf: {confidence:.2%} | "
            f"{inference_time:.2f} ms"
        )

        ax.imshow(img)
        ax.axis("off")

        ax.set_title(
            f"#{idx}\n"
            f"GT: {true_label}\n"
            f"Pred: {pred}\n"
            f"Conf: {confidence:.1%}\n"
            f"{inference_time:.1f} ms",
            fontsize=9,
        )

    plt.tight_layout()
    plt.savefig("artifacts/inference_demo.png", dpi=300)
    plt.show()

if __name__ == "__main__":
    test_inference()