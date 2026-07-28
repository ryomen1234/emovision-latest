from utils.load_config import load_config

from src.data.dataset import get_dataloader
from src.pipeline.training_pipeline import train_model

import torch

def test_training_pipeline():

    config = load_config()

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    train_loader, val_loader = get_dataloader(config=config)

    result, history, model = train_model(
        config=config,
        train_loader=train_loader,
        val_loader=val_loader,
        device=DEVICE
     )

    print(result)

if __name__ == "__main__":
    test_training_pipeline()
