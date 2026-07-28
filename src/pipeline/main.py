from utils.load_config import load_config

import pandas as pd
import json 

from pathlib import Path

import matplotlib.pyplot as plt

from src.pipeline.training_pipeline import train_model
from src.pipeline.data_pipeline import data_pipeline

import torch 

ARTIFACTS_DIR = Path("artifacts")
PLOTS_DIR = ARTIFACTS_DIR / "plots"

ARTIFACTS_DIR.mkdir(exist_ok=True)
PLOTS_DIR.mkdir(exist_ok=True)

def run():

    config = load_config()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # data pipeline
    # returns train, val loader and data validation results.
    train_loader, val_loader, data_val_result = data_pipeline(config=config)

    with open(ARTIFACTS_DIR / "data_validation.json", "w") as f:
        json.dump(data_val_result, f, indent=4)

    # training pipeline
    model_result, history, model = train_model(
        config=config,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device
    )

    # plot loss vs epoch
    plt.plot(history["epochs"], history["train_loss"], marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Training Loss")
    plt.title("Training Loss vs Epoch")
    plt.grid(True)

    plt.savefig(PLOTS_DIR / "loss_curve.png", dpi=300, bbox_inches="tight")
    plt.close()


    with open(ARTIFACTS_DIR / "benchmark_results.json", "w") as f:
      json.dump(model_result, f, indent=4)

    with open(ARTIFACTS_DIR / "train_history.json", "w") as f:
      json.dump(history, f, indent=4)

    torch.save(model.state_dict(), ARTIFACTS_DIR / "best_model.pt")

if __name__ == "__main__":
   run()













