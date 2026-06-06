import wandb
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from src.model import get_model
from src.dataset import get_dataset
from src.components.train_model import train_epoch
from src.components.evaluate_model import validate


model_config = {
    "epochs": 1,
    "batch_size": 32,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "optimizer": "AdamW",
    "model_name": "resnet18",
    "dataset": "dataset:v:1",
    "device": "cuda" if torch.cuda.is_available() else "cpu"
}


def train_and_evaluate_model(config):

    model = get_model()

    train_dataset, test_dataset = get_dataset(config)

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=32,
        shuffle=True
    )

    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=32,
        shuffle=False
    )

    with wandb.init(
        project="emovision-testing",
        notes="testing",
        tags=["testing"],
        config=model_config
    ) as run:

        device = run.config.device

        model = model.to(device)

        criterion = nn.CrossEntropyLoss()

        optimizer = optim.AdamW(
            params=model.fc.parameters(),
            lr=run.config.learning_rate,
            weight_decay=run.config.weight_decay
        )

        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer=optimizer,
            T_max=run.config.epochs
        )

        for epoch in tqdm(
            range(run.config.epochs),
            desc="Training"
        ):

            train_loss, train_acc = train_epoch(
                model=model,
                dataloader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device
            )

            val_loss, val_acc = validate(
                model=model,
                dataloader=test_loader,
                criterion=criterion,
                device=device
            )

            scheduler.step()

            current_lr = optimizer.param_groups[0]["lr"]

            run.log({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "learning_rate": current_lr
            })

        return model


def save_model(model, model_path="artifacts/models/testing-model.pth"):

    torch.save(
        model.state_dict(),
        model_path
    )

    print(f"Model saved to {model_path}")


def main(config):

    trained_model = train_and_evaluate_model(
        config=config
    )

    save_model(
        model=trained_model
    )

    return trained_model