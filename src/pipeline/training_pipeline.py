import wandb
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from src.model.model_factory import get_model
from src.dataset.dataset import get_dataset
from src.components.trainer import Trainer
from src.components.evaluator import Evaluater

class TrainingPipeline:
    def run(self, config):

        with wandb.init(
            project=config.project.name,
            notes="training model ",
            tags=["training"],
            config=config.training.model_dump()
        ) as run:
            
            device = "cuda" if torch.cuda.is_available else "cpu"
            model = get_model() 
            train_loader, test_loader = get_dataset(config)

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

            trainer = Trainer(model=model, 
                              criterion=criterion,
                              optimizer=optimizer,
                              device=device)
            eval = Evaluater()


            for epoch in tqdm(
                range(run.config.epochs),
                desc="Training"
            ):

                train_loss, train_acc = trainer.train_epoch(
                    dataloader=train_loader
                )

                val_loss, val_acc = eval.validate(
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

