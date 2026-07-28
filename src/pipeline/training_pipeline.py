from src.model.model_factory import get_model
from src.model.optimizer import get_optimizer

from src.engine.train import train_one_epoch
from src.engine.eval import evaluate

import time 

import torch.nn as nn


def train_model(config, train_loader, val_loader, device):

    MODEL_NAME = config.model.name
    EPOCHS = config.training.epochs
    CRITERION = config.loss.name
    OPTIMIZER = config.optimizer.name

    results = []
    history = {
        "epochs": [],
        "train_loss": []
    }
    
    model = get_model(config=config).to(device=device)

    criterion = nn.CrossEntropyLoss()
    optimizer = get_optimizer(config=config, model=model)


    start = time.time()

    for epoch in range(EPOCHS):

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            DEVICE=device
              
        )

        history["epochs"].append(epoch+1)
        history["train_loss"].append(train_loss)

    acc, f1 = evaluate(model=model, loader=val_loader, DEVICE=device)

    elapsed = time.time() - start

    results.append({
        "Model": MODEL_NAME,
        "Loss_Function": CRITERION,
        "Epochs": EPOCHS,
        "Optimizer": OPTIMIZER,
        "Accuracy": acc,
        "F1": f1,
        "Time(s)": elapsed
    })

    return results, history, model
