import pandas as pd 
import json

from pathlib import Path

from src.data.data_validation import DataValidation
from src.data.dataset import get_dataloader

def data_pipeline(config):

    # data validation
    dv = DataValidation(config=config)
    results = dv.run()

    # get dataloader
    train_loader, test_loader = get_dataloader(config=config)

    output_path = Path("artifacts/data_validation.json")

    with open(output_path, "w") as f:
        json.dump(results, f, indent=4)

    return train_loader, test_loader


    


