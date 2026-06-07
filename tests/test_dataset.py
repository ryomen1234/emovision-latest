from src.dataset.dataset import get_dataset
from utils.load_config import load_config


def test_dataset_loader_function():
    try:
       config = load_config()
    except FileNotFoundError:
        raise FileNotFoundError("config file not found.")
    
    train_loader, test_loader = get_dataset(config=config)

    X, y = next(iter(train_loader))

    print(f"sample size: {X.shape}")
    print(f"sample from dataloader: /n {X}")

if __name__ == "__main__":
    test_dataset_loader_function()
