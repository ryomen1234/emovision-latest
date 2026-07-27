from src.dataset.dataset import get_dataloader
from utils.load_config import load_config


def test_dataset_loader_function():
    try:
       config = load_config()
    except FileNotFoundError:
        raise FileNotFoundError("config file not found.")
    
    train_loader, test_loader = get_dataloader(config=config)

    X1, y1 = next(iter(train_loader))
    X2, y2 = next(iter(test_loader))

    print("Train Loader")
    print(f"sample size: {X1.shape}")
    print(f"sample from dataloader: /n {X1}")

    print("\nTest Loader")
    print(f"sample size: {X2.shape}")
    print(f"sample from dataloader: /n {X2}")

if __name__ == "__main__":
    test_dataset_loader_function()
