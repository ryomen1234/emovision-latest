from pathlib import Path 

from src.transform.transform import get_transform
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

def get_dataset(config):
    """
    this function create dataset and return dataloader.

    args:
    config: Config object
    """

    data_path = config.data_paths.raw_dir_path
    train_dir_path = data_path / "train"
    test_dir_path = data_path / "test"

    batch_size = config.training.batch_size
    
    transform = get_transform()

    train_dataset = ImageFolder(
    root = train_dir_path,
    transform = transform
    )

    test_dataset = ImageFolder(
        root = test_dir_path,
        transform= transform
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader



