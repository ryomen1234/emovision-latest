from pathlib import Path 

from src.components.transform import get_transform
from torchvision.datasets import ImageFolder

def get_dataset(config):

    data_path = config["data_paths"]["raw_dir_path"]
    train_dir_path = data_path / "train"
    test_dir_path = data_path / "test"
    
    if not data_path.exists():
        raise FileNotFoundError(f"{data_path} directory not found.")
    if not train_dir_path.exists():
        raise FileNotFoundError(f"{train_dir_path} directory not found.")
    if not test_dir_path.exists():
        raise FileNotFoundError(f"{test_dir_path} directory not found.")
    
    transform = get_transform()

    train_dataset = ImageFolder(
    root = train_dir_path,
    transform = transform
    )

    test_dataset = ImageFolder(
        root = test_dir_path,
        transform = transform
    )
        
    return train_dataset, test_dataset



