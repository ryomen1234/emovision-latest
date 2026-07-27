from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

from src.transform.transform import get_transform


def get_dataloader(config):
    """
    Creates train and validation dataloaders.

    Args:
        config (Config): Loaded configuration object.

    Returns:
        tuple[DataLoader, DataLoader]:
            (train_loader, val_loader)
    """

    train_transform, val_transform = get_transform()

    train_dataset = ImageFolder(
        root=config.dataset.train_dir,
        transform=train_transform,
    )

    val_dataset = ImageFolder(
        root=config.dataset.test_dir,
        transform=val_transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.dataloader.batch_size,
        shuffle=config.dataloader.shuffle,
        num_workers=config.dataloader.num_workers,
        pin_memory=config.dataloader.pin_memory,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.dataloader.batch_size,
        shuffle=False,
        num_workers=config.dataloader.num_workers,
        pin_memory=config.dataloader.pin_memory,
    )

    return train_loader, val_loader