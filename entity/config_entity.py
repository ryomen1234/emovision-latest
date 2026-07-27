from typing import Literal
from pydantic import BaseModel, Field

from pathlib import Path


class ProjectConfig(BaseModel):
    name: str


class ExperimentConfig(BaseModel):
    name: str
    seed: int
    device: Literal["cpu", "cuda"]


class DatasetConfig(BaseModel):
    data_dir: Path
    train_dir: Path
    test_dir: Path
    num_classes: int = Field(gt=1)


class DataLoaderConfig(BaseModel):
    batch_size: int = Field(gt=0)
    num_workers: int = Field(ge=0)
    pin_memory: bool = True
    shuffle: bool = True


class DataValidationConfig(BaseModel):
    allowed_extensions: list[str]
    expected_classes: list[str]
    splits: list[str]


class ModelConfig(BaseModel):
    name: str
    pretrained: bool = True


class TransferLearningConfig(BaseModel):
    strategy: Literal["head", "partial", "full"]


class OptimizerConfig(BaseModel):
    name: Literal["Adam", "AdamW", "SGD"]

    lr: dict[
        Literal["head", "partial", "full"],
        float,
    ]

    weight_decay: float = Field(ge=0)


class SchedulerConfig(BaseModel):
    name: Literal[
        "None",
        "StepLR",
        "CosineAnnealingLR",
        "ReduceLROnPlateau",
    ]

    T_max: int | None = None
    eta_min: float | None = None


class LossConfig(BaseModel):
    name: Literal[
        "CrossEntropyLoss",
        "BCEWithLogitsLoss",
        "MSELoss",
    ]


class TrainingConfig(BaseModel):
    epochs: int = Field(gt=0)


class Config(BaseModel):
    project: ProjectConfig

    experiment: ExperimentConfig

    data_validation: DataValidationConfig

    dataset: DatasetConfig

    dataloader: DataLoaderConfig

    model: ModelConfig

    transfer_learning: TransferLearningConfig

    training: TrainingConfig

    optimizer: OptimizerConfig

    scheduler: SchedulerConfig

    loss: LossConfig