from pathlib import Path
from pydantic import BaseModel


class DataPathsConfig(BaseModel):
    raw_dir_path: Path
    model_path: Path


class DataValidationConfig(BaseModel):
    allowed_extensions: list[str]
    expected_classes: list[str]
    splits: list[str]


class ModelConfig(BaseModel):
    name: str
    num_classes: int


class TrainingConfig(BaseModel):
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    optimizer: str


class ProjectConfig(BaseModel):
    name: str


class Config(BaseModel):
    project: ProjectConfig
    data_paths: DataPathsConfig
    data_validation: DataValidationConfig
    model: ModelConfig
    training: TrainingConfig