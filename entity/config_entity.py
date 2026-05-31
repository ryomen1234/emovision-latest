from pathlib import Path
from pydantic import BaseModel


class DataPathsConfig(BaseModel):
    raw_dir_path: Path


class DataValidationConfig(BaseModel):
    allowed_extensions: list[str]
    expected_classes: list[str]
    splits: list[str]


class Config(BaseModel):
    data_paths: DataPathsConfig
    data_validation: DataValidationConfig